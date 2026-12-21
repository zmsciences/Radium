"""
tokenizer.py: turns text into a list of integers and back.

a neural net can't read letters, only numbers. there are two ways to pick the numbers here:

    CharTokenizer   one id per character. simple, but "Once upon a time" is already 16 ids
    BPETokenizer    one id per chunk of letters, often a whole word. the same text is 4 or so ids,
                    so the model sees further back and doesn't have to spell everything out

both share two special ids:
    0 = <|endoftext|>   the story separator. ONE id, not 13 separate characters
    1 = <|unk|>         a character CharTokenizer has never seen. BPE never needs it

and the same functions: encode, decode, token_bytes, spec. so the rest of the code doesn't care
which one it gets. use save() and load() at the bottom for files.
"""

import json
import re
from collections import Counter, defaultdict

EOT = "<|endoftext|>"
UNK = "<|unk|>"
EOT_ID = 0
UNK_ID = 1
N_SPECIAL = 2


class CharTokenizer:
    """a lookup table in both directions:

    stoi: char -> id    ("string to int")
    itos: id -> char    ("int to string", just a list, the index is the id)"""

    def __init__(self, chars):
        """chars: list of single characters, no duplicates."""
        self.itos = [EOT, UNK] + list(chars)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    @classmethod
    def from_text(cls, text):
        """build the table from every distinct character in text."""
        # drop the separators first, so "<" and "|" don't get ids just because of them.
        # sorted, so the same text always gives the same ids
        return cls(sorted(set(text.replace(EOT, ""))))

    def encode(self, text):
        """str -> list of ids"""
        ids = []
        for n, story in enumerate(text.split(EOT)):
            if n > 0:
                ids.append(EOT_ID)  # there was a separator between this piece and the last one
            ids.extend(self.stoi.get(ch, UNK_ID) for ch in story)
        return ids

    def token_bytes(self, i):
        """one id -> its text as utf-8 bytes"""
        return self.itos[i].encode("utf-8")

    def decode(self, ids):
        """list of ids -> str"""
        return "".join(self.itos[i] for i in ids)

    def spec(self):
        """everything needed to rebuild this tokenizer. goes into json files and checkpoints."""
        return {"type": "char", "chars": self.itos[N_SPECIAL:]}


# text gets cut into chunks before BPE looks at it: a word, some punctuation, or some spaces.
# merges never cross a chunk border, so no token is ever half of two different words.
# a single space sticks to the word after it: "the cat" -> "the", " cat"
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+(?!\S)|\s+")


def merge_pair(ids, pair, new_id):
    """replace every `pair` in ids with new_id. merge_pair([5, 6, 7], (5, 6), 99) -> [99, 7]"""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """byte pair encoding. it starts with the 256 possible bytes, then glues together the two
    neighbors that show up most often, over and over:

        t h e        most common pair: t+h, gets id 258
        th e         most common pair: th+e, gets id 259
        the

    ids: 0 and 1 are special, 2..257 are the raw bytes, 258 and up are the merges in order.
    any text at all is made of bytes, so there are no unknown characters, even for emoji."""

    def __init__(self, merges):
        """merges: list of (left id, right id). entry n creates id 258 + n."""
        self.merges = [tuple(m) for m in merges]
        self.pair_to_id = {}
        self.bytes_of = [EOT.encode(), UNK.encode()] + [bytes([b]) for b in range(256)]
        for left, right in self.merges:
            self.pair_to_id[(left, right)] = len(self.bytes_of)
            self.bytes_of.append(self.bytes_of[left] + self.bytes_of[right])
        self.vocab_size = len(self.bytes_of)
        self.cache = {}  # chunk -> ids. stories reuse the same words, so this makes encode fast

    @classmethod
    def train(cls, text, vocab_size):
        """learn the merges from text."""
        first_merge = N_SPECIAL + 256
        # every distinct chunk only gets handled once, together with how often it shows up
        freq = Counter(c for story in text.split(EOT) for c in CHUNK.findall(story))
        counts = list(freq.values())
        words = [[N_SPECIAL + b for b in chunk.encode("utf-8")] for chunk in freq]

        # how often each pair of neighbors shows up, and in which words
        pair_count = Counter()
        pair_words = defaultdict(set)
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_count[pair] += counts[w]
                pair_words[pair].add(w)

        merges = []
        while first_merge + len(merges) < vocab_size and pair_count:
            # the second part only breaks ties, so the same text always gives the same merges
            best = max(pair_count, key=lambda p: (pair_count[p], p))
            if pair_count[best] < 2:
                break  # nothing repeats anymore, so there's nothing left to learn
            new_id = first_merge + len(merges)
            merges.append(best)
            # only the words with this pair change. take their old pairs out, put the new ones in
            for w in pair_words.pop(best):
                old, new = words[w], merge_pair(words[w], best, new_id)
                for pair in zip(old, old[1:]):
                    pair_count[pair] -= counts[w]
                for pair in zip(new, new[1:]):
                    pair_count[pair] += counts[w]
                    pair_words[pair].add(w)
                words[w] = new
            del pair_count[best]
        return cls(merges)

    def encode_chunk(self, chunk):
        """one chunk -> tuple of ids. replays the merges in the order they were learned."""
        ids = [N_SPECIAL + b for b in chunk.encode("utf-8")]
        while len(ids) > 1:
            # the smallest id is the merge that was learned first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.pair_to_id.get(p, self.vocab_size))
            if pair not in self.pair_to_id:
                break  # no neighbors left that can be merged
            ids = merge_pair(ids, pair, self.pair_to_id[pair])
        return tuple(ids)

    def encode(self, text):
        """str -> list of ids"""
        ids = []
        for n, story in enumerate(text.split(EOT)):
            if n > 0:
                ids.append(EOT_ID)
            for chunk in CHUNK.findall(story):
                found = self.cache.get(chunk)
                if found is None:
                    found = self.cache[chunk] = self.encode_chunk(chunk)
                ids.extend(found)
        return ids

    def token_bytes(self, i):
        """one id -> its bytes. can be half of a character, so it's not always valid text by itself."""
        return self.bytes_of[i]

    def decode(self, ids):
        """list of ids -> str. bytes that don't form a full character turn into a � sign."""
        return b"".join(self.bytes_of[i] for i in ids).decode("utf-8", errors="replace")

    def spec(self):
        return {"type": "bpe", "merges": [list(m) for m in self.merges]}


def from_spec(spec):
    """the opposite of tok.spec()"""
    if spec["type"] == "char":
        return CharTokenizer(spec["chars"])
    if spec["type"] == "bpe":
        return BPETokenizer(spec["merges"])
    raise ValueError(f'unknown tokenizer type "{spec["type"]}"')


def save(tok, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tok.spec(), f)


def load(path):
    with open(path, encoding="utf-8") as f:
        return from_spec(json.load(f))
