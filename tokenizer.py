"""
tokenizer.py: turns text into a list of integers and back, one integer per character.

a neural net can't read letters, only numbers. so we give every character in the
training text an id. it's a lookup table in both directions:

    stoi: char -> id    ("string to int")
    itos: id -> char    ("int to string", just a list, the index is the id)

two ids are special:
    0 = <|endoftext|>   the story separator. ONE id, not 13 separate characters
    1 = <|unk|>         any character that wasn't in the training text

PR 7 replaces this with BPE, where one id can cover a whole chunk of letters.
"""

import json

EOT = "<|endoftext|>"
UNK = "<|unk|>"
EOT_ID = 0
UNK_ID = 1


class CharTokenizer:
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

    def decode(self, ids):
        """list of ids -> str"""
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "chars": self.itos[2:]}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["chars"])
