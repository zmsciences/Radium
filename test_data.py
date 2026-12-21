"""
test_data.py: checks for the tokenizer and get_batch. no files needed.

    python test_data.py
"""

import os
import tempfile

import numpy as np
import torch

import prepare_data
import tokenizer
from dataset import get_batch
from tokenizer import EOT, EOT_ID, UNK_ID, BPETokenizer, CharTokenizer


def test_char_tokenizer():
    text = f"\nhi “bob”\n{EOT}\nbye\n{EOT}\n"
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)

    assert tok.decode(ids) == text  # nothing lost going there and back
    assert ids.count(EOT_ID) == 2  # one id per separator, not 13
    assert "<" not in tok.stoi and "|" not in tok.stoi
    assert tok.encode("hZ") == [tok.stoi["h"], UNK_ID]  # Z was never in the text


def test_bpe_merges():
    # "ab" shows up 3 times and "abc" twice, so those have to be merge 1 and merge 2
    tok = BPETokenizer.train("ab abc abc", vocab_size=260)
    assert [tok.token_bytes(i) for i in (258, 259)] == [b"ab", b"abc"]
    assert tok.encode("ab") == [258] and tok.encode("abc") == [259]
    assert tokenizer.merge_pair([5, 5, 5, 6], (5, 5), 9) == [9, 5, 6]  # overlaps: left one wins


def test_bpe_round_trip():
    train_text = "the cat sat on the mat. the cat ran. " * 5
    tok = BPETokenizer.train(train_text, vocab_size=290)
    assert len(tok.encode(train_text)) < len(train_text) / 2  # it really does compress

    # text it never saw, with accents, emoji, odd spaces and separators, comes back unchanged
    for text in (train_text, "", " ", "\n\n  hi \t x_1!?  \r\n", "caf\u00e9 \U0001f60e", f"a{EOT}\nb{EOT}{EOT}"):
        ids = tok.encode(text)
        assert tok.decode(ids) == text, repr(text)
        assert ids.count(EOT_ID) == text.count(EOT) and UNK_ID not in ids
        assert b"".join(tok.token_bytes(i) for i in ids).decode() == text


def test_save_and_load():
    text = "the cat sat on the mat " * 5
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tokenizer.json")
        for tok in (CharTokenizer.from_text(text), BPETokenizer.train(text, 280)):
            tokenizer.save(tok, path)
            again = tokenizer.load(path)
            assert type(again) is type(tok) and again.vocab_size == tok.vocab_size
            assert again.encode(text) == tok.encode(text)


def test_encode_file():
    """encoding in small blocks has to give the same ids as encoding everything at once."""
    text = f"\nthe cat sat.\n{EOT}\nthe \u201cdog\u201d ran away.\n{EOT}\nan unfinished st"
    tok = BPETokenizer.train(text * 3, 280)
    real_size = prepare_data.BLOCK_CHARS
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "a.txt"), os.path.join(tmp, "a.bin")
        with open(src, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        for prepare_data.BLOCK_CHARS in (1, 7, 30, 10_000):
            n = prepare_data.encode_file(tok, src, dst)
            assert np.fromfile(dst, dtype=np.uint16).tolist() == tok.encode(text)
            assert n == len(tok.encode(text))
    prepare_data.BLOCK_CHARS = real_size


def test_get_batch():
    data = np.arange(1000, dtype=np.uint16)  # token value == its position, easy to check
    x, y = get_batch(data, B=8, T=16, device="cpu")
    assert x.shape == (8, 16) and y.shape == (8, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64
    assert torch.equal(y, x + 1)  # y is exactly one step ahead everywhere
    # the loss (PR 4) flattens y with .view, which only works on one solid block of memory
    assert y.view(8 * 16).shape == (128,)


def test_get_batch_edges():
    # 6 tokens and T=4 leaves exactly two legal starts, 0 and 1.
    # an off-by-one would crash, or never pick the last window
    data = np.arange(6, dtype=np.uint16)
    x, _ = get_batch(data, B=200, T=4, device="cpu")
    assert set(x[:, 0].tolist()) == {0, 1}


if __name__ == "__main__":
    test_char_tokenizer()
    test_bpe_merges()
    test_bpe_round_trip()
    test_save_and_load()
    test_encode_file()
    test_get_batch()
    test_get_batch_edges()
    print("all good")
