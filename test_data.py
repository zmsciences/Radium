"""
test_data.py: checks for the tokenizer and get_batch. no files needed.

    python test_data.py
"""

import numpy as np
import torch

from dataset import get_batch
from tokenizer import EOT, EOT_ID, UNK_ID, CharTokenizer


def test_tokenizer():
    text = f"\nhi “bob”\n{EOT}\nbye\n{EOT}\n"
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(text)

    assert tok.decode(ids) == text  # nothing lost going there and back
    assert ids.count(EOT_ID) == 2  # one id per separator, not 13
    assert "<" not in tok.stoi and "|" not in tok.stoi
    assert tok.encode("hZ") == [tok.stoi["h"], UNK_ID]  # Z was never in the text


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
    test_tokenizer()
    test_get_batch()
    test_get_batch_edges()
    print("all good")
