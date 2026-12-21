"""
prepare_data.py: tokenize the dev slice once and save it as raw numbers.

    python download_data.py    (first, gets the text)
    python prepare_data.py

in:   data/raw/train_dev.txt    data/raw/val_dev.txt
out:  data/train_dev.bin        data/val_dev.bin        data/tokenizer.json

a .bin file has no header, it's just `uint16_t tokens[N]` dumped to disk.
uint16 because ids fit in 0..65535 (we have ~85 now, 4096 with BPE later).

dev slice only. the full 2.23GB set gets encoded with BPE in PR 7, not with characters.
"""

import os

import numpy as np

from tokenizer import CharTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")


def read_text(name):
    # newline="" stops python from touching line endings, so the text is exactly what's on disk
    with open(os.path.join(DATA_DIR, "raw", name), encoding="utf-8", newline="") as f:
        return f.read()


def main():
    train_text = read_text("train_dev.txt")
    val_text = read_text("val_dev.txt")

    # the table is built from train only. val is supposed to be text the model has never seen,
    # so nothing about it is allowed to leak into the setup
    tok = CharTokenizer.from_text(train_text)
    tok.save(os.path.join(DATA_DIR, "tokenizer.json"))
    print(f"vocab size: {tok.vocab_size}")

    for name, text in (("train_dev", train_text), ("val_dev", val_text)):
        ids = np.array(tok.encode(text), dtype=np.uint16)  # (N,)
        path = os.path.join(DATA_DIR, f"{name}.bin")
        ids.tofile(path)
        print(f"{path}: {len(ids):,} tokens, {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
