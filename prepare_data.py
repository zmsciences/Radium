"""
prepare_data.py: builds the tokenizer, then saves the stories as raw numbers.

    python prepare_data.py           dev slice, takes seconds
    python prepare_data.py --full    the full set, needs `python download_data.py --full` first

in:   data/raw/train_dev.txt, val_dev.txt        (--full: train.txt, val.txt)
out:  data/train_dev.bin, val_dev.bin            (--full: train.bin, val.bin)
      data/tokenizer.json

a .bin file has no header, it's just `uint16_t tokens[N]` dumped to disk.
uint16 because ids fit in 0..65535, and we only have 4096.
"""

import argparse
import os

import numpy as np

import tokenizer
from dataset import DATA_DIR

VOCAB_SIZE = 4096
# BPE learns its merges from the first 10 MiB. that's exactly the dev slice, so dev and full end up
# with the same tokenizer. more text barely helps: going from 5 to 10 MiB saved 0.2% of the tokens
SAMPLE_BYTES = 10 * 1024 * 1024
BLOCK_CHARS = 16 * 1024 * 1024  # how much text to encode at once


def read_sample(path):
    """the first 10 MiB, cut after the last complete story."""
    with open(path, "rb") as f:
        data = f.read(SAMPLE_BYTES)
    eot = tokenizer.EOT.encode()
    return data[: data.rindex(eot) + len(eot)].decode("utf-8")


def encode_file(tok, src, dst):
    """text file -> .bin, one block at a time so a 2GB file doesn't need 2GB of RAM. returns N."""
    n_tokens = 0
    rest = ""  # the unfinished story at the end of the last block
    tmp = dst + ".part"  # renamed when complete, like in download_data.py
    # newline="" stops python from touching line endings, so the text is exactly what's on disk
    with open(src, encoding="utf-8", newline="") as f, open(tmp, "wb") as out:
        while True:
            block = f.read(BLOCK_CHARS)
            text = rest + block
            # only cut right after a separator, so a block border never splits a word in two
            cut = text.rfind(tokenizer.EOT) + len(tokenizer.EOT) if tokenizer.EOT in text else 0
            if not block:
                cut = len(text)  # end of the file, take everything that's left
            text, rest = text[:cut], text[cut:]
            ids = np.array(tok.encode(text), dtype=np.uint16)  # (tokens in this block,)
            ids.tofile(out)
            n_tokens += len(ids)
            if not block:
                break
    os.replace(tmp, dst)
    return n_tokens


def main(argv=None):
    p = argparse.ArgumentParser(description="turn the stories into token ids")
    p.add_argument("--full", action="store_true", help="the full files instead of the dev slice")
    suffix = "" if p.parse_args(argv).full else "_dev"

    def raw(split):
        return os.path.join(DATA_DIR, "raw", f"{split}{suffix}.txt")

    for split in ("train", "val"):
        if not os.path.exists(raw(split)):
            raise SystemExit(f"{raw(split)} is missing, run download_data.py{'' if suffix else ' --full'} first")

    # built from train only. val is supposed to be text the model has never seen,
    # so nothing about it is allowed to leak into the setup
    print("learning the merges...")
    tok = tokenizer.BPETokenizer.train(read_sample(raw("train")), VOCAB_SIZE)
    tokenizer.save(tok, os.path.join(DATA_DIR, "tokenizer.json"))
    print(f"vocab size: {tok.vocab_size}")

    for split in ("train", "val"):
        dst = os.path.join(DATA_DIR, f"{split}{suffix}.bin")
        n = encode_file(tok, raw(split), dst)
        print(f"{dst}: {n:,} tokens, {os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
