"""
download_data.py: fetch TinyStories V2 (GPT-4 stories only) as raw text into data/raw/

    python download_data.py          dev slice (default): first ~10MB of train, ~1MB of val
    python download_data.py --full   full files: 2.23GB train, 22.5MB val

no `datasets` lib, just a plain HTTP GET on the raw .txt files from huggingface.
the dev slice uses an HTTP Range request, so it only downloads the first N bytes
instead of the whole 2.23GB file.

output (dev):   data/raw/train_dev.txt   data/raw/val_dev.txt
output (full):  data/raw/train.txt       data/raw/val.txt

stories are separated by a line containing only <|endoftext|>.
dev slices are trimmed so they end right after an <|endoftext|> line (no half story at the end).
the official valid file starts in the middle of a story, so val always gets its head cut
up to the first <|endoftext|>.

stdlib only, so it runs the same on linux, mac and windows.
"""

import argparse
import os
import urllib.request

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "val": "TinyStoriesV2-GPT4-valid.txt",
}
DEV_BYTES = {
    "train": 10 * 1024 * 1024,  # 10 MiB
    "val": 1 * 1024 * 1024,  # 1 MiB
}
EOT = b"<|endoftext|>"  # story separator, on its own line
CHUNK = 1 << 20  # read the response 1 MiB at a time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "data", "raw")


def fetch(url, dst, max_bytes=None):
    """stream url into dst. if max_bytes is set, only download bytes [0, max_bytes).
    raises if the connection drops before every expected byte arrived."""
    req = urllib.request.Request(url)
    if max_bytes is not None:
        # Range is inclusive on both ends: bytes=0-99 is 100 bytes
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")

    got = 0
    with urllib.request.urlopen(req) as resp, open(dst, "wb") as f:
        # how many bytes the server says it is sending
        total = int(resp.headers["Content-Length"])
        if max_bytes is not None:
            total = min(total, max_bytes)
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            if max_bytes is not None:
                # if the server ignored Range (200 instead of 206) we'd get the whole file,
                # so cap it ourselves
                chunk = chunk[: max_bytes - got]
            f.write(chunk)
            got += len(chunk)
            print(f"\r  {got / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            if max_bytes is not None and got >= max_bytes:
                break
    print()
    if got != total:
        raise OSError(f"download cut short: got {got} of {total} bytes, run it again")


def trim(path, cut_head, cut_tail):
    """cut partial stories off the start and/or end of a file. only used on small files (<= 22.5MB)."""
    with open(path, "rb") as f:
        data = f.read()

    if cut_head:
        # drop everything up to and including the first <|endoftext|> line
        i = data.index(EOT) + len(EOT)
        data = data[i:].lstrip(b"\n")
    if cut_tail:
        # keep everything up to and including the last <|endoftext|>, then one newline.
        # this also fixes a utf-8 char that the byte cutoff may have split in half
        i = data.rindex(EOT) + len(EOT)
        data = data[:i] + b"\n"

    with open(path, "wb") as f:
        f.write(data)
    return data.count(EOT)


def main():
    p = argparse.ArgumentParser(description="download TinyStories V2 (GPT-4) raw text")
    p.add_argument("--full", action="store_true", help="download the full files instead of the dev slice")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "" if args.full else "_dev"

    for split, fname in FILES.items():
        dst = os.path.join(OUT_DIR, f"{split}{suffix}.txt")
        if os.path.exists(dst):
            print(f"{dst} already exists, skipping (delete it to re-download)")
            continue

        max_bytes = None if args.full else DEV_BYTES[split]
        print(f"{split}: {fname} -> {dst}")
        # do all the work on a .part file. it only gets the real name at the very end,
        # so if the real name exists, the file is complete AND trimmed
        tmp = dst + ".part"
        fetch(BASE_URL + fname, tmp, max_bytes)

        # full train is 2.23GB, don't load that into RAM just to trim it.
        # it starts on a clean story and a partial story at the very end doesn't matter
        if not (args.full and split == "train"):
            n_stories = trim(tmp, cut_head=(split == "val"), cut_tail=not args.full)
            print(f"  {os.path.getsize(tmp) / 1e6:.1f} MB, {n_stories} stories")

        os.replace(tmp, dst)


if __name__ == "__main__":
    main()
