"""
dataset.py: hands out random batches of training examples from a .bin file.

shapes: N = tokens in the file, B = batch size, T = context length
"""

import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")


def get_device():
    """best device available: nvidia gpu, then apple gpu, then cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokens(name):
    """open data/<name>.bin as a (N,) uint16 array.

    memmap = mmap() in C. the file looks like a normal array, but the OS only reads
    the parts we touch, so a 1GB file doesn't need 1GB of RAM."""
    return np.memmap(os.path.join(DATA_DIR, f"{name}.bin"), dtype=np.uint16, mode="r")


def get_batch(data, B, T, device, generator=None):
    """pick B random windows of T tokens. returns x and y, both (B, T) int64.

    y is x moved one step ahead, so y[b, t] is the token that comes right after x[b, t]:

        text:  O n c e _ u p
        x:     O n c e _ u
        y:     n c e _ u p

    that makes every position its own "guess the next token" question, so one batch
    is B*T questions."""
    N = len(data)
    # a window needs T+1 tokens (T for x, plus one more for the last y), so the last
    # legal start is N-T-1. randint never returns its upper bound, so that's N-T
    starts = torch.randint(0, N - T, (B,), generator=generator).tolist()  # B ints

    # uint16 on disk to save space, but nn.Embedding and cross_entropy need int64
    x = np.stack([data[i : i + T] for i in starts]).astype(np.int64)  # (B, T)
    y = np.stack([data[i + 1 : i + T + 1] for i in starts]).astype(np.int64)  # (B, T)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
