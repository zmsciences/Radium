"""
export_q8.py: turns a trained checkpoint into one small file for the C++ engine in esp32/.

    python export_q8.py          checkpoints/latest.pt -> checkpoints/radium.bin

every weight matrix goes from float32 to int8, so the file is about a quarter of the size.
each row gets its own scale:

    scale[r] = biggest absolute value in the row / 127
    q[r][c]  = round(w[r][c] / scale[r])          int8, -127..127
    w[r][c]  is about q[r][c] * scale[r]          what the engine uses

one scale per row, because a single huge weight would ruin the precision of everything that
shares its scale. LayerNorm's few numbers stay floats.

file layout, all little endian, every array starts at a multiple of 16 bytes:

    char     magic[4] = "RAD1"
    uint32   vocab, ctx, d_model, n_heads, n_layers, n_merges, text_bytes
    uint32   text_start[vocab + 1]    token i is text[text_start[i] .. text_start[i + 1]]
    uint8    text[text_bytes]
    uint16   merges[n_merges][2]      merge n creates token 258 + n
    then the weights, in the order the engine uses them (see write_weights)
"""

import argparse
import os
import struct

import numpy as np
import torch

import tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))


def quantize(w):
    """(rows, cols) float32 -> scale (rows,) float32, q (rows, cols) int8"""
    scale = np.abs(w).max(axis=1) / 127  # (rows,)
    scale[scale == 0] = 1.0  # a row of zeros, avoid 0 / 0
    q = np.round(w / scale[:, None]).clip(-127, 127).astype(np.int8)  # (rows, cols)
    return scale.astype(np.float32), q


def write_array(f, a):
    f.write(b"\0" * (-f.tell() % 16))  # pad to the next multiple of 16
    f.write(a.astype(a.dtype.newbyteorder("<")).tobytes())


def write_weights(f, model, config):
    """V = vocab, C = d_model"""

    def matrix(w):
        scale, q = quantize(w.numpy())
        write_array(f, scale)
        write_array(f, q)

    def norm(name):
        write_array(f, model[f"{name}.scale"].numpy())  # (C,)
        write_array(f, model[f"{name}.shift"].numpy())  # (C,)

    matrix(model["tok_emb.weight"])  # (V, C)
    matrix(model["pos_emb.weight"])  # (ctx, C)
    for n in range(config["n_layers"]):
        b = f"blocks.{n}"
        norm(f"{b}.norm1")
        for part in ("query", "key", "value"):
            # stack the heads: n_heads * (H, C) -> (C, C). rows 0..H-1 belong to head 0, and so on
            heads = [model[f"{b}.attn.heads.{h}.{part}.weight"] for h in range(config["n_heads"])]
            matrix(torch.cat(heads))
        matrix(model[f"{b}.attn.proj.weight"])  # (C, C)
        norm(f"{b}.norm2")
        matrix(model[f"{b}.mlp.up.weight"])  # (4C, C)
        matrix(model[f"{b}.mlp.down.weight"])  # (C, 4C)
    norm("norm")
    matrix(model["to_logits.weight"])  # (V, C)


def export(src, dst):
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    if ckpt["format_version"] != 1 or ckpt["tokenizer"]["type"] != "bpe":
        raise SystemExit(f"{src} is not a BPE model, the engine can't run it")
    c = ckpt["config"]
    tok = tokenizer.from_spec(ckpt["tokenizer"])
    pieces = [tok.token_bytes(i) for i in range(tok.vocab_size)]
    text = b"".join(pieces)
    starts = np.cumsum([0] + [len(p) for p in pieces])  # (V + 1,)

    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(b"RAD1")
        sizes = [c[k] for k in ("vocab_size", "ctx", "d_model", "n_heads", "n_layers")]
        f.write(struct.pack("<7I", *sizes, len(tok.merges), len(text)))
        write_array(f, starts.astype(np.uint32))
        write_array(f, np.frombuffer(text, dtype=np.uint8))
        write_array(f, np.array(tok.merges, dtype=np.uint16).reshape(-1, 2))
        write_weights(f, ckpt["model"], c)
    os.replace(tmp, dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="checkpoint -> int8 file for the C++ engine")
    p.add_argument("src", nargs="?", default=os.path.join(ROOT, "checkpoints", "latest.pt"))
    p.add_argument("dst", nargs="?", default=os.path.join(ROOT, "checkpoints", "radium.bin"))
    args = p.parse_args()
    export(args.src, args.dst)
    print(f"{args.dst}: {os.path.getsize(args.dst) / 1e6:.2f} MB")
