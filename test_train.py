"""
test_train.py: checks for the training loop. makes its own tiny data in a temp folder.

    python test_train.py
"""

import os
import tempfile

import numpy as np
import torch

import dataset
import tokenizer
import train
from model import GPT, Config

TINY = "--device cpu --batch 8 --ctx 16 --d-model 32 --n-heads 2 --n-layers 1 --warmup 5".split()


def make_data(folder):
    """a very predictable text, so even a tiny model learns it fast."""
    text = "the cat sat on the mat. " * 200
    tok = tokenizer.BPETokenizer.train(text, vocab_size=266)
    tokenizer.save(tok, os.path.join(folder, "tokenizer.json"))
    ids = np.array(tok.encode(text), dtype=np.uint16)
    ids.tofile(os.path.join(folder, "train_dev.bin"))
    ids.tofile(os.path.join(folder, "val_dev.bin"))
    ids.tofile(os.path.join(folder, "train.bin"))
    ids.tofile(os.path.join(folder, "val.bin"))
    dataset.DATA_DIR = folder


def run(out, *extra):
    train.train(train.parse_args([*TINY, "--out", out, *extra]))
    return load(out)


def load(out):
    return torch.load(os.path.join(out, "latest.pt"), map_location="cpu", weights_only=True)


def fails(out, *extra):
    try:
        run(out, *extra)
    except SystemExit:
        return True
    return False


def test_lr():
    lrs = [train.lr_at(s, steps=100, peak=1.0, warmup=10) for s in range(101)]
    assert lrs[0] == 0.1 and lrs[9] == 1.0  # climbs to the peak during warmup
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))  # then only goes down
    assert abs(lrs[100] - 0.1) < 1e-9  # ends at 10%


def test_learns_and_saves(tmp):
    out = os.path.join(tmp, "a")
    ckpt = run(out, "--steps", "150", "--eval-every", "50", "--lr", "1e-2")
    assert ckpt["val_loss"] < 0.5, ckpt["val_loss"]  # clueless would be about 5.6
    assert os.listdir(out) == ["latest.pt"]  # no .part left behind

    # exactly what Amethyst expects
    assert set(ckpt) == {
        "format_version", "config", "model", "tokenizer", "step", "train_loss", "val_loss", "optimizer",
    }  # fmt: skip
    assert ckpt["format_version"] == 1 and ckpt["step"] == 150
    tok = tokenizer.from_spec(ckpt["tokenizer"])
    model = GPT(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    # and the loaded model really is the trained one
    loss = train.estimate_loss(model, dataset.load_tokens("val_dev"), 8, "cpu")
    assert abs(loss - ckpt["val_loss"]) < 1e-5 and model.config.vocab_size == tok.vocab_size

    # an existing model never gets replaced by accident
    assert fails(out, "--steps", "5")
    assert fails(out, "--steps", "150", "--resume")  # already done
    assert load(out)["step"] == 150

    # resuming with another tokenizer would silently train on nonsense, so it has to refuse
    path = os.path.join(dataset.DATA_DIR, "tokenizer.json")
    right = tokenizer.load(path)
    tokenizer.save(tokenizer.CharTokenizer.from_text("abc"), path)
    assert fails(out, "--steps", "200", "--resume")
    tokenizer.save(right, path)


def test_full_is_one_pass(tmp):
    n = len(dataset.load_tokens("train"))
    ckpt = run(os.path.join(tmp, "full"), "--full")
    assert ckpt["step"] == n // (8 * 16)  # batch 8, ctx 16


def test_bf16():
    assert not train.use_bf16("cpu") and not train.use_bf16("mps")


def test_resume_is_exact(tmp):
    """a run that dies at step 10 and gets resumed has to end with the same weights as one that never died."""
    a, b = os.path.join(tmp, "whole"), os.path.join(tmp, "killed")
    whole = run(a, "--steps", "20", "--eval-every", "10")

    real_save = train.save_checkpoint

    def save_then_die(*args):
        real_save(*args)
        raise RuntimeError("power cut")

    train.save_checkpoint = save_then_die
    try:
        run(b, "--steps", "20", "--eval-every", "10")
    except RuntimeError:
        pass
    finally:
        train.save_checkpoint = real_save
    assert load(b)["step"] == 10

    resumed = run(b, "--steps", "20", "--eval-every", "10", "--resume")
    assert resumed["step"] == 20
    for name, weight in whole["model"].items():
        assert torch.equal(weight, resumed["model"][name]), name


if __name__ == "__main__":
    test_lr()
    test_bf16()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        make_data(tmp)
        test_learns_and_saves(tmp)
        test_full_is_one_pass(tmp)
        test_resume_is_exact(tmp)
    print("all good")
