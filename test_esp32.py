"""
test_esp32.py: checks that the C++ engine in esp32/ gives the same answers as model.py.
runs on a PC, no board needed, but it does need a C++ compiler (c++, g++ or clang++).

    python test_esp32.py
"""

import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict

import numpy as np
import torch

import export_q8
from model import GPT, Config
from tokenizer import EOT, BPETokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
TEXT = "the cat sat on the mat. the “dog” ran, didn't it? café 12 times!\n\nyes  no\n" * 4


def build(folder):
    compiler = next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), None)
    if compiler is None:
        raise SystemExit("no C++ compiler found")
    exe = os.path.join(folder, "radium_pc")
    sources = [os.path.join(ROOT, "esp32", f) for f in ("pc_main.cpp", "radium.cpp")]
    flags = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-o", exe, *sources]
    # the sanitizers make the program crash loudly if it ever touches memory it shouldn't.
    # not every system has them installed (void linux: libsanitizer-devel), so go without if needed
    checks = ["-fsanitize=address,undefined", "-fno-sanitize-recover"]
    if subprocess.run([compiler, *checks, *flags], capture_output=True).returncode != 0:
        print("note: building without memory checks")
        subprocess.run([compiler, *flags], check=True)
    return exe


def make_model(folder):
    """a tiny random model. returns its .bin path, the tokenizer, and model.py with the same int8 weights."""
    torch.manual_seed(0)
    tok = BPETokenizer.train(TEXT, 300)
    model = GPT(Config(tok.vocab_size, ctx=24, d_model=32, n_heads=4, n_layers=2)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(8)  # bigger than fresh weights, so mistakes can't hide in numbers close to 0
    pt, out = os.path.join(folder, "a.pt"), os.path.join(folder, "a.bin")
    torch.save(
        {"format_version": 1, "config": asdict(model.config), "model": model.state_dict(), "tokenizer": tok.spec()}, pt
    )
    export_q8.export(pt, out)
    return out, tok, rounded(model)


def rounded(model):
    """round the weights to int8 and back, in the same groups export_q8.py uses (one scale per row)."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                scale, q = export_q8.quantize(p.cpu().numpy())
                p.copy_(torch.from_numpy(q * scale[:, None]))
    return model


def run(exe, *args, stdin=b""):
    return subprocess.run([exe, *args], input=stdin, capture_output=True, timeout=60)


def test_same_scores(exe, path, tok, model):
    ids = tok.encode(TEXT)[: model.config.ctx]  # (T,), a completely full window
    result = run(exe, path, "--logits", stdin=" ".join(map(str, ids)).encode())
    assert result.returncode == 0, result.stderr.decode()
    got = np.frombuffer(result.stdout, dtype="<f4").reshape(len(ids), -1)  # (T, V)
    with torch.no_grad():
        want = model(torch.tensor([ids]))[0][0].numpy()  # (T, V)
    assert np.abs(want).max() > 1  # not comparing nothing with nothing
    assert np.abs(got - want).max() < 1e-3, np.abs(got - want).max()


def test_stops_when_full(exe, path, tok, model):
    ctx = model.config.ctx
    result = run(exe, path, "--logits", stdin=b"5 " * (ctx + 10))
    assert len(result.stdout) == ctx * tok.vocab_size * 4


def test_same_tokens(exe, path, tok):
    for text in (TEXT, "", " ", "   ", "a", "\n\n  hi \t x_1!?  \r\n", " “ok” - ...no", "é É ñ ß", "😎 🔥🔥", "the" * 50):
        result = run(exe, path, "--encode", stdin=text.encode())
        assert result.returncode == 0, result.stderr.decode()
        assert [int(i) for i in result.stdout.split()] == tok.encode(text), repr(text)
    # text that isn't valid utf-8 must not crash it
    assert run(exe, path, "--encode", stdin=b"\xff\xf0\x9f \x80\xe2").returncode == 0


def test_broken_files(exe, path, folder):
    with open(path, "rb") as f:
        good = f.read()
    bad = os.path.join(folder, "bad.bin")
    for data in (b"", b"RAD1", b"nope" + good[4:], good[:-1], good[: len(good) // 2], good + b"x" * 16,
                 good[:4] + b"\xff" * 28 + good[32:]):  # fmt: skip
        with open(bad, "wb") as f:
            f.write(data)
        result = run(exe, bad, "hi")
        assert result.returncode == 1 and b"bad.bin: " in result.stderr, result.stderr.decode()


def test_writes_a_story(exe, path):
    a, b = run(exe, path, "the cat", "1"), run(exe, path, "the cat", "1")
    assert a.returncode == 0 and a.stdout.startswith(b"the cat") and len(a.stdout) > 10
    assert a.stdout == b.stdout  # same seed, same story
    assert EOT.encode() not in a.stdout
    assert run(exe, path, "the cat " * 100).returncode == 1  # too long is an error, not a crash


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(tmp)
        path, tok, model = make_model(tmp)
        test_same_scores(exe, path, tok, model)
        test_stops_when_full(exe, path, tok, model)
        test_same_tokens(exe, path, tok)
        test_broken_files(exe, path, tmp)
        test_writes_a_story(exe, path)
    print("all good")
