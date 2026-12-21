"""
test_model.py: checks for the model. no data files needed.

    python test_model.py
"""

import math

import torch

from model import Head

B, T, C, H, CTX = 2, 6, 16, 8, 10


def test_shapes_and_weights():
    head = Head(C, H, CTX)
    x = torch.randn(B, T, C)  # T < CTX on purpose, short windows have to work too
    assert head(x).shape == (B, T, H)

    w = head.attention_weights(x)  # (B, T, T)
    assert w.shape == (B, T, T)
    assert torch.allclose(w.sum(dim=-1), torch.ones(B, T))  # every row adds up to 1
    assert (w.triu(diagonal=1) == 0).all()  # nothing above the diagonal = nothing from the future


def test_no_peeking():
    """change the last 2 tokens. everything before them has to come out identical."""
    head = Head(C, H, CTX)
    x1 = torch.randn(B, T, C)
    x2 = x1.clone()
    x2[:, 4:] = torch.randn(B, 2, C)

    out1, out2 = head(x1), head(x2)
    assert torch.allclose(out1[:, :4], out2[:, :4])
    assert not torch.allclose(out1[:, 4:], out2[:, 4:])  # and the changed ones do change


def test_matches_plain_loops():
    """the same math written as C-style loops, one number at a time. slow but nothing is hidden."""
    head = Head(C, H, CTX)
    x = torch.randn(B, T, C)
    q, k, v = head.query(x), head.key(x), head.value(x)  # (B, T, H) each

    expected = torch.zeros(B, T, H)
    for b in range(B):
        for t in range(T):
            # score token t against tokens 0..t. the loop just never visits the future
            scores = []
            for s in range(t + 1):
                dot = sum(q[b, t, h].item() * k[b, s, h].item() for h in range(H))
                scores.append(dot / math.sqrt(H))

            # softmax: e^score / sum of all e^score
            exps = [math.exp(a) for a in scores]
            total = sum(exps)

            # weighted average of the values
            for h in range(H):
                expected[b, t, h] = sum(exps[s] / total * v[b, s, h].item() for s in range(t + 1))

    assert torch.allclose(head(x), expected, atol=1e-5)


if __name__ == "__main__":
    torch.manual_seed(0)
    test_shapes_and_weights()
    test_no_peeking()
    test_matches_plain_loops()
    print("all good")
