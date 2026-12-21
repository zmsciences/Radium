"""
test_model.py: checks for the model. no data files needed.

    python test_model.py
"""

import math

import torch

from model import GPT, MLP, Block, Config, Head, LayerNorm, MultiHeadAttention

B, T, C, H, CTX = 2, 6, 16, 8, 10
N_HEADS = 4
V = 20
TINY = Config(vocab_size=V, ctx=CTX, d_model=C, n_heads=N_HEADS, n_layers=2)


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


def test_multi_head():
    mha = MultiHeadAttention(C, N_HEADS, CTX)
    x = torch.randn(B, T, C)
    assert mha(x).shape == (B, T, C)

    # with proj set to "do nothing", head i's output has to sit in its own slice
    with torch.no_grad():
        mha.proj.weight.copy_(torch.eye(C))
    size = C // N_HEADS
    for i, head in enumerate(mha.heads):
        assert torch.allclose(mha(x)[:, :, i * size : (i + 1) * size], head(x), atol=1e-6)


def test_mlp():
    mlp = MLP(C)
    x = torch.randn(B, T, C)
    assert mlp(x).shape == (B, T, C)
    # tokens don't interact: running token 3 alone gives the same answer
    assert torch.allclose(mlp(x)[:, 3], mlp(x[:, 3:4])[:, 0], atol=1e-6)
    # not linear: doubling the input doesn't just double the output
    assert not torch.allclose(mlp(2 * x), 2 * mlp(x), atol=1e-3)


def test_layer_norm():
    x = torch.randn(B, T, C) * 50 + 7  # badly scaled on purpose
    out = LayerNorm(C)(x)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(B, T), atol=1e-5)
    assert torch.allclose(out.std(dim=-1, unbiased=False), torch.ones(B, T), atol=1e-3)
    assert LayerNorm(C)(torch.ones(B, T, C)).isfinite().all()  # all equal, no divide by 0


def test_block():
    block = Block(C, N_HEADS, CTX)
    x1 = torch.randn(B, T, C)
    assert block(x1).shape == (B, T, C)

    # still no peeking with everything put together
    x2 = x1.clone()
    x2[:, 4:] = torch.randn(B, 2, C)
    assert torch.allclose(block(x1)[:, :4], block(x2)[:, :4], atol=1e-6)

    # every weight gets a gradient, so nothing is disconnected
    block(x1).pow(2).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters())

    # if attention and MLP add nothing, x passes through untouched (that's the residual)
    with torch.no_grad():
        block.attn.proj.weight.zero_()
        block.mlp.down.weight.zero_()
    assert torch.equal(block(x1), x1)


def test_gpt():
    model = GPT(TINY)
    idx = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))
    logits, loss = model(idx, y)
    assert logits.shape == (B, T, V) and loss.shape == ()
    assert model(idx)[1] is None  # no targets, no loss

    # an untrained model should be clueless: every token gets about 1/V, so loss is about ln(V)
    assert abs(loss.item() - math.log(V)) < 0.2

    # the loss, done by hand: average of -log(probability given to the right token)
    probs = torch.softmax(logits, dim=-1)  # (B, T, V)
    by_hand = [-math.log(probs[b, t, y[b, t]].item()) for b in range(B) for t in range(T)]
    assert abs(loss.item() - sum(by_hand) / len(by_hand)) < 1e-4

    # no peeking through the full stack
    idx2 = idx.clone()
    idx2[:, 4:] = (idx[:, 4:] + 1) % V
    assert torch.allclose(logits[:, :4], model(idx2)[0][:, :4], atol=1e-5)

    # but looking back has to work: changing the first token changes the guess at the last one
    idx3 = idx.clone()
    idx3[:, 0] = (idx[:, 0] + 1) % V
    assert not torch.allclose(logits[:, -1], model(idx3)[0][:, -1], atol=1e-5)

    # position matters: the same token repeated still gives different output at each spot
    same = model(torch.zeros(1, T, dtype=torch.int64))[0]  # (1, T, V)
    assert not torch.allclose(same[0, 0], same[0, 1], atol=1e-4)


def test_gpt_size():
    """the target config from AGENTS.md has to land at 6-7M parameters."""
    n = sum(p.numel() for p in GPT(Config(vocab_size=4096)).parameters())
    assert 6_000_000 < n < 7_000_000, n


def test_gpt_can_learn():
    """let a tiny model see one batch over and over. it should memorize it.
    if it can't even do that, something is wired wrong."""
    model = GPT(TINY)
    x = torch.randint(0, V, (4, T + 1))
    idx, y = x[:, :-1].contiguous(), x[:, 1:].contiguous()  # (4, T) each
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(150):
        loss = model(idx, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    # can't reach 0: the first token of a window has nothing before it to go on
    assert loss.item() < 0.6, loss.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    test_shapes_and_weights()
    test_no_peeking()
    test_matches_plain_loops()
    test_multi_head()
    test_mlp()
    test_layer_norm()
    test_block()
    test_gpt()
    test_gpt_size()
    test_gpt_can_learn()
    print("all good")
