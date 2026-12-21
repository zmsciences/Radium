"""
model.py: the whole model. token ids go in, a guess for the next token comes out.

read it top to bottom: Head -> MultiHeadAttention -> MLP -> LayerNorm -> Block -> GPT

shapes: B = batch, T = tokens in the window, C = d_model (numbers per token),
        H = head_size (numbers per token inside one head), H = C / n_heads,
        V = vocab size (how many different tokens exist)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """one attention head: lets every token pull in information from the tokens before it.

    each token arrives as a vector of C numbers and gets turned into three smaller vectors:
        query q: what am i looking for?
        key   k: what do i contain?
        value v: what do i hand over if someone picks me?

    token t compares its q with the k of every token up to and including itself. the better
    the match, the more of that token's v it takes. the result is a weighted average of v's."""

    def __init__(self, d_model, head_size, ctx):
        super().__init__()
        # three learned matrices. nn.Linear without bias is just x @ W
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)

        # True on and below the diagonal: row t may look at columns 0..t
        #   1 0 0
        #   1 1 0
        #   1 1 1
        # a buffer moves to the gpu with the model but is not trained.
        # persistent=False keeps it out of checkpoints, since we can always rebuild it
        mask = torch.tril(torch.ones(ctx, ctx, dtype=torch.bool))  # (ctx, ctx)
        self.register_buffer("mask", mask, persistent=False)

    def attention_weights(self, x):
        """x: (B, T, C) -> weights: (B, T, T). weights[b, t, s] = how much token t takes from token s."""
        T = x.shape[1]
        q = self.query(x)  # (B, T, H)
        k = self.key(x)  # (B, T, H)

        # dot product of every q with every k. big number = good match
        scores = q @ k.transpose(1, 2)  # (B, T, H) @ (B, H, T) -> (B, T, T)

        # a dot product adds up H terms, so it grows with H. dividing by sqrt(H) keeps it
        # at a normal size. without this softmax puts almost everything on one token
        # and the gradients get close to zero
        scores = scores / math.sqrt(k.shape[-1])  # (B, T, T)

        # no peeking: the future gets -inf, and softmax turns -inf into exactly 0
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # (B, T, T)

        # each row becomes positive numbers that add up to 1
        return torch.softmax(scores, dim=-1)  # (B, T, T)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, H)"""
        weights = self.attention_weights(x)  # (B, T, T)
        v = self.value(x)  # (B, T, H)
        return weights @ v  # (B, T, T) @ (B, T, H) -> (B, T, H)


class MultiHeadAttention(nn.Module):
    """several heads side by side, each free to look for something different.

    with C=256 and 8 heads, each head works with H=32 numbers per token. gluing the
    8 results together gives 256 again."""

    def __init__(self, d_model, n_heads, ctx):
        super().__init__()
        assert d_model % n_heads == 0, "d_model has to split evenly between the heads"
        head_size = d_model // n_heads
        self.heads = nn.ModuleList([Head(d_model, head_size, ctx) for _ in range(n_heads)])
        # after gluing, numbers 0..31 only know about head 0, 32..63 only about head 1, etc.
        # this matrix mixes them
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C)"""
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # n_heads * (B, T, H) -> (B, T, C)
        return self.proj(out)  # (B, T, C)


class MLP(nn.Module):
    """processes each token on its own. attention gathers information, this works on it.

    no token sees another one here, that only happens in attention."""

    def __init__(self, d_model):
        super().__init__()
        self.up = nn.Linear(d_model, 4 * d_model, bias=False)  # 4x wider = more room to work
        self.down = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C)"""
        x = self.up(x)  # (B, T, 4C)
        # gelu is roughly max(0, x) with a smooth corner. without something non-linear here,
        # up and down would collapse into one single matrix
        x = F.gelu(x)  # (B, T, 4C)
        return self.down(x)  # (B, T, C)


class LayerNorm(nn.Module):
    """rescales each token's C numbers to average 0 and spread 1, so values don't blow up
    or fade away as they go through many layers."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))  # (C,)  learned, starts as "do nothing"
        self.shift = nn.Parameter(torch.zeros(d_model))  # (C,)  same
        self.eps = eps  # avoids dividing by 0 when all C numbers are equal

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C)"""
        mean = x.mean(dim=-1, keepdim=True)  # (B, T, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (B, T, 1)
        x = (x - mean) / torch.sqrt(var + self.eps)  # (B, T, C)
        return x * self.scale + self.shift  # (B, T, C)


class Block(nn.Module):
    """one layer of the transformer: attention, then MLP.

    x = x + something is called a residual connection. each part only ADDS a correction to x,
    like `x[i] += delta[i]`, it never replaces x. in training, gradients can flow straight back
    through that +, which is what makes deep stacks trainable."""

    def __init__(self, d_model, n_heads, ctx):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, ctx)
        self.norm2 = LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C). same shape in and out, so blocks can be stacked."""
        x = x + self.attn(self.norm1(x))  # (B, T, C)  tokens share information
        x = x + self.mlp(self.norm2(x))  # (B, T, C)  each token processes what it got
        return x


@dataclass
class Config:
    """every size in the model. vocab_size comes from the tokenizer, the rest is our target config."""

    vocab_size: int  # V
    ctx: int = 256  # longest window the model can see (max T)
    d_model: int = 256  # C
    n_heads: int = 8
    n_layers: int = 6


class GPT(nn.Module):
    """the full model: ids -> vectors -> blocks -> one score per possible next token."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config
        # two lookup tables, like float table[V][C]. row i is the vector for token i.
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)  # which token is it
        # attention by itself can't tell what order earlier tokens came in, so position gets a vector too
        self.pos_emb = nn.Embedding(c.ctx, c.d_model)  # where in the window is it
        self.blocks = nn.ModuleList([Block(c.d_model, c.n_heads, c.ctx) for _ in range(c.n_layers)])
        self.norm = LayerNorm(c.d_model)
        self.to_logits = nn.Linear(c.d_model, c.vocab_size, bias=False)

        # start with small random weights. then all scores start close to 0, so the untrained
        # model thinks every token is about equally likely instead of being confidently wrong
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids, targets: (B, T) the correct next tokens (y from get_batch).

        returns logits (B, T, V) and the loss (one number, or None without targets).
        logits[b, t, i] = score for "token i comes after position t". higher = more likely."""
        B, T = idx.shape
        assert T <= self.config.ctx, f"window of {T} tokens is longer than ctx={self.config.ctx}"

        pos = torch.arange(T, device=idx.device)  # (T,)  0, 1, 2, ...
        x = self.tok_emb(idx) + self.pos_emb(pos)  # (B, T, C) + (T, C) -> (B, T, C)
        for block in self.blocks:
            x = block(x)  # (B, T, C)
        logits = self.to_logits(self.norm(x))  # (B, T, C) -> (B, T, V)

        if targets is None:
            return logits, None

        # cross entropy: softmax the scores into probabilities, then loss = -log(probability of
        # the right token), averaged over all B*T guesses. sure and right = near 0, sure and wrong = big
        V = logits.shape[-1]
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))  # scalar
        return logits, loss
