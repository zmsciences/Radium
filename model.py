"""
model.py: the model itself, built up one PR at a time.

so far: one causal self-attention head.

shapes: B = batch, T = tokens in the window, C = d_model (numbers per token),
        H = head_size (numbers per token inside this head)
"""

import math

import torch
import torch.nn as nn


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
