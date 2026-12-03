"""The notebook's single-layer tanh RNN with a linear output head."""

import torch
from torch import nn


class RNN(nn.Module):
    def __init__(self, d=1, m=1):
        super().__init__()
        self.d, self.m = d, m
        self.rnn = nn.RNN(d, m, num_layers=1, batch_first=True)
        self.head = nn.Linear(m, d)

    def forward(self, x, h_ini=None, chunk_size=32000):
        if x.ndim != 2 or x.shape[1] != self.d or len(x) == 0:
            raise ValueError("Expected a nonempty unbatched sequence (T, d).")
        if chunk_size < 0:
            raise ValueError("chunk_size must be nonnegative (0 disables chunking).")
        chunks = x.split(chunk_size) if chunk_size else (x,)
        predictions, h = [], h_ini
        for chunk in chunks:
            out, h = self.rnn(chunk.contiguous(), h)
            predictions.append(self.head(out))
        # No detach: gradients propagate across every chunk (full BPTT).
        return torch.cat(predictions, dim=0), h
