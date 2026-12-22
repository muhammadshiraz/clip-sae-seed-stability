"""TopK and Matryoshka (nested-k) sparse autoencoders.

NOTE: simplified reimplementation. Compare with the paper (arXiv:2502.20578) and the
authors' official code before reporting, and document every difference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    def __init__(self, d: int, n: int, k: int):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, n)
        self.dec = nn.Linear(n, d, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(torch.randn(d, n), dim=0))
            self.enc.weight.copy_(self.dec.weight.T)
            self.enc.bias.zero_()

    def pre_acts(self, x):
        return F.relu(self.enc(x - self.b_pre))

    @staticmethod
    def topk(z, k):
        v, i = z.topk(k, dim=-1)
        return torch.zeros_like(z).scatter_(-1, i, v)

    def encode(self, x, k=None):
        return self.topk(self.pre_acts(x), k or self.k)

    def decode(self, z):
        return self.dec(z) + self.b_pre

    def forward(self, x, k=None):
        z = self.encode(x, k)
        return self.decode(z), z

    def loss(self, x):
        xh, _ = self(x)
        return F.mse_loss(xh, x)

    @torch.no_grad()
    def normalize_decoder(self):
        self.dec.weight.data = F.normalize(self.dec.weight.data, dim=0)


class MatryoshkaSAE(TopKSAE):
    """One dictionary trained to reconstruct well at several nested k values at once."""

    def __init__(self, d: int, n: int, ks=(16, 32, 64, 128), weights=None):
        super().__init__(d, n, max(ks))
        self.ks = sorted(ks)
        self.weights = weights or [1.0 / len(ks)] * len(ks)

    def loss(self, x):
        z = self.pre_acts(x)
        total = 0.0
        for k, w in zip(self.ks, self.weights):
            total = total + w * F.mse_loss(self.decode(self.topk(z, k)), x)
        return total
