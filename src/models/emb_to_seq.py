"""EmbToSeq: project one embedding vector into a short sequence of encoder inputs.

Paper (Sec. 3.2):  EmbToSeq(e) = W2 sigma(W1 e),  W1 in R^{d x d},  W2 in R^{(s*d_enc) x d}
The output (B, s*d_enc) is reshaped to (B, s, d_enc) so it can be fed to the
T5 encoder like s token embeddings.

The paper leaves sigma unspecified; the official code uses GELU, with a dropout
layer between W1 and the activation. The module layout here
(Linear, Dropout, GELU, Linear) mirrors the official ``embedding_transform`` so
that index 0 is W1 and index 3 is W2, which lets the released checkpoints load
by renaming key prefixes only.

Shapes (GTR-base + T5-base, s = 16):
    e:   (B, 768)
    W1:  768 -> 768
    W2:  768 -> 16 * 768 = 12288
    out: (B, 16, 768)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EmbToSeq(nn.Module):
    def __init__(self, embedder_dim: int, encoder_dim: int, seq_len: int, dropout: float = 0.0):
        super().__init__()
        self.embedder_dim = embedder_dim
        self.encoder_dim = encoder_dim
        self.seq_len = seq_len
        self.net = nn.Sequential(
            nn.Linear(embedder_dim, embedder_dim),  # W1 (bottleneck dim = d, as in the paper)
            nn.Dropout(dropout),
            nn.GELU(),  # sigma
            nn.Linear(embedder_dim, encoder_dim * seq_len),  # W2
        )

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        if e.dim() != 2 or e.shape[1] != self.embedder_dim:
            raise ValueError(f"expected (B, {self.embedder_dim}) embedding, got {tuple(e.shape)}")
        out = self.net(e)
        return out.reshape(e.shape[0], self.seq_len, self.encoder_dim)
