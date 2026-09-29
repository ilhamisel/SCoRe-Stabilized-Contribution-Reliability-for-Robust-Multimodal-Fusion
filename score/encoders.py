"""Per-modality temporal encoders.

Deliberately small.  The contribution of this work is the fusion mechanism, not
the backbone, so every fusion variant in the comparison uses identical encoders
and differs only in how the modality representations are combined.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import AttentionPool, LearnedPositionalEncoding


class ModalityEncoder(nn.Module):
    """Project -> temporal context -> masked attention pool.

    Returns both the contextualised sequence and a pooled modality embedding
    ``z`` of size ``d_model``.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_mult: int = 2,
        dropout: float = 0.1,
        max_len: int = 128,
        kind: str = "transformer",
    ) -> None:
        super().__init__()
        self.kind = kind
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(dropout)
        if kind == "transformer":
            self.pos = LearnedPositionalEncoding(d_model, max_len)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * ff_mult,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        elif kind == "gru":
            self.pos = nn.Identity()
            self.encoder = nn.GRU(
                d_model,
                d_model // 2,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )
        else:
            raise ValueError(f"unknown encoder kind: {kind}")
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPool(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """``x``: (B, T, in_dim); ``mask``: (B, T) with 1 for valid steps."""
        h = self.proj(x.transpose(1, 2)).transpose(1, 2)
        h = self.dropout(h)
        if self.kind == "transformer":
            h = self.pos(h)
            h = self.encoder(h, src_key_padding_mask=mask < 0.5)
        else:
            h, _ = self.encoder(h)
        h = self.norm(h)
        h = h * mask.unsqueeze(-1)
        return h, self.pool(h, mask)
