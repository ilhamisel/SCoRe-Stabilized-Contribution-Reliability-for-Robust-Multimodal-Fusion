"""Small reusable building blocks shared by the encoders and the fusion gate."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        return x + self.pe[:, : x.size(1)]


class AttentionPool(nn.Module):
    """Masked additive attention pooling over time."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1)
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``h``: (B, T, D); ``mask``: (B, T) with 1 for valid steps."""
        s = self.score(h).squeeze(-1)
        s = s.masked_fill(mask < 0.5, torch.finfo(s.dtype).min)
        w = torch.softmax(s, dim=-1)
        return torch.einsum("bt,btd->bd", w, h)


class MLP(nn.Module):
    def __init__(
        self,
        dims: Sequence[int],
        dropout: float = 0.1,
        act: str = "gelu",
        final_act: bool = False,
    ) -> None:
        super().__init__()
        acts = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            last = i == len(dims) - 2
            if not last or final_act:
                layers.append(acts[act]())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax that ignores entries whose mask is 0 and never returns NaN."""
    neg = torch.finfo(logits.dtype).min
    masked = logits.masked_fill(mask < 0.5, neg)
    w = torch.softmax(masked, dim=dim)
    empty = (mask.sum(dim=dim, keepdim=True) < 0.5).expand_as(w)
    return torch.where(empty, torch.full_like(w, 1.0 / w.size(dim)), w)


def sequence_quality(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Input-level signal-quality descriptors for one modality, shape (B, 4).

    Over the valid part of the sequence: mean absolute activation, temporal
    standard deviation, the fraction of frames carrying any signal, and the
    normalised frame-to-frame difference energy (a jitter proxy).  Computed from
    the input only, never from labels, and fed to the fusion gate.
    """
    m = mask.unsqueeze(-1)
    denom = m.sum(dim=1).clamp_min(1.0)
    absmean = (x.abs() * m).sum(dim=(1, 2)) / (denom.squeeze(-1) * x.size(-1))
    mu = (x * m).sum(dim=1) / denom
    var = ((x - mu.unsqueeze(1)) ** 2 * m).sum(dim=1) / denom
    tstd = var.mean(dim=-1).clamp_min(0.0).sqrt()
    frame_energy = (x.abs().sum(dim=-1) > 1e-6).float()
    nonzero = (frame_energy * mask).sum(dim=1) / denom.squeeze(-1)
    diff = (x[:, 1:] - x[:, :-1]).abs().mean(dim=-1)
    dmask = mask[:, 1:] * mask[:, :-1]
    jitter = (diff * dmask).sum(dim=1) / dmask.sum(dim=1).clamp_min(1.0)
    q = torch.stack([absmean, tstd, nonzero, jitter], dim=-1)
    return torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Heteroscedastic Gaussian negative log-likelihood, per element."""
    inv = torch.exp(-logvar)
    const = float(torch.log(torch.tensor(2 * torch.pi)))
    return 0.5 * (logvar + inv * (y - mu) ** 2 + const)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)
