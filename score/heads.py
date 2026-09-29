"""Prediction heads.

Every head emits a predictive distribution rather than a point estimate:

* ``mu``/``logvar`` parameterise a heteroscedastic Gaussian over the sentiment
  intensity, giving an aleatoric uncertainty in a single forward pass;
* ``logits`` parameterise a categorical distribution over the discretised
  sentiment levels, giving a predictive entropy.

Single-pass uncertainty matters here: the fusion gate consumes per-modality
uncertainty at training time for every sample, so a sampling-based estimator
would multiply training cost by its sample count.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn

from .layers import MLP, entropy_from_logits

LOGVAR_MIN, LOGVAR_MAX = -6.0, 3.0


class HeadOutput(NamedTuple):
    mu: torch.Tensor      # (B,)
    logvar: torch.Tensor  # (B,)
    logits: torch.Tensor  # (B, C)


class PredictiveHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden: int = 128,
        n_classes: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.trunk = MLP([d_model, hidden], dropout=dropout, final_act=True)
        self.mu = nn.Linear(hidden, 1)
        self.logvar = nn.Linear(hidden, 1)
        self.cls = nn.Linear(hidden, n_classes)

    def forward(self, z: torch.Tensor) -> HeadOutput:
        h = self.trunk(z)
        mu = self.mu(h).squeeze(-1)
        logvar = self.logvar(h).squeeze(-1).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return HeadOutput(mu=mu, logvar=logvar, logits=self.cls(h))


def uncertainty_features(out: HeadOutput, task: str = "regression") -> torch.Tensor:
    """Per-sample uncertainty descriptors, shape (B, 2).

    Regression: ``[aleatoric std, predictive entropy]``.
    Classification: ``[predictive entropy, 1 - max class probability]``.  The
    Gaussian scale carries no meaning without a continuous target, so feeding it
    to the gate would only add noise.
    """
    ent = entropy_from_logits(out.logits)
    if task == "regression":
        return torch.stack([torch.exp(0.5 * out.logvar), ent], dim=-1)
    margin = 1.0 - torch.softmax(out.logits, dim=-1).max(dim=-1).values
    return torch.stack([ent, margin], dim=-1)
