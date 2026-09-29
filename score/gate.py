"""The SCoRe fusion gate.

For every sample and every modality the gate produces a scalar reliability
logit from

* the modality embedding ``z_m`` (what was said),
* single-pass uncertainty ``u_m`` = [aleatoric scale, predictive entropy],
* the availability indicator ``a_m``,
* input-level quality descriptors ``q_m``,
* a learned corruption score ``c_m``, trained self-supervised against the
  severity actually injected by the training-time augmentation.

The reliability is therefore not a monotone transform of uncertainty: a
modality can be confident yet unreliable -- a corrupted stream the encoder has
not learned to doubt -- and the corruption head exists precisely to expose that
case to the gate.

Fusion weights are a masked softmax of the reliability logits at temperature
``tau``, so the gate can interpolate between a soft average and a hard modality
selection.

**Gate score.**  ``gate_score="logit"`` feeds the pre-sigmoid reliability logit
``a`` to the softmax; ``gate_score="sigmoid"`` feeds the squashed reliability
``r = sigmoid(a)``.  Because ``r`` lies in (0, 1), the largest achievable ratio
between two weights under the squashed form is ``exp(1/tau)`` no matter how
certain the gate is, which lets the gate rank modalities correctly while barely
acting on the ranking.  The published configuration uses the logit form.
``r`` is computed either way and remains the quantity the contribution
objectives supervise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

import torch
import torch.nn as nn

from .layers import MLP, masked_softmax


@dataclass
class FusionContext:
    """Everything the gate sees for one batch."""

    z: torch.Tensor           # (B, M, D) pooled modality embeddings
    h: torch.Tensor           # (B, M, T, D) contextualised sequences
    frame_mask: torch.Tensor  # (B, T)
    avail: torch.Tensor       # (B, M) 1 where the modality is present
    unc: torch.Tensor         # (B, M, 2)
    qual: torch.Tensor        # (B, M, 4)
    mod_mu: torch.Tensor      # (B, M)
    mod_logvar: torch.Tensor  # (B, M)
    mod_logits: torch.Tensor  # (B, M, C)


@dataclass
class FusionOutput:
    z: torch.Tensor
    weights: torch.Tensor
    aux: Dict[str, torch.Tensor] = field(default_factory=dict)


class ContributionGate(nn.Module):
    """Reliability-weighted convex combination of the modality embeddings."""

    level = "representation"

    def __init__(
        self,
        d_model: int,
        n_mod: int = 3,
        dropout: float = 0.1,
        use_uncertainty: bool = True,
        use_quality: bool = True,
        use_corruption: bool = True,
        gate: str = "dynamic",
        hidden: int = 64,
        gate_score: str = "logit",
        temp: str = "fixed",
        tau_init: float = 0.25,
        tau_min: float = 0.05,
    ) -> None:
        super().__init__()
        if gate_score not in ("sigmoid", "logit"):
            raise ValueError(f"unknown gate_score: {gate_score}")
        if temp not in ("exp", "softplus", "fixed"):
            raise ValueError(f"unknown temp: {temp}")
        if gate not in ("dynamic", "static", "fixed"):
            raise ValueError(f"unknown gate mode: {gate}")
        self.n_mod = n_mod
        self.use_uncertainty = use_uncertainty
        self.use_quality = use_quality
        self.use_corruption = use_corruption
        self.gate_mode = gate
        self.gate_score = gate_score
        self.temp_mode = temp
        self.tau_min = float(tau_min)

        self.corruption_head = MLP([d_model, hidden, 1], dropout=dropout)
        in_dim = d_model + 1  # z_m + availability
        if use_uncertainty:
            in_dim += 2
        if use_quality:
            in_dim += 4
        if use_corruption:
            in_dim += 1
        self.gate_mlp = MLP([in_dim, hidden, 1], dropout=dropout)
        self.static_logits = nn.Parameter(torch.zeros(n_mod))
        self.value = nn.Linear(d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)

        # Each parameterisation is initialised so that the initial temperature
        # equals ``tau_init`` exactly, which keeps the variants comparable at
        # step 0.
        tau_init = float(tau_init)
        if temp == "exp":
            self.log_temp = nn.Parameter(torch.tensor(math.log(tau_init)))
        elif temp == "softplus":
            target = max(tau_init - self.tau_min, 1e-4)
            self.theta_temp = nn.Parameter(torch.tensor(math.log(math.expm1(target))))
        else:
            self.register_buffer("fixed_temp", torch.tensor(tau_init))

    def temperature(self) -> torch.Tensor:
        """Current fusion temperature, always strictly positive."""
        if self.temp_mode == "exp":
            return torch.exp(self.log_temp).clamp_min(1e-3)
        if self.temp_mode == "softplus":
            return self.tau_min + nn.functional.softplus(self.theta_temp)
        return self.fixed_temp

    def forward(self, ctx: FusionContext) -> FusionOutput:
        B, M, _ = ctx.z.shape
        c_logit = self.corruption_head(ctx.z).squeeze(-1)  # (B, M)
        c = torch.sigmoid(c_logit)

        parts = [ctx.z, ctx.avail.unsqueeze(-1)]
        if self.use_uncertainty:
            parts.append(ctx.unc)
        if self.use_quality:
            parts.append(ctx.qual)
        if self.use_corruption:
            parts.append(c.unsqueeze(-1))
        a = self.gate_mlp(torch.cat(parts, dim=-1)).squeeze(-1)  # (B, M)
        r = torch.sigmoid(a)

        if self.gate_mode == "dynamic":
            score = a if self.gate_score == "logit" else r
            logits = score / self.temperature()
        elif self.gate_mode == "static":       # learned but sample-independent
            logits = self.static_logits.unsqueeze(0).expand(B, M)
        else:                                  # uniform over available streams
            logits = torch.zeros(B, M, device=ctx.z.device, dtype=ctx.z.dtype)

        w = masked_softmax(logits, ctx.avail, dim=-1)
        z = torch.einsum("bm,bmd->bd", w, self.value(ctx.z))
        return FusionOutput(
            z=self.out_norm(z),
            weights=w,
            aux={
                "reliability": r,
                "reliability_logit": a,
                "corruption_score": c,
                "corruption_logit": c_logit,
            },
        )
