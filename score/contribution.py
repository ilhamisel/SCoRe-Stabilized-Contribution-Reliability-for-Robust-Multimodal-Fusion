"""Per-sample modality contribution over coalitions.

The quantity SCoRe supervises the gate with is the change in task utility when
a modality is withheld from a sample,

    c[i, m] = v_i(M) - v_i(M without m),   v_i(S) = -L(F_S(x_i), y_i),

the leave-one-out contribution.  It is the single-permutation special case of
the Shapley value

    phi[i, m] = sum over S of  w(|S|) * [ v_i(S + {m}) - v_i(S) ],
    w(s)      = s! (|M| - s - 1)! / |M|!,

which averages the marginal contribution over every coalition the modality can
join.  Both estimators are implemented, because the cost of exactness is
something the paper prices rather than assumes: leave-one-out needs ``M + 1``
coalition evaluations, the exact value needs ``2 ** M``.

**Why the coalitions are affordable.**  A naive implementation runs the
encoders once per coalition.  It does not have to.  A modality's contribution
to the fusion context is masked *after* encoding (``z = z * a``, ``h = h * a``),
so the encoder output of an unavailable modality is exactly zero.  Running the
encoders once at full availability and then masking their outputs therefore
reproduces a masked-input forward pass exactly, and only the per-modality
heads, the gate and the shared head are re-run per coalition -- all of them
small.  ``tests/test_contribution.py`` checks the equivalence against the
ordinary forward pass rather than assuming it.

The empty coalition needs a definition, since a model with no modality has no
meaningful prediction.  A constant predictor at the training-target mean is the
natural no-information reference and makes ``v(empty)`` the same for every
sample.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .gate import FusionContext
from .heads import uncertainty_features
from .layers import sequence_quality


def all_coalitions(n_mod: int) -> List[Tuple[int, ...]]:
    """Every coalition including the empty one, ordered by size."""
    out: List[Tuple[int, ...]] = []
    for k in range(n_mod + 1):
        out.extend(combinations(range(n_mod), k))
    return out


def shapley_weights(n_mod: int) -> Dict[int, float]:
    """``s! (n - s - 1)! / n!`` for each coalition size ``s``."""
    return {s: factorial(s) * factorial(n_mod - s - 1) / factorial(n_mod)
            for s in range(n_mod)}


class CoalitionEvaluator:
    """Runs a multimodal model under every modality coalition, cheaply."""

    def __init__(self, model, empty_value: float = 0.0) -> None:
        self.model = model
        self.modalities = tuple(model.modalities)
        self.n_mod = len(self.modalities)
        self.coalitions = all_coalitions(self.n_mod)
        self.empty_value = float(empty_value)

    # ---------------------------------------------------------------- private
    def _encode(self, batch: Mapping[str, torch.Tensor], mask: torch.Tensor):
        """Encoder outputs at full availability, plus the zero-input quality."""
        hs, zs, qual_on, qual_off = [], [], [], []
        for m in self.modalities:
            x = batch[m]
            h, z = self.model.encoders[m](x, mask)
            hs.append(h)
            zs.append(z)
            qual_on.append(sequence_quality(x, mask))
            qual_off.append(sequence_quality(torch.zeros_like(x), mask))
        return (torch.stack(hs, dim=1), torch.stack(zs, dim=1),
                torch.stack(qual_on, dim=1), torch.stack(qual_off, dim=1))

    def _context(self, mask, h_full, z_full, qual_on, qual_off,
                 avail: torch.Tensor) -> FusionContext:
        model = self.model
        a = avail.unsqueeze(-1)
        z = z_full * a
        h = h_full * a.unsqueeze(-1)
        qual = torch.where(a > 0.5, qual_on, qual_off)

        mus, lvs, lgs, uncs = [], [], [], []
        for i, m in enumerate(self.modalities):
            o = model.mod_heads[m](z[:, i])
            mus.append(o.mu)
            lvs.append(o.logvar)
            lgs.append(o.logits)
            uncs.append(uncertainty_features(o, model.task))
        return FusionContext(
            z=z, h=h, frame_mask=mask, avail=avail,
            unc=torch.stack(uncs, dim=1), qual=qual,
            mod_mu=torch.stack(mus, dim=1), mod_logvar=torch.stack(lvs, dim=1),
            mod_logits=torch.stack(lgs, dim=1),
        )

    # ----------------------------------------------------------------- public
    @torch.no_grad()
    def coalition_predictions(
        self,
        batch: Mapping[str, torch.Tensor],
        base_avail: Optional[torch.Tensor] = None,
        subsets: Optional[Sequence[Tuple[int, ...]]] = None,
    ) -> Dict[Tuple[int, ...], torch.Tensor]:
        """``mu`` for every coalition, intersected with what is available.

        A coalition never resurrects a modality the batch has already marked
        unavailable: the mask is ``coalition AND base_avail``.

        ``subsets`` restricts the evaluation to the coalitions actually needed.
        Leave-one-out uses ``n_mod + 1`` of them against the exact value's
        ``2 ** n_mod``, and that gap is the cost the comparison prices, so it
        has to be real rather than computed and discarded.
        """
        model = self.model
        mask = model.frame_mask(batch)
        avail0 = batch["avail"] if base_avail is None else base_avail
        h_full, z_full, qual_on, qual_off = self._encode(batch, mask)

        out: Dict[Tuple[int, ...], torch.Tensor] = {}
        B = avail0.shape[0]
        for sub in (self.coalitions if subsets is None else subsets):
            keep = torch.zeros(self.n_mod, device=avail0.device, dtype=avail0.dtype)
            for i in sub:
                keep[i] = 1.0
            avail = avail0 * keep
            if len(sub) == 0 or bool((avail.sum(dim=1) == 0).all()):
                out[sub] = torch.full((B,), self.empty_value,
                                      device=avail0.device, dtype=z_full.dtype)
                continue
            ctx = self._context(mask, h_full, z_full, qual_on, qual_off, avail)
            mu = model.head(model.fusion(ctx).z).mu
            # Samples for which this coalition is entirely unavailable fall back
            # to the no-information reference rather than to a uniform fusion.
            empty_rows = avail.sum(dim=1) < 0.5
            if empty_rows.any():
                mu = torch.where(empty_rows, torch.full_like(mu, self.empty_value), mu)
            out[sub] = mu
        return out

    def leave_one_out(
        self,
        batch: Mapping[str, torch.Tensor],
        y: torch.Tensor,
        base_avail: Optional[torch.Tensor] = None,
        loss: str = "abs",
        clamp: bool = True,
    ) -> torch.Tensor:
        """Leave-one-out contribution, shape ``(B, n_mod)``.

        ``clamp`` floors the contribution at zero, so a modality whose removal
        does not increase the error contributes nothing rather than negatively.
        Setting it False keeps signed contributions, which the Shapley
        formulation admits and which matter for a stream that actively hurts.

        Costs ``n_mod + 1`` coalition evaluations against ``2 ** n_mod``.
        """
        full = tuple(range(self.n_mod))
        needed = [full] + [tuple(i for i in full if i != m) for m in range(self.n_mod)]
        preds = self.coalition_predictions(batch, base_avail, subsets=needed)
        y = y.reshape(-1)
        err = ((lambda p: (p - y).abs()) if loss == "abs"
               else (lambda p: (p - y) ** 2))
        base = err(preds[full])
        out = []
        for m in range(self.n_mod):
            d = err(preds[tuple(i for i in full if i != m)]) - base
            out.append(torch.clamp(d, min=0.0) if clamp else d)
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def shapley(
        self,
        batch: Mapping[str, torch.Tensor],
        y: torch.Tensor,
        base_avail: Optional[torch.Tensor] = None,
        loss: str = "abs",
    ) -> torch.Tensor:
        """Exact per-sample Shapley values, shape ``(B, n_mod)``.

        ``v(S) = -L(F_S(x), y)``, so a positive value means the modality reduces
        error when added, averaged over the orders in which it can be added.
        """
        preds = self.coalition_predictions(batch, base_avail)
        y = y.reshape(-1)
        if loss == "abs":
            values = {s: -(p - y).abs() for s, p in preds.items()}
        elif loss == "sq":
            values = {s: -((p - y) ** 2) for s, p in preds.items()}
        else:
            raise ValueError(f"unknown loss: {loss}")

        w = shapley_weights(self.n_mod)
        phi = torch.zeros(y.shape[0], self.n_mod, device=y.device,
                          dtype=values[()].dtype)
        for m in range(self.n_mod):
            others = [i for i in range(self.n_mod) if i != m]
            for k in range(len(others) + 1):
                for S in combinations(others, k):
                    phi[:, m] += w[k] * (values[tuple(sorted(S + (m,)))]
                                         - values[tuple(sorted(S))])
        return phi


def contribution_targets(
    phi: torch.Tensor,
    avail: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """``softmax(phi / T)`` over the available modalities only.

    The temperature turns a contribution vector into the distribution the gate
    is matched against.  A row with nothing available gets a uniform target
    rather than NaNs.
    """
    neg = torch.finfo(phi.dtype).min
    logits = (phi / max(temperature, 1e-6)).masked_fill(avail < 0.5, neg)
    p = torch.softmax(logits, dim=-1)
    empty = (avail.sum(dim=-1, keepdim=True) < 0.5).expand_as(p)
    return torch.where(empty, torch.full_like(p, 1.0 / p.size(-1)), p)


def normalised_targets(phi: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """Contribution normalised to sum to one over the available modalities.

    The alternative to the temperature-scaled softmax, used by the coordinate-
    wise matching rule.  Rows whose contribution is entirely zero fall back to a
    uniform target.
    """
    d = phi.clamp_min(0.0) * avail
    total = d.sum(dim=-1, keepdim=True)
    unif = avail / avail.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.where(total.abs() < 1e-8, unif, d / total.clamp_min(1e-8))
