"""Configuration and assembly of the contribution objectives.

Every field is off by default, so a model that does not ask for the
contribution terms trains exactly as the plain gated baseline does.  The
published configuration switches on leave-one-out contribution, the EMA
teacher, KL matching and pairwise ranking, and leaves exact Shapley off.

The component ablation in the paper varies exactly one field per row:

===============================  =====================================
Row                              Field varied
===============================  =====================================
w/o EMA teacher                  ``ema_teacher``
w/o KL matching                  ``matching``
w/o ranking                      ``rank``
Exact Shapley                    ``target``
===============================  =====================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .contribution import contribution_targets, normalised_targets
from .losses import kl_matching_loss, mse_matching_loss, pairwise_ranking_loss


@dataclass
class ScoreObjective:
    #: Match the fusion gate to the contribution target.
    match: bool = False
    lambda_match: float = 1.0
    #: Temperature of the softmax that turns a contribution vector into a
    #: target distribution.
    temperature: float = 0.5
    #: How the gate is matched to the target.  ``kl`` treats both as
    #: distributions; ``mse`` matches them coordinate-wise.
    matching: str = "kl"
    #: Which contribution estimate supervises the gate.  ``loo`` measures it
    #: against the grand coalition only; ``shapley`` averages the marginal
    #: contribution over all ``2 ** M`` coalitions.
    target: str = "loo"
    #: Floor the leave-one-out contribution at zero.
    loo_clamp: bool = True
    #: Epochs to train before the contribution terms switch on.  Early in
    #: training the coalition predictions come from a network that cannot yet
    #: predict, so the target is noise.  ``0`` reproduces the published run.
    warmup_epochs: int = 0
    #: Whether the EMA teacher starts tracking from step zero or only once the
    #: contribution terms switch on.
    teacher_from_warmup: bool = False
    #: Pairwise ranking loss on the gate's pre-sigmoid logits.
    rank: bool = False
    lambda_rank: float = 0.5
    rank_epsilon: float = 1e-3
    #: EMA teacher producing the coalition predictions the contributions use.
    ema_teacher: bool = False
    ema_beta: float = 0.999
    #: Value of ``v(empty)``, the no-information reference.  Set by the trainer
    #: from the mean of the training targets.
    empty_value: float = 0.0

    @property
    def needs_coalitions(self) -> bool:
        return self.match or self.rank

    @property
    def needs_exact_shapley(self) -> bool:
        return self.needs_coalitions and self.target == "shapley"


def contribution_terms(
    out,
    batch: Dict[str, torch.Tensor],
    obj: ScoreObjective,
    evaluator,
    teacher_evaluator=None,
    epoch: int = 0,
    logs: Optional[Dict[str, float]] = None,
):
    """The contribution objectives, or ``None`` when they are all off.

    Targets are always detached: a contribution produced by the model must not
    receive gradient through its own definition, and the EMA teacher -- when
    used -- is a separate, never-optimised copy.

    A single contribution tensor is computed per batch and *both* the matching
    target and the ranking loss consume it.  With ``loo_clamp`` on, the ranking
    term therefore supervises the order between helpful and non-helpful
    modalities rather than the order among modalities that were all clamped to
    zero: pairs whose clamped values differ by less than ``rank_epsilon`` are
    dropped.
    """
    logs = {} if logs is None else logs
    total = None

    def add(name: str, value: torch.Tensor, weight: float) -> None:
        nonlocal total
        logs[name] = float(value.detach())
        term = weight * value
        total = term if total is None else total + term

    if not (obj.needs_coalitions and out.weights is not None
            and epoch >= obj.warmup_epochs):
        return total, logs

    avail = batch["avail"]
    y = batch["label"].reshape(-1)
    ev = teacher_evaluator if teacher_evaluator is not None else evaluator

    with torch.no_grad():
        if obj.target == "loo":
            phi = ev.leave_one_out(batch, y, base_avail=avail,
                                   clamp=obj.loo_clamp).detach()
        else:
            phi = ev.shapley(batch, y, base_avail=avail).detach()
    logs["contribution_absmean"] = float(phi.abs().mean())

    if obj.match:
        if obj.matching == "mse":
            tgt = normalised_targets(phi, avail)
            add("loss_match", mse_matching_loss(out.weights, tgt.detach(), avail),
                obj.lambda_match)
        else:
            tgt = contribution_targets(phi, avail, obj.temperature)
            add("loss_match", kl_matching_loss(out.weights, tgt, avail),
                obj.lambda_match)

    if obj.rank:
        logit = out.aux.get("reliability_logit")
        if logit is not None:
            add("loss_rank",
                pairwise_ranking_loss(logit, phi, avail, obj.rank_epsilon),
                obj.lambda_rank)

    return total, logs
