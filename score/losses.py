"""Training objectives.

The total loss has two groups of terms.  The first is the task objective and
the auxiliary supervision every variant in the comparison shares::

    L_base = L_task(fused)
           + lambda_mod  * mean_m L_task(modality m)     (deep supervision)
           + lambda_corr * L_corruption                  (self-supervised)
           + lambda_rel  * L_reliability                 (error-aligned gate)

``L_task`` combines a beta-weighted heteroscedastic Gaussian NLL (plain
Gaussian NLL under-fits the mean, because low-variance points dominate the
gradient), an L1 term that keeps point accuracy competitive with the regression
baselines, and a cross-entropy on the discretised sentiment that supplies the
categorical predictive distribution.

The second group is what distinguishes SCoRe: the contribution objectives::

    L_score = lambda_match * L_match(gate, contribution target)
            + lambda_rank  * L_rank(gate logits, contribution order)

``L_match`` is a KL divergence to the temperature-scaled contribution
distribution; ``L_rank`` is a pairwise logistic loss on the ordering the
contributions imply.  Both targets are detached: a contribution produced by the
model must not receive gradient through its own definition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

LOG2PI = 1.8378770664093453


@dataclass
class LossWeights:
    nll: float = 1.0
    l1: float = 1.0
    ce: float = 0.3
    modality: float = 0.5
    corruption: float = 0.3
    reliability: float = 0.5
    beta_nll: float = 0.5
    rel_tau: float = 0.5


# --------------------------------------------------------------------------- #
# Task objective
# --------------------------------------------------------------------------- #
def beta_nll(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    y: torch.Tensor,
    beta: float = 0.5,
    reduce: bool = True,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Beta-weighted heteroscedastic Gaussian negative log-likelihood."""
    var = torch.exp(logvar)
    nll = 0.5 * (logvar + (y - mu) ** 2 / var.clamp_min(1e-6) + LOG2PI)
    if beta > 0:
        nll = nll * var.detach() ** beta
    if weight is not None:
        nll = nll * weight
        return nll.sum() / weight.sum().clamp_min(1.0) if reduce else nll
    return nll.mean() if reduce else nll


def task_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    logits: torch.Tensor,
    y: torch.Tensor,
    y_cls: torch.Tensor,
    w: LossWeights,
    weight: Optional[torch.Tensor] = None,
    task: str = "regression",
    class_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if task == "classification":
        # No continuous target exists, so the categorical head carries the task
        # on its own.
        ce = F.cross_entropy(logits, y_cls, weight=class_weight, reduction="none")
        if weight is None:
            return ce.mean()
        return (ce * weight).sum() / weight.sum().clamp_min(1.0)
    if weight is None:
        l_nll = beta_nll(mu, logvar, y, w.beta_nll)
        l_l1 = F.l1_loss(mu, y)
        l_ce = F.cross_entropy(logits, y_cls)
    else:
        den = weight.sum().clamp_min(1.0)
        l_nll = beta_nll(mu, logvar, y, w.beta_nll, weight=weight)
        l_l1 = ((mu - y).abs() * weight).sum() / den
        l_ce = (F.cross_entropy(logits, y_cls, reduction="none") * weight).sum() / den
    return w.nll * l_nll + w.l1 * l_l1 + w.ce * l_ce


def reliability_alignment_loss(
    weights: torch.Tensor,
    err: torch.Tensor,
    avail: torch.Tensor,
    tau: float = 0.5,
) -> torch.Tensor:
    """Push fusion weights towards the per-sample modality-competence profile.

    The target is the softmax of the negative per-modality error.  It is
    detached, so this supervises the gate rather than the modality heads, and it
    is applied only where at least two modalities survive.
    """
    neg = -err / max(tau, 1e-3)
    neg = neg.masked_fill(avail < 0.5, torch.finfo(neg.dtype).min)
    tgt = torch.softmax(neg, dim=-1)
    valid = (avail.sum(dim=-1) >= 2).float()
    ce = -(tgt * torch.log(weights.clamp_min(1e-8))).sum(dim=-1)
    return (ce * valid).sum() / valid.sum().clamp_min(1.0)


def corruption_loss(
    corruption_logit: torch.Tensor,
    severity: torch.Tensor,
    avail: torch.Tensor,
) -> torch.Tensor:
    """Self-supervised detection of how badly a present modality was degraded.

    The target is the severity the training-time augmentation actually injected,
    which is known without any label.
    """
    bce = F.binary_cross_entropy_with_logits(corruption_logit, severity,
                                             reduction="none")
    return (bce * avail).sum() / avail.sum().clamp_min(1.0)


def modality_competence(out, y: torch.Tensor, y_cls: torch.Tensor,
                        task: str) -> torch.Tensor:
    """Per-sample, per-modality loss used as the reliability target (detached)."""
    if task == "classification":
        B, M, C = out.mod_logits.shape
        ce = F.cross_entropy(
            out.mod_logits.reshape(B * M, C),
            y_cls.unsqueeze(1).expand(B, M).reshape(B * M),
            reduction="none",
        )
        return ce.view(B, M).detach()
    return (out.mod_mu.detach() - y.unsqueeze(-1)).abs()


# --------------------------------------------------------------------------- #
# Contribution objectives
# --------------------------------------------------------------------------- #
def kl_matching_loss(
    weights: torch.Tensor,   # (B, M) fusion weights, sum to 1 over available
    target: torch.Tensor,    # (B, M) contribution target distribution, detached
    avail: torch.Tensor,     # (B, M)
) -> torch.Tensor:
    """``KL(target || weights)``, restricted to the available modalities.

    KL rather than cross-entropy so the loss is zero at a perfect match and the
    reported number is interpretable on its own.
    """
    w = weights.clamp_min(1e-8)
    t = target.clamp_min(0.0)
    mask = (avail > 0.5).float()
    kl = (t * (torch.log(t.clamp_min(1e-8)) - torch.log(w))) * mask
    per_sample = kl.sum(dim=-1)
    usable = mask.sum(dim=-1) > 0
    return per_sample[usable].mean() if usable.any() else weights.sum() * 0.0


def mse_matching_loss(
    weights: torch.Tensor,
    target: torch.Tensor,
    avail: torch.Tensor,
) -> torch.Tensor:
    """Coordinate-wise squared error between the gate and the target.

    The alternative matching rule: the target is normalised to sum to one and
    matched coordinate-wise, without treating either side as a distribution.
    It differs from the KL form in what it is insensitive to -- squared error
    penalises absolute deviation per modality and is indifferent to whether the
    *ordering* survives, while KL is dominated by the modalities the target puts
    mass on.

    Averaged over available modalities per sample, then over samples, so the
    scale is comparable across rows with different numbers of streams present.
    """
    mask = (avail > 0.5).float()
    se = ((weights - target) ** 2) * mask
    n = mask.sum(dim=-1)
    usable = n > 0
    if not usable.any():
        return weights.sum() * 0.0
    return (se.sum(dim=-1)[usable] / n[usable]).mean()


def pairwise_ranking_loss(
    logits: torch.Tensor,   # (B, M) pre-sigmoid reliability logits
    phi: torch.Tensor,      # (B, M) contribution values, detached
    avail: torch.Tensor,    # (B, M)
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """Pairwise logistic loss on the ordering the contributions imply.

    Pairs whose contributions differ by less than ``epsilon`` are dropped: their
    order is not a fact about the sample, and supervising it would inject noise.
    ``epsilon`` is a configuration value, not a tuned one.

    Matching a distribution constrains the gate's *magnitudes*; this term
    constrains its *order*, which is what survives when the magnitudes are
    noisy.
    """
    B, M = logits.shape
    total = logits.new_zeros(())
    count = logits.new_zeros(())
    for m in range(M):
        for n in range(m + 1, M):
            d = phi[:, m] - phi[:, n]
            keep = (avail[:, m] > 0.5) & (avail[:, n] > 0.5) & (d.abs() > epsilon)
            if not bool(keep.any()):
                continue
            sign = torch.sign(d[keep])
            margin = logits[keep, m] - logits[keep, n]
            total = total + F.softplus(-sign * margin).sum()
            count = count + keep.sum()
    return total / count.clamp_min(1.0)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def base_loss(
    out,
    batch: Dict[str, torch.Tensor],
    w: LossWeights,
    use_modality_supervision: bool = True,
    use_reliability_loss: bool = True,
    use_corruption_loss: bool = True,
    task: str = "regression",
    class_weight: Optional[torch.Tensor] = None,
):
    """Task loss plus the auxiliary terms every variant shares."""
    y = batch["label"]
    y_cls = batch["label_cls"]
    avail = batch["avail"]
    logs: Dict[str, float] = {}

    total = task_loss(out.mu, out.logvar, out.logits, y, y_cls, w,
                      task=task, class_weight=class_weight)
    logs["loss_task"] = float(total.detach())

    if use_modality_supervision and out.mod_logits is not None:
        acc = 0.0
        n_mod = out.mod_logits.size(1)
        for i in range(n_mod):
            acc = acc + task_loss(
                out.mod_mu[:, i], out.mod_logvar[:, i], out.mod_logits[:, i],
                y, y_cls, w, weight=avail[:, i], task=task,
                class_weight=class_weight,
            )
        acc = acc / n_mod
        total = total + w.modality * acc
        logs["loss_modality"] = float(acc.detach())

    if use_corruption_loss and "corruption_logit" in out.aux:
        lc = corruption_loss(out.aux["corruption_logit"], batch["severity"], avail)
        total = total + w.corruption * lc
        logs["loss_corruption"] = float(lc.detach())

    if use_reliability_loss and out.weights is not None and out.mod_logits is not None:
        comp = modality_competence(out, y, y_cls, task)
        lr = reliability_alignment_loss(out.weights, comp, avail, w.rel_tau)
        total = total + w.reliability * lr
        logs["loss_reliability"] = float(lr.detach())

    logs["loss_total"] = float(total.detach())
    return total, logs
