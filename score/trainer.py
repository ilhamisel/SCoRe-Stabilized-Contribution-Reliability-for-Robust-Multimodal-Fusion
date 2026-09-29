"""The training loop.

Model selection uses the validation split only, on a fixed set of conditions --
clean plus each single missing modality -- chosen before any result was seen.
The test split is never touched during training or selection.  The selected
epoch's weights are restored before evaluation.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .benchmark.conditions import EvalCondition, build_conditions
from .benchmark.corruption import MODALITIES
from .benchmark.data import (AffectDataset, AugmentConfig, eval_loader,
                             make_loader)
from .benchmark.metrics import affect_metrics, classification_metrics
from .contribution import CoalitionEvaluator
from .ema import EMATeacher
from .losses import LossWeights, base_loss
from .model import SCoReModel, count_parameters
from .objective import ScoreObjective, contribution_terms

log = logging.getLogger("score")


def selection_conditions(modalities: Sequence[str] = MODALITIES) -> tuple:
    """Clean plus each single missing modality; fixed before any result."""
    return ("clean",) + tuple(f"missing::{m}" for m in modalities)


@dataclass
class TrainState:
    best_score: float = float("inf")
    best_epoch: int = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = field(default_factory=list)


def build_model(cfg: Mapping[str, Any], dims: Mapping[str, int]) -> SCoReModel:
    m = dict(cfg["model"])
    return SCoReModel(
        dims=dims,
        mode=m.get("mode", "multimodal"),
        modality=m.get("modality", "text"),
        d_model=m.get("d_model", 128),
        n_layers=m.get("n_layers", 2),
        n_heads=m.get("n_heads", 4),
        dropout=m.get("dropout", 0.1),
        n_classes=m.get("n_classes", 7),
        encoder_kind=m.get("encoder", "transformer"),
        max_len=m.get("max_len", 128),
        gate_kwargs=m.get("gate_kwargs", {}),
        modalities=cfg.get("modalities", MODALITIES),
        task=cfg.get("task", "regression"),
    )


def build_optimizer(model: torch.nn.Module, cfg: Mapping[str, Any]):
    """AdamW with weight decay applied only to the multi-dimensional weights."""
    t = cfg["train"]
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": t.get("weight_decay", 1e-2)},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=t.get("lr", 1e-3), betas=(0.9, 0.98), eps=1e-8,
    )


def lr_lambda_factory(total_steps: int, warmup: int, min_ratio: float = 0.05):
    """Linear warmup then cosine decay to ``min_ratio`` of the peak rate."""
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        p = (step - warmup) / max(total_steps - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return fn


@torch.no_grad()
def _selection_score(model, npz, device, batch_size, conditions, names,
                     modalities, task) -> Dict[str, float]:
    """Lower is better in both tasks: MAE for regression, ``1 - weighted F1``
    for classification.  Computed on validation data only."""
    model.eval()
    scores: Dict[str, float] = {}
    for name in names:
        loader = eval_loader(npz, "valid", conditions[name], batch_size, modalities)
        mu, probs, y, y_cls = [], [], [], []
        for b in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            out = model(b)
            mu.append(out.mu.float().cpu().numpy())
            probs.append(torch.softmax(out.logits, -1).float().cpu().numpy())
            y.append(b["label"].float().cpu().numpy())
            y_cls.append(b["label_cls"].cpu().numpy())
        mu, probs = np.concatenate(mu), np.concatenate(probs)
        y, y_cls = np.concatenate(y), np.concatenate(y_cls)
        if task == "classification":
            scores[name] = 1.0 - classification_metrics(probs, y_cls)["ClsWeightedF1"]
        else:
            scores[name] = affect_metrics(mu, y)["MAE"]
    scores["mean"] = float(np.mean([scores[n] for n in names]))
    return scores


def train_model(
    cfg: Mapping[str, Any],
    npz: Mapping[str, np.ndarray],
    device: torch.device,
    seed: int,
    conditions: Optional[Mapping[str, EvalCondition]] = None,
):
    """Train one model and return it together with a training record."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    t = cfg["train"]
    mods = tuple(cfg.get("modalities", MODALITIES))
    task = cfg.get("task", "regression")
    conditions = conditions or build_conditions(modalities=mods)

    aug_cfg = cfg.get("augment", {})
    augment = (AugmentConfig(
        p_missing=aug_cfg.get("p_missing", 0.5),
        p_double=aug_cfg.get("p_double", 0.35),
        p_corrupt_any=aug_cfg.get("p_corrupt_any", 0.5),
        p_corrupt_modality=aug_cfg.get("p_corrupt_modality", 0.35),
        sev_range=tuple(aug_cfg.get("sev_range", (0.1, 0.6))),
        family=aug_cfg.get("family"),
    ) if aug_cfg.get("enabled", True) else None)

    train_ds = AffectDataset(npz, "train", augment=augment, seed=seed,
                             modalities=mods)
    train_loader = make_loader(train_ds, t.get("batch_size", 128), shuffle=True)

    class_weight = None
    if task == "classification" and cfg.get("class_balanced", True):
        counts = np.bincount(train_ds.base.y_cls,
                             minlength=cfg["model"].get("n_classes", 7))
        inv = counts.sum() / np.maximum(counts, 1)
        class_weight = torch.tensor(inv / inv.mean(), dtype=torch.float32,
                                    device=device)

    model = build_model(cfg, train_ds.dims).to(device)
    opt = build_optimizer(model, cfg)
    epochs = t.get("epochs", 40)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(total_steps,
                               int(t.get("warmup_frac", 0.06) * total_steps)))

    weights = LossWeights(**cfg.get("loss", {}))
    flags = cfg.get("objective", {})
    obj = ScoreObjective(**cfg.get("score", {}))
    # The no-information reference for v(empty): a constant predictor at the
    # training-target mean, computed from the training split only.
    obj.empty_value = float(np.asarray(npz["train_label"]).reshape(-1).mean())

    evaluator = (CoalitionEvaluator(model, empty_value=obj.empty_value)
                 if obj.needs_coalitions else None)
    teacher = teacher_eval = None
    if obj.needs_coalitions and obj.ema_teacher:
        teacher = EMATeacher(model, beta=obj.ema_beta).to(device)
        teacher_eval = CoalitionEvaluator(teacher.model,
                                          empty_value=obj.empty_value)

    patience = t.get("patience", 10)
    clip = t.get("grad_clip", 1.0)
    names = selection_conditions(mods)
    state = TrainState()
    n_params = count_parameters(model)
    log.info("params=%d  steps/epoch=%d", n_params, len(train_loader))

    for epoch in range(epochs):
        train_ds.set_epoch(epoch)
        if (teacher is not None and obj.teacher_from_warmup
                and epoch == obj.warmup_epochs):
            teacher.reset_to(model)
        model.train()
        t0 = time.time()
        agg: Dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(b)
            loss, logs = base_loss(
                out, b, weights,
                use_modality_supervision=flags.get("modality_supervision", True),
                use_reliability_loss=flags.get("reliability_loss", True),
                use_corruption_loss=flags.get("corruption_loss", True),
                task=task, class_weight=class_weight,
            )
            extra, logs = contribution_terms(out, b, obj, evaluator, teacher_eval,
                                             epoch=epoch, logs=logs)
            if extra is not None:
                loss = loss + extra

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            if teacher is not None and (not obj.teacher_from_warmup
                                        or epoch >= obj.warmup_epochs):
                teacher.update(model)
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            n_batches += 1

        agg = {k: v / max(n_batches, 1) for k, v in agg.items()}
        sel = _selection_score(model, npz, device,
                               t.get("eval_batch_size", 256), conditions,
                               names, mods, task)
        state.history.append({"epoch": epoch, **agg,
                              **{f"val_{k}": v for k, v in sel.items()}})
        improved = sel["mean"] < state.best_score - 1e-5
        if improved:
            state.best_score = sel["mean"]
            state.best_epoch = epoch
            state.best_state = {k: v.detach().cpu().clone()
                                for k, v in model.state_dict().items()}
        log.info("  ep %02d  loss=%.4f  val=%.4f (clean=%.4f)  %.1fs%s",
                 epoch, agg.get("loss_total", float("nan")), sel["mean"],
                 sel["clean"], time.time() - t0, "  *" if improved else "")
        if epoch - state.best_epoch >= patience:
            log.info("  early stop at epoch %d (best %d)", epoch, state.best_epoch)
            break

    if state.best_state is not None:
        model.load_state_dict(state.best_state)
    info = {
        "n_params": n_params,
        "best_epoch": state.best_epoch,
        "best_val_score": state.best_score,
        "epochs_run": len(state.history),
        "history": state.history,
    }
    return model, info
