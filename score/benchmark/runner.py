"""Run a trained model over the full UMCB grid.

The output is one row per condition with every metric, plus the aggregates.
Nothing here is specific to SCoRe: any model exposing ``forward(batch)`` with a
``mu`` field and ``logits`` can be evaluated, which is what makes the protocol a
benchmark rather than a report on one method.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .conditions import EvalCondition, aggregate, build_conditions
from .corruption import MODALITIES
from .data import eval_loader
from .metrics import affect_metrics, classification_metrics, to_error


@torch.no_grad()
def predict(model, loader, device: torch.device, task: str = "regression"):
    """Predictions and targets for one condition."""
    model.eval()
    mu, probs, y, y_cls = [], [], [], []
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        out = model(b)
        mu.append(out.mu.float().cpu().numpy())
        probs.append(torch.softmax(out.logits, dim=-1).float().cpu().numpy())
        y.append(b["label"].float().cpu().numpy())
        y_cls.append(b["label_cls"].cpu().numpy())
    return (np.concatenate(mu), np.concatenate(probs),
            np.concatenate(y), np.concatenate(y_cls))


def evaluate_condition(model, npz, condition: EvalCondition, device,
                       batch_size: int = 256, split: str = "test",
                       modalities: Sequence[str] = MODALITIES,
                       task: str = "regression") -> Dict[str, float]:
    loader = eval_loader(npz, split, condition, batch_size, modalities)
    mu, probs, y, y_cls = predict(model, loader, device, task)
    if task == "classification":
        return classification_metrics(probs, y_cls)
    row = affect_metrics(mu, y)
    row.update(classification_metrics(probs, y_cls))
    return row


def run_umcb(
    model,
    npz: Mapping[str, np.ndarray],
    device: torch.device,
    batch_size: int = 256,
    split: str = "test",
    modalities: Sequence[str] = MODALITIES,
    task: str = "regression",
    conditions: Optional[Dict[str, EvalCondition]] = None,
    out_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Evaluate every condition and return one row per condition."""
    conditions = conditions or build_conditions(modalities=modalities)
    rows = []
    for name in sorted(conditions):
        row = evaluate_condition(model, npz, conditions[name], device,
                                 batch_size, split, modalities, task)
        row["condition"] = name
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df[["condition"] + [c for c in df.columns if c != "condition"]]
    if out_csv is not None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def summarise(df: pd.DataFrame, metric: str = "MAE") -> Dict[str, float]:
    """Aggregate one metric over the condition grid.

    ``avg_all`` averages the 58 perturbed conditions; the clean condition is
    reported separately.  Score metrics are converted to error first, so a
    higher aggregate always means a worse model.
    """
    scores = {r["condition"]: to_error(metric, r[metric])
              for _, r in df.iterrows() if metric in r}
    out = aggregate(scores)
    out["metric"] = metric
    return out
