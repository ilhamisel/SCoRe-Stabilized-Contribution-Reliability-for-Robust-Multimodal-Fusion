"""Standard CMU-MOSEI / CMU-MOSI evaluation metrics.

Reported with the conventions established in the MulT / MISA / Self-MM line of
work, so numbers are comparable to the published tables:

``MAE``          mean absolute error on the continuous sentiment intensity
``Corr``         Pearson correlation between prediction and target
``Acc7``         7-way accuracy after rounding to integers in [-3, 3]
``Acc5``         5-way accuracy after rounding to integers in [-2, 2]
``Acc2_has0``    binary accuracy, non-negative vs negative, all samples
``Acc2_non0``    binary accuracy, positive vs negative, neutral samples removed
``F1_has0`` / ``F1_non0``   weighted F1 matching each binary convention
``MacroF1_7``    macro F1 over the 7 discretised classes

Both binary conventions are reported because the literature uses both and they
differ by one to two points on the same predictions.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import f1_score

#: Metrics for which a higher value is better.  The benchmark aggregates error,
#: so these are converted by ``1 - value`` before averaging.
SCORE_METRICS = ("Corr", "Acc7", "Acc5", "Acc2_has0", "Acc2_non0", "F1_has0",
                 "F1_non0", "MacroF1_7", "ClsAcc", "ClsMacroF1", "ClsWeightedF1")


def _round_clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.round(np.clip(x, lo, hi)).astype(int)


def affect_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    out: Dict[str, float] = {}
    out["MAE"] = float(np.mean(np.abs(pred - true)))
    if np.std(pred) < 1e-9 or np.std(true) < 1e-9:
        out["Corr"] = 0.0
    else:
        out["Corr"] = float(pearsonr(pred, true)[0])

    p7, t7 = _round_clip(pred, -3, 3), _round_clip(true, -3, 3)
    out["Acc7"] = float(np.mean(p7 == t7))
    out["MacroF1_7"] = float(f1_score(t7, p7, average="macro", zero_division=0))
    p5, t5 = _round_clip(pred, -2, 2), _round_clip(true, -2, 2)
    out["Acc5"] = float(np.mean(p5 == t5))

    # Convention A: non-negative vs negative, all samples.
    pb, tb = (pred >= 0).astype(int), (true >= 0).astype(int)
    out["Acc2_has0"] = float(np.mean(pb == tb))
    out["F1_has0"] = float(f1_score(tb, pb, average="weighted", zero_division=0))

    # Convention B: positive vs negative, neutral samples excluded.
    nz = true != 0
    if nz.sum() > 0:
        pb2, tb2 = (pred[nz] > 0).astype(int), (true[nz] > 0).astype(int)
        out["Acc2_non0"] = float(np.mean(pb2 == tb2))
        out["F1_non0"] = float(f1_score(tb2, pb2, average="weighted",
                                        zero_division=0))
    else:
        out["Acc2_non0"] = float("nan")
        out["F1_non0"] = float("nan")
    return out


def classification_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Accuracy and F1 for a categorical head."""
    pred = np.asarray(probs).argmax(axis=-1)
    labels = np.asarray(labels).reshape(-1)
    return {
        "ClsAcc": float(np.mean(pred == labels)),
        "ClsMacroF1": float(f1_score(labels, pred, average="macro",
                                     zero_division=0)),
        "ClsWeightedF1": float(f1_score(labels, pred, average="weighted",
                                        zero_division=0)),
    }


def to_error(metric: str, value: float) -> float:
    """Express a metric so that lower is better.

    Aggregating a mixture of error and score metrics without this is the single
    easiest way to produce a leaderboard that means nothing.
    """
    return 1.0 - float(value) if metric in SCORE_METRICS else float(value)
