"""UMCB: the unified multimodal corruption benchmark.

The protocol is frozen.  ``build_conditions()`` returns the 59 conditions the
published numbers were measured under, and every condition realises its
perturbation from a seed derived from its own name, so two methods evaluated
here see byte-identical corrupted inputs.
"""
from __future__ import annotations

from .conditions import (SEVERITIES, EvalCondition, aggregate,
                         build_conditions, condition_families)
from .corruption import (CORRUPTIONS, CORRUPTION_FAMILIES, MODALITIES,
                         NOISE_GAIN, UNSEEN_CORRUPTIONS, CorruptionSpec,
                         apply_corruption, missing_patterns)
from .data import (AffectDataset, AugmentConfig, NormalizedSplit,
                   PerturbedSplit, eval_loader, load_npz, make_loader)
from .metrics import affect_metrics, classification_metrics, to_error
from .runner import evaluate_condition, run_umcb, summarise

__all__ = [
    "build_conditions",
    "condition_families",
    "aggregate",
    "EvalCondition",
    "SEVERITIES",
    "MODALITIES",
    "CORRUPTIONS",
    "CORRUPTION_FAMILIES",
    "UNSEEN_CORRUPTIONS",
    "NOISE_GAIN",
    "CorruptionSpec",
    "apply_corruption",
    "missing_patterns",
    "NormalizedSplit",
    "PerturbedSplit",
    "AffectDataset",
    "AugmentConfig",
    "eval_loader",
    "make_loader",
    "load_npz",
    "affect_metrics",
    "classification_metrics",
    "to_error",
    "run_umcb",
    "evaluate_condition",
    "summarise",
]
