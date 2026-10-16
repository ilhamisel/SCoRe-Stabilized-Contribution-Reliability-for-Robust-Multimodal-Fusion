"""SCoRe: stabilized contribution reliability for robust multimodal fusion."""
from __future__ import annotations

__version__ = "1.0.1"

from .contribution import (CoalitionEvaluator, contribution_targets,
                           normalised_targets)
from .ema import EMATeacher
from .gate import ContributionGate, FusionContext, FusionOutput
from .losses import (LossWeights, kl_matching_loss, mse_matching_loss,
                     pairwise_ranking_loss)
from .model import MODALITIES, SCoReModel, count_parameters
from .objective import ScoreObjective, contribution_terms

__all__ = [
    "__version__",
    "SCoReModel",
    "MODALITIES",
    "count_parameters",
    "ContributionGate",
    "FusionContext",
    "FusionOutput",
    "CoalitionEvaluator",
    "contribution_targets",
    "normalised_targets",
    "EMATeacher",
    "LossWeights",
    "kl_matching_loss",
    "mse_matching_loss",
    "pairwise_ranking_loss",
    "ScoreObjective",
    "contribution_terms",
]
