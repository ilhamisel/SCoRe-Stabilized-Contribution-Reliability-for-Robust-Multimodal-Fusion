"""The second-backbone configuration changes the encoder and nothing else."""
from pathlib import Path

import torch.nn as nn

from score.config import load
from score.trainer import build_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DIMS = {"text": 300, "audio": 74, "visual": 35}


def test_gru_configuration_builds_gru_encoders():
    model = build_model(load(CONFIGS / "score_gru_encoder.yaml"), DIMS)
    kinds = {type(m) for m in model.modules()}
    assert nn.GRU in kinds
    assert nn.TransformerEncoder not in kinds


def test_gru_configuration_differs_from_the_frozen_one_only_in_the_encoder():
    frozen = load(CONFIGS / "score_frozen.yaml")
    gru = load(CONFIGS / "score_gru_encoder.yaml")
    assert gru["model"]["encoder"] == "gru"
    gru["model"]["encoder"] = frozen["model"]["encoder"]
    gru["name"] = frozen["name"]
    assert gru == frozen
