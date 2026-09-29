"""The coalition evaluator must agree with the ordinary forward pass.

The whole cost argument rests on re-using one encoder pass across coalitions.
That is only legitimate because an unavailable modality's encoder output is
masked to exactly zero, so this is checked rather than assumed.
"""
from __future__ import annotations

import torch

from score import CoalitionEvaluator, SCoReModel

DIMS = {"text": 12, "audio": 8, "visual": 10}


def make_batch(B: int = 6, T: int = 9, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    batch = {m: torch.randn(B, T, d, generator=g) for m, d in DIMS.items()}
    batch["frame_mask"] = torch.ones(B, T)
    batch["avail"] = torch.ones(B, 3)
    batch["severity"] = torch.zeros(B, 3)
    batch["label"] = torch.randn(B, generator=g)
    batch["label_cls"] = torch.randint(0, 7, (B,), generator=g)
    batch["index"] = torch.arange(B)
    return batch


def build(seed: int = 0) -> SCoReModel:
    torch.manual_seed(seed)
    return SCoReModel(DIMS, d_model=16, n_layers=1, n_heads=2, dropout=0.0,
                      max_len=16, gate_kwargs={"hidden": 8}).eval()


def test_coalition_matches_forward_pass():
    model = build()
    batch = make_batch()
    ev = CoalitionEvaluator(model, empty_value=0.0)
    preds = ev.coalition_predictions(batch)

    for sub, mu in preds.items():
        if not sub:
            continue
        avail = torch.zeros(batch["avail"].shape)
        for i in sub:
            avail[:, i] = 1.0
        with torch.no_grad():
            direct = model(batch, avail_override=avail).mu
        assert torch.allclose(mu, direct, atol=1e-5), sub


def test_leave_one_out_costs_four_passes():
    model = build()
    batch = make_batch()
    ev = CoalitionEvaluator(model)
    seen = {}
    original = ev.coalition_predictions

    def counting(*a, **kw):
        out = original(*a, **kw)
        seen["n"] = len(out)
        return out

    ev.coalition_predictions = counting
    ev.leave_one_out(batch, batch["label"])
    assert seen["n"] == 4          # grand coalition plus one per modality
    ev.coalition_predictions = original
    ev.shapley(batch, batch["label"])


def test_clamped_contribution_is_non_negative():
    model = build()
    batch = make_batch()
    ev = CoalitionEvaluator(model)
    c = ev.leave_one_out(batch, batch["label"], clamp=True)
    assert c.shape == (batch["avail"].shape[0], 3)
    assert bool((c >= 0).all())
    signed = ev.leave_one_out(batch, batch["label"], clamp=False)
    assert bool((signed <= c + 1e-6).all())
