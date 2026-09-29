"""The benchmark grid is frozen, and the protocol claims about it must hold."""
from __future__ import annotations

import numpy as np

from score.benchmark import (CORRUPTIONS, EvalCondition, apply_corruption,
                             build_conditions, condition_families)


def test_grid_has_fifty_nine_conditions():
    conds = build_conditions()
    assert len(conds) == 59
    fam = condition_families(conds)
    assert len(fam["clean"]) == 1
    assert len(fam["missing"]) == 6
    assert len(fam["corrupt"]) == 36
    assert len(fam["mixed"]) == 16


def test_condition_seed_is_derived_from_the_name():
    a = EvalCondition(name="corrupt::audio::gaussian_noise::0.4")
    b = EvalCondition(name="corrupt::audio::gaussian_noise::0.4")
    c = EvalCondition(name="corrupt::audio::gaussian_noise::0.6")
    assert a.seed() == b.seed()
    assert a.seed() != c.seed()


def test_no_condition_removes_every_modality():
    for cond in build_conditions().values():
        assert len(cond.missing) < 3


def test_operators_are_reproducible_and_scale_with_severity():
    x = np.random.default_rng(0).standard_normal((20, 16)).astype(np.float32)
    std = np.ones(16, dtype=np.float32)
    for mod, kinds in CORRUPTIONS.items():
        for kind in kinds:
            a = apply_corruption(x, kind, 0.4, std,
                                 np.random.default_rng(1), valid_len=20)
            b = apply_corruption(x, kind, 0.4, std,
                                 np.random.default_rng(1), valid_len=20)
            assert np.array_equal(a, b), (mod, kind)
            zero = apply_corruption(x, kind, 0.0, std,
                                    np.random.default_rng(1), valid_len=20)
            assert np.array_equal(zero, x), (mod, kind)


def test_severity_zero_is_the_identity_for_unseen_operators():
    x = np.random.default_rng(2).standard_normal((12, 8)).astype(np.float32)
    std = np.ones(8, dtype=np.float32)
    for kind in ("dim_dropout", "quantise", "temporal_shuffle"):
        out = apply_corruption(x, kind, 0.0, std, np.random.default_rng(3),
                               valid_len=12)
        assert np.array_equal(out, x), kind
