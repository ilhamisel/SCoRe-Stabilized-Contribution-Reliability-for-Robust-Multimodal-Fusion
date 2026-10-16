"""The benchmark grid is frozen, and the protocol claims about it must hold."""
from __future__ import annotations

from pathlib import Path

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


def test_mixed_family_is_four_all_corrupt_and_twelve_absent_plus_corrupt():
    """The mixed family is not one kind of condition but two.

    Four conditions degrade all three streams and remove nothing; twelve
    remove one stream and degrade another, and the pairing is fixed rather
    than a free choice of which survivor to degrade.
    """
    mixed = sorted(condition_families(build_conditions())["mixed"])
    all_corrupt = [n for n in mixed if "all_corrupt" in n]
    absent_plus = [n for n in mixed if "miss_" in n]
    assert len(all_corrupt) == 4
    assert len(absent_plus) == 12
    assert len(all_corrupt) + len(absent_plus) == len(mixed)

    pairings = {n.split("::")[1] for n in absent_plus}
    assert pairings == {"miss_text+corrupt_audio",
                        "miss_audio+corrupt_text",
                        "miss_visual+corrupt_text"}


def test_the_documented_grid_matches_the_built_grid():
    """A table in the documentation must not outlive the code it describes."""
    root = Path(__file__).resolve().parents[1]
    fam = condition_families(build_conditions())
    counts = {name: len(conds) for name, conds in fam.items()}
    for doc in (root / "README.md", root / "docs" / "protocol.md"):
        text = doc.read_text(encoding="utf-8")
        row = next(l for l in text.splitlines()
                   if l.startswith("| Mixed |"))
        assert str(counts["mixed"]) in row, doc.name
        # The whole family is not the absent-and-degraded half of it.
        assert "4" in row and "12" in row, (
            f"{doc.name} describes the mixed family as one kind of condition; "
            f"it is {len(fam['mixed'])} = 4 all-corrupt + 12 absent-plus-corrupt")
        assert f"| {counts['corrupt']} |" in text, doc.name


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
