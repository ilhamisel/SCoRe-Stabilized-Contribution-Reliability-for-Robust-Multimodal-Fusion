"""The frozen UMCB condition grid.

UMCB fixes the perturbation so that a robustness difference between two methods
cannot be attributed to preprocessing.  Every condition carries a name, and the
random state used to realise it is derived deterministically from that name, so
two methods evaluated under UMCB see byte-identical corrupted inputs.

At three modalities and four severities the grid has 59 conditions:

===========================  =====  ===================================
Family                       Count  Definition
===========================  =====  ===================================
Clean                            1  No perturbation
Missing                          6  Every non-empty proper subset removed
Single-modality corruption      36  3 modalities x 3 operators x 4 severities
Mixed                           16  One stream absent while another is degraded
===========================  =====  ===================================

The mixed family is 4 all-corrupt conditions (one per severity) plus 12
absent-and-degraded conditions (3 choices of the absent stream x 4 severities).

The grid is frozen.  Adding a condition changes what the aggregate means, so a
number computed under a different grid is not comparable to a published one.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

from .corruption import (CORRUPTIONS, MODALITIES, CorruptionSpec,
                         missing_patterns)

#: The four severity levels of the frozen protocol.
SEVERITIES: Tuple[float, ...] = (0.1, 0.2, 0.4, 0.6)


@dataclass(frozen=True)
class EvalCondition:
    """One evaluation condition: which streams are gone, which are degraded."""

    name: str
    missing: Tuple[str, ...] = ()
    corruptions: Tuple[CorruptionSpec, ...] = field(default_factory=tuple)

    @property
    def family(self) -> str:
        if self.name == "clean":
            return "clean"
        return self.name.split("::", 1)[0]

    def seed(self) -> int:
        """Deterministic 32-bit seed derived from the condition name.

        Derived from the name rather than drawn from a counter, so inserting a
        condition does not silently change the realisation of the others.
        """
        digest = hashlib.sha256(self.name.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big")


def build_conditions(
    severities: Sequence[float] = SEVERITIES,
    include_mixed: bool = True,
    modalities: Sequence[str] = MODALITIES,
) -> Dict[str, EvalCondition]:
    """Every test-time condition of the robustness protocol."""
    mods = tuple(modalities)
    conds: Dict[str, EvalCondition] = {}

    for name, miss in missing_patterns(mods).items():
        key = "clean" if name == "none" else f"missing::{name}"
        conds[key] = EvalCondition(name=key, missing=tuple(miss))

    for m in mods:
        for kind in CORRUPTIONS[m]:
            for s in severities:
                key = f"corrupt::{m}::{kind}::{s:g}"
                conds[key] = EvalCondition(
                    name=key,
                    corruptions=(CorruptionSpec(m, kind, float(s)),),
                )

    if not include_mixed:
        return conds

    for s in severities:
        sv = float(s)
        key = f"mixed::all_corrupt::{s:g}"
        conds[key] = EvalCondition(
            name=key,
            corruptions=tuple(CorruptionSpec(m, CORRUPTIONS[m][0], sv)
                              for m in mods),
        )
        if len(mods) < 2:
            continue
        for gone in mods:
            rest = [m for m in mods if m != gone]
            if not rest:
                continue
            degraded = rest[0]
            key = f"mixed::miss_{gone}+corrupt_{degraded}::{s:g}"
            conds[key] = EvalCondition(
                name=key,
                missing=(gone,),
                corruptions=(CorruptionSpec(degraded,
                                            CORRUPTIONS[degraded][0], sv),),
            )
    return conds


def condition_families(conditions: Dict[str, EvalCondition]) -> Dict[str, list]:
    """Group condition names by family, for the per-family aggregates."""
    out: Dict[str, list] = {}
    for name, c in conditions.items():
        out.setdefault(c.family, []).append(name)
    return out


def aggregate(scores: Dict[str, float]) -> Dict[str, float]:
    """Per-family and overall aggregates over a condition-to-score mapping.

    ``avg_all`` is the mean over the **perturbed** conditions only.  The clean
    condition is reported separately rather than averaged in: it is one
    condition against 58, and averaging it in dilutes the quantity the benchmark
    exists to measure.
    """
    def mean(names) -> float:
        vals = [scores[n] for n in names if n in scores]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    fams = condition_families(build_conditions())
    out = {
        "clean": scores.get("clean", float("nan")),
        "avg_missing": mean(fams.get("missing", [])),
        "avg_corrupt": mean(fams.get("corrupt", [])),
        "avg_mixed": mean(fams.get("mixed", [])),
    }
    perturbed = [n for n in scores if n != "clean"]
    out["avg_all"] = mean(perturbed)
    out["n_conditions"] = float(len(scores))
    return out
