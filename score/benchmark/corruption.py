"""Missing-modality and corruption operators.

Every operator acts on a float32 array of shape ``(T, D)`` -- one modality of
one sample -- and returns a corrupted copy.  Severity is expressed on a common
[0, 1] scale so that severities are comparable across corruption families:

* masking operators destroy a ``severity`` fraction of the frames;
* additive-noise operators inject noise whose per-dimension standard deviation
  is ``severity * NOISE_GAIN`` times the *training* standard deviation of that
  dimension.  Features are z-scored first, so this is scale-free and comparable
  across modalities;
* amplitude degradation scales the signal by ``1 - severity``.

The operators never look at labels, and the severity actually applied is
returned so the training loop can supervise the corruption detector.

The modality list is a parameter rather than a constant, so a bimodal corpus
can use the same protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Default tri-modal stream set.
MODALITIES: Tuple[str, ...] = ("text", "audio", "visual")

#: Additive-noise strength at severity 1.0, in units of the per-dimension
#: training standard deviation.
NOISE_GAIN: float = 2.0

#: The three benchmark operators per modality.  Ordering is load-bearing: the
#: mixed conditions degrade a stream with its *first* operator, so this tuple
#: order is part of the frozen protocol.
CORRUPTIONS: Dict[str, List[str]] = {
    "text": ["token_mask", "embedding_noise", "partial_removal"],
    "audio": ["gaussian_noise", "temporal_mask", "amplitude_degradation"],
    "visual": ["feature_noise", "temporal_mask", "frame_dropout"],
}

#: The nine training operators grouped by what they do to the signal.  Training
#: with one family enabled and testing across all of them separates "learned to
#: recognise these operators" from "learned reliability".
CORRUPTION_FAMILIES: Dict[str, Dict[str, List[str]]] = {
    # Perturb the values, leave the support intact.
    "noise": {"text": ["embedding_noise"], "audio": ["gaussian_noise"],
              "visual": ["feature_noise"]},
    # Zero out whole positions, leave the surviving values intact.
    "mask": {"text": ["token_mask"], "audio": ["temporal_mask"],
             "visual": ["temporal_mask"]},
    # Attenuate or remove structure rather than positions.
    "attenuate": {"text": ["partial_removal"], "audio": ["amplitude_degradation"],
                  "visual": ["frame_dropout"]},
}

#: Operators held out of training entirely, used only at evaluation to ask
#: whether the model learned reliability or merely learned to recognise the nine
#: operators it was trained against.  Each is structurally different from every
#: training operator: they act on the feature axis, on the value resolution and
#: on the temporal order respectively, where the training operators act on whole
#: frames or add Gaussian noise.
UNSEEN_CORRUPTIONS: Dict[str, List[str]] = {
    "text": ["dim_dropout", "quantise", "temporal_shuffle"],
    "audio": ["dim_dropout", "quantise", "temporal_shuffle"],
    "visual": ["dim_dropout", "quantise", "temporal_shuffle"],
}


@dataclass(frozen=True)
class CorruptionSpec:
    """A single corruption to apply to one modality."""

    modality: str
    kind: str
    severity: float


def missing_patterns(
    modalities: Sequence[str] = MODALITIES,
) -> Dict[str, Tuple[str, ...]]:
    """Every proper subset of the modalities, i.e. never drop them all."""
    out: Dict[str, Tuple[str, ...]] = {"none": ()}
    for r in range(1, len(modalities)):
        for combo in combinations(modalities, r):
            out["+".join(combo)] = tuple(combo)
    return out


def _contiguous_mask(rng: np.random.Generator, length: int,
                     frac: float) -> np.ndarray:
    """Boolean mask selecting one contiguous block covering ``frac`` of frames."""
    keep = np.zeros(length, dtype=bool)
    n = int(round(frac * length))
    if n <= 0:
        return keep
    n = min(n, length)
    start = int(rng.integers(0, length - n + 1))
    keep[start : start + n] = True
    return keep


def apply_corruption(
    x: np.ndarray,
    kind: str,
    severity: float,
    feat_std: np.ndarray,
    rng: np.random.Generator,
    valid_len: Optional[int] = None,
) -> np.ndarray:
    """Apply one corruption operator to a ``(T, D)`` sequence.

    ``feat_std`` is the per-dimension training standard deviation that makes
    additive noise scale-free.  ``valid_len`` restricts frame-level operators to
    the non-padded suffix of the sequence when it is known; features are
    left-padded.
    """
    x = np.array(x, dtype=np.float32, copy=True)
    T, D = x.shape
    if severity <= 0.0:
        return x
    if valid_len is None or valid_len <= 0:
        lo, hi = 0, T
    else:
        lo, hi = T - int(valid_len), T
    lo = max(0, min(lo, T - 1))
    span = hi - lo
    std = np.asarray(feat_std, dtype=np.float32).reshape(1, D)

    if kind in ("gaussian_noise", "feature_noise", "embedding_noise"):
        noise = rng.standard_normal(size=(T, D)).astype(np.float32)
        x = x + severity * NOISE_GAIN * std * noise
    elif kind == "temporal_mask":
        x[lo:hi][_contiguous_mask(rng, span, severity)] = 0.0
    elif kind in ("frame_dropout", "token_mask"):
        n = int(round(severity * span))
        if n > 0:
            idx = rng.choice(span, size=min(n, span), replace=False)
            x[lo:hi][idx] = 0.0
    elif kind == "partial_removal":
        n = int(round(severity * span))
        if n > 0:
            x[hi - n : hi] = 0.0
    elif kind == "amplitude_degradation":
        x = x * (1.0 - severity)

    # ---- operators held out of training (see UNSEEN_CORRUPTIONS) ----------
    elif kind == "dim_dropout":
        n = int(round(severity * D))
        if n > 0:
            idx = rng.choice(D, size=min(n, D), replace=False)
            x[:, idx] = 0.0
    elif kind == "quantise":
        # Coarsen the value resolution, as a low-bit-depth codec would.  At
        # severity 1 the step is two training standard deviations.
        step = np.maximum(severity * 2.0 * std, 1e-6)
        x = np.round(x / step) * step
    elif kind == "temporal_shuffle":
        n = int(round(severity * span))
        if n > 1:
            idx = rng.choice(span, size=min(n, span), replace=False)
            x[lo:hi][idx] = x[lo:hi][rng.permutation(idx)]
    else:
        raise ValueError(f"unknown corruption kind: {kind}")
    return x


def sample_missing_pattern(
    rng: np.random.Generator,
    p_missing: float,
    p_double: float,
    modalities: Sequence[str] = MODALITIES,
) -> Tuple[str, ...]:
    """Sample a training-time missing pattern; never drops every modality."""
    if rng.random() >= p_missing:
        return ()
    m = len(modalities)
    if m >= 3 and rng.random() < p_double:
        pairs = list(combinations(modalities, 2))
        return pairs[int(rng.integers(0, len(pairs)))]
    return (modalities[int(rng.integers(0, m))],)


def sample_corruptions(
    rng: np.random.Generator,
    available: Sequence[str],
    p_any: float,
    p_per_modality: float,
    sev_range: Sequence[float] = (0.1, 0.6),
    kinds_by_modality: Optional[Mapping[str, Sequence[str]]] = None,
) -> List[CorruptionSpec]:
    """Sample training-time corruptions for the modalities that are present.

    ``kinds_by_modality`` restricts the operator pool, which is how the
    single-family training study is run.  ``None`` keeps all nine, which is what
    every published result used.
    """
    if rng.random() >= p_any:
        return []
    specs: List[CorruptionSpec] = []
    for m in available:
        if rng.random() < p_per_modality:
            kinds = (CORRUPTIONS[m] if kinds_by_modality is None
                     else list(kinds_by_modality.get(m, ())))
            if not kinds:
                continue
            kind = kinds[int(rng.integers(0, len(kinds)))]
            sev = float(rng.uniform(sev_range[0], sev_range[1]))
            specs.append(CorruptionSpec(modality=m, kind=kind, severity=sev))
    return specs
