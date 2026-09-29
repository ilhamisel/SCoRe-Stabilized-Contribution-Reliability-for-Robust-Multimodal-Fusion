"""Datasets and evaluation batching.

Design notes
------------
*Normalisation happens once per split* (:class:`NormalizedSplit`), in place, so
the resident set is not doubled.  Every evaluation condition then reuses those
arrays instead of re-standardising tens of millions of floats per condition.

*Missing modalities cost nothing.*  The model multiplies each stream by its
availability flag, so an absent modality is expressed purely through ``avail``
and no array is copied or zeroed.

*Corruptions are vectorised over the whole split* and driven by a single RNG
seeded from the condition name.  The realised perturbation is therefore
byte-identical for every model and every seed, which is what makes the paired
significance tests legitimate.

*Training augmentation stays per sample* -- it must change every epoch -- but a
stream is copied only when it is actually corrupted.

Expected input
--------------
A ``.npz`` archive with, for each split in ``{train, valid, test}`` and each
modality ``m``:

``{split}_{m}``      float32 ``(N, T, D)``, left-padded
``{split}_len``      int64 ``(N,)``, number of valid frames
``{split}_label``    float32 ``(N,)``, the regression target
``{split}_label_cls``  int64 ``(N,)``, the discretised target (optional for
                     sentiment regression, required for classification)
``stat_{m}_mean``    float32 ``(D,)`` training mean
``stat_{m}_std``     float32 ``(D,)`` training standard deviation

``docs/data.md`` describes how to build one from the public feature releases.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .conditions import EvalCondition
from .corruption import (CORRUPTION_FAMILIES, MODALITIES, NOISE_GAIN,
                         apply_corruption, sample_corruptions,
                         sample_missing_pattern)

CLIP = 5.0  # clamp on z-scored features


@dataclass
class AugmentConfig:
    """Training-time missing / corruption sampling rates."""

    p_missing: float = 0.5
    p_double: float = 0.35
    p_corrupt_any: float = 0.5
    p_corrupt_modality: float = 0.35
    sev_range: Tuple[float, float] = (0.1, 0.6)
    #: Name of a single :data:`corruption.CORRUPTION_FAMILIES` entry to train
    #: against, or ``None`` for all nine operators, which is what every
    #: published result used.
    family: Optional[str] = None


def sentiment_to_class(y: float) -> int:
    """Seven-way discretisation of continuous sentiment intensity."""
    return int(round(float(np.clip(y, -3.0, 3.0)))) + 3


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see docs/data.md")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- #
# Normalised split
# --------------------------------------------------------------------------- #
class NormalizedSplit:
    """Z-scored, padding-zeroed features for one split, built once."""

    def __init__(
        self,
        npz: Mapping[str, np.ndarray],
        split: str,
        modalities: Sequence[str] = MODALITIES,
    ) -> None:
        self.split = split
        self.modalities = tuple(modalities)
        self.y = np.asarray(npz[f"{split}_label"], dtype=np.float32)
        self.lens = np.asarray(npz[f"{split}_len"], dtype=np.int64)
        self.n = len(self.y)
        first = self.modalities[0]
        self.T = int(npz[f"{split}_{first}"].shape[1])
        step = np.arange(self.T)[None, :]
        self.valid = (step >= (self.T - self.lens[:, None])).astype(np.float32)

        self.x: Dict[str, np.ndarray] = {}
        for m in self.modalities:
            mean = np.asarray(npz[f"stat_{m}_mean"], dtype=np.float32)
            std = np.asarray(npz[f"stat_{m}_std"], dtype=np.float32)
            key = f"{split}_{m}"
            z = npz[key]
            if z.dtype != np.float32 or not z.flags.owndata:
                z = np.array(z, dtype=np.float32)
                npz[key] = z
            z -= mean
            z /= std
            np.clip(z, -CLIP, CLIP, out=z)
            z *= self.valid[:, :, None]
            self.x[m] = z

        self.dims = {m: self.x[m].shape[2] for m in self.modalities}
        cls_key = f"{split}_label_cls"
        if cls_key in npz:
            self.y_cls = np.asarray(npz[cls_key], dtype=np.int64)
        else:
            self.y_cls = np.asarray([sentiment_to_class(v) for v in self.y],
                                    dtype=np.int64)
        # After normalisation the per-dimension standard deviation is about 1,
        # which is what makes severities comparable across modalities.
        self.feat_std = {m: np.ones(self.dims[m], dtype=np.float32)
                         for m in self.modalities}


_SPLIT_CACHE: Dict[Tuple[int, str, Tuple[str, ...]], NormalizedSplit] = {}


def get_split(
    npz: Mapping[str, np.ndarray],
    split: str,
    modalities: Sequence[str] = MODALITIES,
) -> NormalizedSplit:
    key = (id(npz), split, tuple(modalities))
    if key not in _SPLIT_CACHE:
        _SPLIT_CACHE[key] = NormalizedSplit(npz, split, modalities)
    return _SPLIT_CACHE[key]


# --------------------------------------------------------------------------- #
# Vectorised corruption over a whole split
# --------------------------------------------------------------------------- #
def _frame_selection(
    rng: np.random.Generator, lens: np.ndarray, T: int, frac: float, mode: str
) -> np.ndarray:
    """``(N, T)`` boolean mask of frames to destroy, inside the valid region."""
    N = len(lens)
    pos = np.arange(T)[None, :]
    start_valid = (T - lens)[:, None]
    valid = pos >= start_valid
    n = np.rint(frac * lens).astype(np.int64)
    n = np.minimum(n, lens)
    if mode == "contiguous":
        room = np.maximum(lens - n, 0)
        offset = (rng.random(N) * (room + 1)).astype(np.int64)
        lo = start_valid + offset[:, None]
        return (pos >= lo) & (pos < lo + n[:, None]) & valid
    if mode == "random":
        r = rng.random((N, T))
        r[~valid] = np.inf
        rank = np.argsort(np.argsort(r, axis=1), axis=1)
        return (rank < n[:, None]) & valid
    if mode == "tail":
        return (pos >= (T - n[:, None])) & valid
    raise ValueError(mode)


def apply_corruption_batch(
    x: np.ndarray,
    kind: str,
    severity: float,
    lens: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorised :func:`corruption.apply_corruption` over ``(N, T, D)``."""
    if severity <= 0.0:
        return x
    T = x.shape[1]
    if kind in ("gaussian_noise", "feature_noise", "embedding_noise"):
        # Generated in blocks: a full-split normal draw would transiently double
        # the resident set for the wide text stream.
        out = x.copy()
        scale = np.float32(severity * NOISE_GAIN)
        for s in range(0, out.shape[0], 512):
            block = out[s : s + 512]
            block += scale * rng.standard_normal(block.shape, dtype=np.float32)
        return out
    if kind == "amplitude_degradation":
        return x * np.float32(1.0 - severity)

    # ---- operators held out of training ----------------------------------
    # The arrays reaching this function are already standardised, so a step of
    # ``severity * 2`` is two training standard deviations, matching the
    # per-sample implementation.
    if kind == "dim_dropout":
        D = x.shape[2]
        n = int(round(severity * D))
        out = x.copy()
        if n > 0:
            idx = rng.choice(D, size=min(n, D), replace=False)
            out[:, :, idx] = 0.0
        return out
    if kind == "quantise":
        step = np.float32(max(severity * 2.0, 1e-6))
        return (np.round(x / step) * step).astype(np.float32)
    if kind == "temporal_shuffle":
        sel = _frame_selection(rng, lens, T, severity, "random")
        out = x.copy()
        for i in range(out.shape[0]):
            idx = np.flatnonzero(sel[i])
            if idx.size > 1:
                out[i, idx] = out[i, rng.permutation(idx)]
        return out

    mode = {"temporal_mask": "contiguous", "frame_dropout": "random",
            "token_mask": "random", "partial_removal": "tail"}[kind]
    out = x.copy()
    out[_frame_selection(rng, lens, T, severity, mode)] = 0.0
    return out


class PerturbedSplit:
    """A split with one :class:`EvalCondition` materialised."""

    def __init__(self, base: NormalizedSplit, condition: EvalCondition) -> None:
        self.base = base
        self.condition = condition
        mods = base.modalities
        rng = np.random.default_rng(condition.seed())
        self.avail = np.ones((base.n, len(mods)), dtype=np.float32)
        self.severity = np.zeros((base.n, len(mods)), dtype=np.float32)
        for m in condition.missing:
            if m in mods:
                self.avail[:, mods.index(m)] = 0.0
        # Absent modalities need no array surgery: the model gates them by
        # ``avail``, so the original shared buffers are kept.
        self.x = dict(base.x)
        for spec in condition.corruptions:
            if spec.modality in condition.missing or spec.modality not in mods:
                continue
            j = mods.index(spec.modality)
            self.x[spec.modality] = apply_corruption_batch(
                base.x[spec.modality], spec.kind, spec.severity, base.lens, rng)
            self.severity[:, j] = np.maximum(self.severity[:, j], spec.severity)

    def batches(self, batch_size: int,
                device: Optional[torch.device] = None) -> Iterator[dict]:
        b = self.base
        for s in range(0, b.n, batch_size):
            e = min(s + batch_size, b.n)
            out = {m: torch.from_numpy(self.x[m][s:e]) for m in b.modalities}
            out.update(
                frame_mask=torch.from_numpy(b.valid[s:e]),
                avail=torch.from_numpy(self.avail[s:e]),
                severity=torch.from_numpy(self.severity[s:e]),
                label=torch.from_numpy(b.y[s:e]),
                label_cls=torch.from_numpy(b.y_cls[s:e]),
                index=torch.arange(s, e, dtype=torch.long),
            )
            if device is not None:
                out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
            yield out


class EvalLoader:
    """Re-iterable batch source over a :class:`PerturbedSplit`."""

    def __init__(self, split: PerturbedSplit, batch_size: int) -> None:
        self.split = split
        self.batch_size = batch_size

    def __iter__(self):
        return self.split.batches(self.batch_size)

    def __len__(self) -> int:
        return (self.split.base.n + self.batch_size - 1) // self.batch_size


def eval_loader(
    npz: Mapping[str, np.ndarray],
    split: str,
    condition: EvalCondition,
    batch_size: int,
    modalities: Sequence[str] = MODALITIES,
) -> EvalLoader:
    return EvalLoader(PerturbedSplit(get_split(npz, split, modalities), condition),
                      batch_size)


# --------------------------------------------------------------------------- #
# Training dataset
# --------------------------------------------------------------------------- #
class AffectDataset(Dataset):
    """Training split with per-sample missing / corruption augmentation.

    The augmentation is applied identically for every method in the comparison,
    so a robustness difference cannot come from the augmentation alone.
    """

    def __init__(
        self,
        npz: Mapping[str, np.ndarray],
        split: str,
        augment: Optional[AugmentConfig] = None,
        seed: int = 0,
        modalities: Sequence[str] = MODALITIES,
    ) -> None:
        self.base = get_split(npz, split, modalities)
        self.modalities = tuple(modalities)
        self.augment = augment
        self.base_seed = seed
        self._epoch = 0

    @property
    def dims(self) -> Dict[str, int]:
        return self.base.dims

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self.base.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        b = self.base
        mods = self.modalities
        rng = np.random.default_rng(
            (self.base_seed * 1_000_003 + self._epoch * 7_919 + idx) % (2 ** 31 - 1))
        feats = {m: b.x[m][idx] for m in mods}  # views, copied only if corrupted
        avail = np.ones(len(mods), dtype=np.float32)
        sev = np.zeros(len(mods), dtype=np.float32)

        if self.augment is not None:
            missing = sample_missing_pattern(
                rng, self.augment.p_missing, self.augment.p_double, mods)
            for m in missing:
                avail[mods.index(m)] = 0.0
            present = [m for m in mods if m not in missing]
            kinds = (CORRUPTION_FAMILIES[self.augment.family]
                     if self.augment.family else None)
            for spec in sample_corruptions(
                    rng, present, self.augment.p_corrupt_any,
                    self.augment.p_corrupt_modality, self.augment.sev_range,
                    kinds_by_modality=kinds):
                j = mods.index(spec.modality)
                feats[spec.modality] = apply_corruption(
                    feats[spec.modality], spec.kind, spec.severity,
                    b.feat_std[spec.modality], rng, valid_len=int(b.lens[idx]))
                sev[j] = max(sev[j], spec.severity)

        out = {m: torch.from_numpy(np.ascontiguousarray(feats[m])) for m in mods}
        out.update(
            frame_mask=torch.from_numpy(b.valid[idx]),
            avail=torch.from_numpy(avail),
            severity=torch.from_numpy(sev),
            label=torch.tensor(float(b.y[idx]), dtype=torch.float32),
            label_cls=torch.tensor(int(b.y_cls[idx]), dtype=torch.long),
            index=torch.tensor(idx, dtype=torch.long),
        )
        return out


def make_loader(ds: Dataset, batch_size: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=False,
        persistent_workers=num_workers > 0,
    )
