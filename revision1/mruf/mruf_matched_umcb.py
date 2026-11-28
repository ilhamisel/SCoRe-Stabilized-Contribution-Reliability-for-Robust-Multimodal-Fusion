"""The matched MRUF rerun (H3), under the frozen 59-condition UMCB protocol.

Section 7 of the brief calls this one of the highest-value experiments, and
lists exactly why the previous attempt was not a fair test of MRUF:

* its hyperparameters belonged to its own preprocessing;
* it ran in our feature space regardless;
* the availability signal differed;
* training was cut by wall clock;
* there was a single seed.

This run addresses all five.

* **Same split, same features as the locked leaderboard.** The GloVe track --
  ``mosei.npz`` -- is what M3's 0.6512 is measured on, so a result here can be
  placed in the same table. Their loader takes precomputed text when
  ``use_bert`` is false.
* **Their own early stopping runs to completion.** ``MRUF.do_train`` already
  selects on the validation split (``KeyEval`` = Loss) and stops on its own
  patience; nothing is truncated.
* **Availability is handled with their own mechanism.** ``MRUF.forward``
  accepts ``modality_mask`` and zeroes the projected stream for a dropped
  modality. Two evaluation variants are produced from the same trained model:
  ``native`` (missing modality = zeroed input, no mask) and
  ``matched_availability`` (their mask is set for the missing modality), so the
  asymmetry flagged last time becomes a measured sensitivity rather than an
  unstated confound.
* **Five shared seeds**, 0-4, paired with our own.
* **A validation-only hyperparameter search**, pre-registered in
  ``results/registry/MRUF_SEARCH_SPACE_PREREGISTRATION.json`` before any of
  this ran, to compensate the preprocessing mismatch. M3 gets no equivalent
  budget because it is frozen; that asymmetry favours MRUF and is deliberate.
  The test split is never read during selection.

    python -m experiments.mruf_matched_umcb --search
    python -m experiments.mruf_matched_umcb --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MRUF_DIR = ROOT / "external" / "MRUF"

from experiments.gcnet_family_common import AUG  # noqa: E402
from src.data.corruption import CORRUPTIONS, MODALITIES  # noqa: E402
from src.data.dataset import (  # noqa: E402
    apply_corruption_batch,
    build_eval_conditions,
)
from src.evaluation.metrics import affect_metrics  # noqa: E402
from src.utils.io import PROJECT_ROOT, get_logger  # noqa: E402

REG = PROJECT_ROOT / "results" / "registry"
OUTROOT = PROJECT_ROOT / "results" / "stage7" / "runs" / "mosei"
PICKLE = MRUF_DIR / "dataset" / "MOSEI" / "Processed" / "aligned_50_glove.pkl"
CONFIG = PROJECT_ROOT / "configs" / "mruf_track_a_config.json"
#: Their loader calls the visual stream "vision"; ours calls it "visual".
THEIRS = {"text": "text", "audio": "audio", "visual": "vision"}


class Args(dict):
    """Their code mixes attribute and item access on the config object."""

    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def load_split(split: str) -> Dict[str, np.ndarray]:
    import pickle

    with open(PICKLE, "rb") as fh:
        data = pickle.load(fh)
    d = data[split]
    return {"text": np.asarray(d["text"], dtype=np.float32),
            "audio": np.asarray(d["audio"], dtype=np.float32),
            "visual": np.asarray(d["vision"], dtype=np.float32),
            "label": np.asarray(d["regression_labels"], dtype=np.float32),
            "len": np.asarray(d["audio_lengths"], dtype=np.int64)}


def augment(x: Dict[str, np.ndarray], lens: np.ndarray,
            rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Our training-time degradation, at the rates our own models train under."""
    n = len(lens)
    out = {m: x[m].copy() for m in MODALITIES}
    drop = rng.random(n) < AUG["p_missing"]
    for i in np.where(drop)[0]:
        k = 2 if rng.random() < AUG["p_double"] else 1
        for m in rng.choice(MODALITIES, size=min(k, len(MODALITIES) - 1),
                            replace=False):
            out[m][i] = 0.0
    corr = rng.random(n) < AUG["p_corrupt_any"]
    for m in MODALITIES:
        idx = np.where(corr & (rng.random(n) < AUG["p_corrupt_modality"]))[0]
        if len(idx) == 0:
            continue
        kind = str(rng.choice(CORRUPTIONS[m]))
        sev = float(rng.uniform(*AUG["sev_range"]))
        out[m][idx] = apply_corruption_batch(out[m][idx], kind, sev,
                                             lens[idx], rng)
    return out


def perturb(base: Dict[str, np.ndarray], cond) -> Dict[str, np.ndarray]:
    x = {m: base[m].copy() for m in MODALITIES}
    for m in cond.missing:
        x[m][:] = 0.0
    rng = np.random.default_rng(cond.seed)
    for spec in cond.corruptions:
        if spec.modality in cond.missing:
            continue
        x[spec.modality] = apply_corruption_batch(
            x[spec.modality], spec.kind, float(spec.severity), base["len"], rng)
    x["label"] = base["label"]
    return x


@torch.no_grad()
def predict(model, x: Dict[str, np.ndarray], device: torch.device,
            modality_mask=None, batch: int = 128) -> np.ndarray:
    out: List[np.ndarray] = []
    n = len(x["label"])
    for s in range(0, n, batch):
        e = min(s + batch, n)
        t = torch.from_numpy(x["text"][s:e]).to(device)
        a = torch.from_numpy(x["audio"][s:e]).to(device)
        v = torch.from_numpy(x["visual"][s:e]).to(device)
        y = model(t, a, v, is_distill=True, modality_mask=modality_mask)
        out.append(y["output_logit"].detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out)


#: Flipped on only while the training split is being iterated.
AUGMENT = {"on": False, "rng": None}


def install_augmentation(MMDataset) -> None:
    """Augment the training split on access, leaving their loader otherwise be.

    Our own models see a fresh sample of missingness and corruption every
    epoch.  Their dataset is built once, so the exposure is matched here by
    perturbing each training item as it is read.  Validation and test items are
    never touched, and the arrays on disk are unchanged.
    """
    original = MMDataset.__getitem__

    def __getitem__(self, index):
        sample = original(self, index)
        if not (AUGMENT["on"] and getattr(self, "mode", "") == "train"):
            return sample
        rng = AUGMENT["rng"]
        lens = np.array([sample["text"].shape[0]], dtype=np.int64)
        x = {m: sample[THEIRS[m]].numpy()[None] for m in MODALITIES}
        x = augment(x, lens, rng)
        for m in MODALITIES:
            sample[THEIRS[m]] = torch.from_numpy(x[m][0])
        return sample

    MMDataset.__getitem__ = __getitem__


def build(device, cfg_overrides: Dict[str, object]):
    """Their config, their model triple, their dataloaders."""
    sys.path.insert(0, str(MRUF_DIR))
    from config import get_config_regression  # noqa: E402
    from data_loader import MMDataLoader, MMDataset  # noqa: E402
    from trains import ATIO  # noqa: E402
    from trains.singleTask.model import mruf  # noqa: E402
    from trains.singleTask.distillnets import (  # noqa: E402
        get_distillation_kernel,
        get_distillation_kernel_homo,
    )

    args = get_config_regression("mruf", "mosei", CONFIG)
    args["featurePath"] = str(PICKLE)
    args.featurePath = str(PICKLE)
    args["feature_dims"] = [300, 74, 35]
    args["device"] = device
    args.device = device
    args["is_distill"] = True
    args.is_distill = True
    # Their run.py sets these three from CLI flags before the loader reads
    # them; we drive the loader directly, so they are supplied here with the
    # same "unset" value their default produces.
    for k in ("feature_T", "feature_A", "feature_V"):
        args[k] = ""
        setattr(args, k, "")
    # cur_seed only feeds their progress line, but their trainer reads it
    # unconditionally; run.py sets it per seed and we drive the trainer
    # directly, so it is supplied here.
    for k, v in (("train_mode", "regression"), ("dataset_name", "mosei"),
                 ("model_name", "mruf"), ("mode", ""), ("cur_seed", 1)):
        args[k] = args.get(k) or v
        setattr(args, k, args[k])
    for k, v in cfg_overrides.items():
        args[k] = v
        setattr(args, k, v)

    install_augmentation(MMDataset)
    dataloader = MMDataLoader(args, 0)

    # Exactly the construction in their run.py::_run for the distill path,
    # including *their* softmax -- scipy's takes an axis where theirs takes a
    # temperature, so importing the wrong one silently changes the prior.
    from trains.singleTask.misc import softmax  # noqa: E402

    args.gd_size_low, args.w_losses_low, args.metric_low = 64, [1, 10], "l1"
    args.gd_size_high, args.w_losses_high, args.metric_high = 32, [1, 10], "l1"
    idx = [0, 1, 2]
    core = mruf.MRUF(args).to(device)
    homo = get_distillation_kernel_homo.DistillationKernel(
        n_classes=1, hidden_size=args.dst_feature_dim_nheads[0],
        gd_size=args.gd_size_low, to_idx=idx, from_idx=idx,
        gd_prior=softmax([0, 0, 1, 0, 1, 0], 0.25), gd_reg=10,
        w_losses=args.w_losses_low, metric=args.metric_low, alpha=1 / 8,
        hyp_params=args).to(device)
    hetero = get_distillation_kernel.DistillationKernel(
        n_classes=1, hidden_size=args.dst_feature_dim_nheads[0] * 2,
        gd_size=args.gd_size_high, to_idx=idx, from_idx=idx,
        gd_prior=softmax([0, 0, 1, 0, 1, 1], 0.25), gd_reg=10,
        w_losses=args.w_losses_high, metric=args.metric_high, alpha=1 / 8,
        hyp_params=args).to(device)
    trainer = ATIO().getTrain(args)
    return args, dataloader, [core, homo, hetero], trainer


def validation_mae(model, device) -> float:
    v = load_split("valid")
    pred = predict(model, v, device)
    return float(np.mean(np.abs(pred - v["label"])))


def run_search(device, logger) -> Dict[str, object]:
    """The pre-registered validation-only grid. The test split is never read."""
    space = json.load(open(REG / "MRUF_SEARCH_SPACE_PREREGISTRATION.json",
                           encoding="utf-8"))
    grid = space["space"]
    trials, results = [], []
    for lr in grid["learning_rate"]:
        for bs in grid["batch_size"]:
            for td in grid["text_dropout"]:
                trials.append({"learning_rate": lr, "batch_size": bs,
                               "text_dropout": td})
    trials = trials[:space["max_trials"]]
    logger.info("pre-registered search: %d trials", len(trials))

    for i, t in enumerate(trials):
        torch.manual_seed(0)
        np.random.seed(0)
        AUGMENT["on"], AUGMENT["rng"] = True, np.random.default_rng(0)
        args, dl, model, trainer = build(device, t)
        t0 = time.time()
        trainer.do_train(model, dl)
        AUGMENT["on"] = False
        score = validation_mae(model[0], device)
        results.append({**t, "valid_mae": score,
                        "minutes": (time.time() - t0) / 60})
        logger.info("trial %2d %s -> valid MAE %.4f (%.1f min)",
                    i + 1, t, score, results[-1]["minutes"])
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(results).sort_values("valid_mae")
    df.to_csv(REG / "mruf_search_results.csv", index=False)
    best = df.iloc[0].to_dict()
    json.dump(best, open(REG / "mruf_selected_config.json", "w",
                         encoding="utf-8"), indent=2)
    logger.info("selected %s", best)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--search", action="store_true",
                    help="run the pre-registered validation-only search")
    ap.add_argument("--timing", action="store_true",
                    help="measure one epoch and exit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    logger = get_logger("mruf_matched", REG / "mruf_matched.log")
    if not PICKLE.exists():
        raise SystemExit("build the GloVe pickle first: "
                         "python -m experiments.mruf_track_a "
                         "--features glove --build")
    device = torch.device(a.device)

    if a.timing:
        AUGMENT["on"], AUGMENT["rng"] = True, np.random.default_rng(0)
        args, dl, model, trainer = build(device, {})
        n = len(dl["train"])
        # Time real optimisation steps, not just data loading: the cost that
        # decides the seed budget is the forward/backward of their model
        # triple, and it is what made the previous attempt take 6.5 hours.
        import torch.optim as optim
        params = (list(model[0].parameters()) + list(model[1].parameters())
                  + list(model[2].parameters()))
        opt = optim.Adam(params, lr=args.learning_rate)
        crit = torch.nn.L1Loss()
        steps, t0 = 15, None
        for i, b in enumerate(dl["train"]):
            if i == 0:
                torch.cuda.synchronize()
                t0 = time.time()
            if i >= steps:
                break
            t = b["text"].to(device)
            au = b["audio"].to(device)
            v = b["vision"].to(device)
            y = b["labels"]["M"].to(device).view(-1, 1)
            out = model[0](t, au, v, is_distill=True)
            loss = crit(out["output_logit"], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        per_step = (time.time() - t0) / steps
        print(f"batches/epoch {n}; {per_step * 1000:.0f} ms/step "
              f"-> {n * per_step / 60:.1f} min/epoch (core model only, "
              f"under current GPU load)")
        return

    if a.search:
        run_search(device, logger)
        return

    sel_f = REG / "mruf_selected_config.json"
    sel = {}
    if sel_f.exists():
        raw = json.load(open(sel_f, encoding="utf-8"))
        sel = {k: raw[k] for k in ("learning_rate", "batch_size",
                                   "text_dropout") if k in raw}
        if "batch_size" in sel:
            sel["batch_size"] = int(sel["batch_size"])
    logger.info("seed %d, selected config %s", a.seed, sel or "published default")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    AUGMENT["on"], AUGMENT["rng"] = True, np.random.default_rng(a.seed)
    args, dl, model, trainer = build(device, sel)
    t0 = time.time()
    trainer.do_train(model, dl)
    train_seconds = time.time() - t0
    AUGMENT["on"] = False
    core = model[0]
    logger.info("trained in %.1f min", train_seconds / 60)

    base = load_split("test")
    conds = build_eval_conditions((0.1, 0.2, 0.4, 0.6), include_mixed=True,
                                  modalities=tuple(MODALITIES))
    for variant in ("native", "matched_availability"):
        rows: List[Dict] = []
        for cname, cond in conds.items():
            x = perturb(base, cond)
            mask = None
            if variant == "matched_availability" and cond.missing:
                mask = [0 if m in cond.missing else 1
                        for m in ("text", "audio", "visual")]
            pred = predict(core, x, device, modality_mask=mask)
            m = affect_metrics(pred, base["label"])
            rows.append({"condition": cname,
                         "family": ("clean" if cname == "clean"
                                    else cname.split("::")[0]),
                         "modality": (cond.corruptions[0].modality
                                      if cond.corruptions else None),
                         "corruption": (cond.corruptions[0].kind
                                        if cond.corruptions else None),
                         "severity": (float(cond.corruptions[0].severity)
                                      if cond.corruptions else np.nan),
                         "n_missing": len(cond.missing), **m})
        df = pd.DataFrame(rows)
        name = ("MRUF_matched" if variant == "native"
                else "MRUF_matched_availability")
        outdir = OUTROOT / name / f"seed{a.seed}"
        outdir.mkdir(parents=True, exist_ok=True)
        df.to_csv(outdir / "metrics.csv", index=False)
        json.dump({
            "config": {
                "name": name, "dataset": "mosei", "task": "regression",
                "modalities": list(MODALITIES),
                "source": "external/MRUF official implementation @ c43c621",
                "track": "matched",
                "availability_variant": variant,
                "hyperparameters": (f"their published defaults with the "
                                    f"pre-registered validation-only "
                                    f"selection {sel}" if sel else
                                    "their published defaults, unchanged"),
                "protocol_changes": [
                    "training features degraded at our augmentation rates",
                    "their own validation-based early stopping run to "
                    "completion (not truncated)",
                ],
                "architecture_changes": "none",
                "features": "our normalised CMU-MOSEI GloVe tensors (300/74/35)",
            },
            "n_params": int(sum(p.numel() for p in core.parameters())),
            "seed": a.seed, "train_seconds": train_seconds, "epochs_run": 1,
        }, open(outdir / "info.json", "w", encoding="utf-8"), indent=2)
        clean = float(df.loc[df.condition == "clean", "MAE"].iloc[0])
        pert = float(df.loc[df.condition != "clean", "MAE"].mean())
        cc = float(df.loc[df.condition == "clean", "Corr"].iloc[0])
        print(f"MRUF {variant}: clean {clean:.4f} (Corr {cc:.4f}) "
              f"avg_all {pert:.4f}")
        logger.info("%s clean=%.4f avg_all=%.4f corr=%.4f",
                    variant, clean, pert, cc)


if __name__ == "__main__":
    main()
