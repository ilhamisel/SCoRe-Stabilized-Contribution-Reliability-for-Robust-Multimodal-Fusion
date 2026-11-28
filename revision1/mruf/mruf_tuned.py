"""R3.3: the pre-registered validation search for the official MRUF code.

One process trains one model.  Training is the authors' ``do_train`` driven as
in ``experiments/mruf_matched_umcb.py`` (same features, same matched
degradation exposure); nothing in their model, losses, optimiser or schedule is
changed.  Two things differ from that driver, both recorded in
ANALYSIS_PLAN.md section 13.1:

* the weights of the best validation epoch are restored after training, as the
  authors' own ``run.py`` does, and the last-epoch weights are kept as well so
  that both can be evaluated;
* each process writes its checkpoints to its own directory.

    python Revision_1/mruf_tuned.py --trial 3            # one search trial
    python Revision_1/mruf_tuned.py --select             # pick the configuration
    python Revision_1/mruf_tuned.py --seed 4 --tag tuned # one final run
    python Revision_1/mruf_tuned.py --seed 4 --tag default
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

import experiments.mruf_matched_umcb as M  # noqa: E402
from src.data.corruption import MODALITIES  # noqa: E402
from src.data.dataset import build_eval_conditions  # noqa: E402
from src.evaluation.metrics import affect_metrics  # noqa: E402

REG = ROOT / "results" / "registry"
SEARCH = ROOT / "results" / "revision1" / "mruf_search"
RUNS = ROOT / "results" / "revision1" / "runs" / "mosei"
TRIALS = json.loads((REG / "MRUF_SEARCH_TRIALS_REVISION1.json")
                    .read_text(encoding="utf-8"))
SELECTED = REG / "MRUF_SELECTED_CONFIG_REVISION1.json"
KEYS = ("learning_rate", "batch_size", "text_dropout")


def clean(cfg: Dict) -> Dict:
    return {"learning_rate": float(cfg["learning_rate"]),
            "batch_size": int(cfg["batch_size"]),
            "text_dropout": float(cfg["text_dropout"])}


def train(cfg: Dict, seed: int, work: Path, device) -> Dict:
    """Train once; return the core model, its two weight sets and timings."""
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    M.AUGMENT["on"], M.AUGMENT["rng"] = True, np.random.default_rng(seed)
    args, dl, model, trainer = M.build(device, clean(cfg))
    trainer.ckpt_dir = str(work)
    for f in ("best.pth", "latest.pth"):
        (work / f).unlink(missing_ok=True)
    t0 = time.time()
    hist = trainer.do_train(model, dl, return_epoch_results=True)
    seconds = time.time() - t0
    M.AUGMENT["on"] = False
    core = model[0]
    last = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
    best = torch.load(work / "best.pth", map_location="cpu")
    valid = [float(e["Loss"]) for e in hist["valid"]]
    return {"core": core, "last": last, "best": best, "seconds": seconds,
            "epochs": len(valid), "best_epoch": int(np.argmin(valid)) + 1,
            "valid_curve": valid}


def valid_mae(core, state, device) -> float:
    core.load_state_dict(state)
    core.eval()
    return M.validation_mae(core, device)


def evaluate(core, state, device) -> pd.DataFrame:
    """The 59 UMCB conditions, as in the paper's MRUF row."""
    core.load_state_dict(state)
    core.eval()
    base = M.load_split("test")
    conds = build_eval_conditions((0.1, 0.2, 0.4, 0.6), include_mixed=True,
                                  modalities=tuple(MODALITIES))
    rows: List[Dict] = []
    for cname, cond in conds.items():
        x = M.perturb(base, cond)
        mask = ([0 if m in cond.missing else 1 for m in MODALITIES]
                if cond.missing else None)
        pred = M.predict(core, x, device, modality_mask=mask)
        rows.append({"condition": cname,
                     "family": "clean" if cname == "clean" else cname.split("::")[0],
                     "n_missing": len(cond.missing),
                     **affect_metrics(pred, base["label"])})
    return pd.DataFrame(rows)


def run_trial(i: int, device) -> None:
    out = SEARCH / f"trial{i:02d}"
    if (out / "result.json").exists():
        print(f"trial {i} already done")
        return
    cfg = TRIALS["trials"][i]
    r = train(cfg, 0, out, device)
    res = {"trial": i, **clean(cfg), "seed": 0,
           "valid_mae_best": valid_mae(r["core"], r["best"], device),
           "valid_mae_last": valid_mae(r["core"], r["last"], device),
           "epochs": r["epochs"], "best_epoch": r["best_epoch"],
           "minutes": r["seconds"] / 60, "valid_curve": r["valid_curve"]}
    torch.save(r["last"], out / "last_state.pth")
    torch.save(r["best"], out / "best_state.pth")
    (out / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"trial {i} {clean(cfg)} valid MAE best {res['valid_mae_best']:.4f} "
          f"last {res['valid_mae_last']:.4f} ({res['minutes']:.0f} min)")


def select() -> None:
    rows = []
    for i in range(len(TRIALS["trials"])):
        f = SEARCH / f"trial{i:02d}" / "result.json"
        if not f.exists():
            raise SystemExit(f"trial {i} has not finished")
        r = json.loads(f.read_text(encoding="utf-8"))
        r.pop("valid_curve")
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("valid_mae_best", kind="stable")
    df.to_csv(REG / "MRUF_SEARCH_RESULTS_REVISION1.csv", index=False)
    best = df.iloc[0]
    default = clean(TRIALS["default"])
    chosen = clean(best)
    SELECTED.write_text(json.dumps({
        "selected": chosen, "trial": int(best.trial),
        "valid_mae_best": float(best.valid_mae_best),
        "is_default": chosen == default,
        "rule": "minimum validation MAE of the best-epoch model; test never read",
    }, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print("selected", chosen, "(the published default)" if chosen == default else "")


def reuse_trial(cfg: Dict, device):
    """Seed 0 of a configuration is the search trial itself: same seeding, same
    code path.  Its saved weights are evaluated instead of training it again."""
    for i, t in enumerate(TRIALS["trials"]):
        d = SEARCH / f"trial{i:02d}"
        if clean(t) == clean(cfg) and (d / "result.json").exists():
            res = json.loads((d / "result.json").read_text(encoding="utf-8"))
            _, _, model, _ = M.build(device, clean(cfg))
            return {"core": model[0],
                    "last": torch.load(d / "last_state.pth", map_location="cpu"),
                    "best": torch.load(d / "best_state.pth", map_location="cpu"),
                    "seconds": res["minutes"] * 60, "epochs": res["epochs"],
                    "best_epoch": res["best_epoch"],
                    "valid_curve": res["valid_curve"]}
    return None


def run_seed(seed: int, tag: str, device) -> None:
    done = all((RUNS / f"MRUF_{tag}_{w}" / f"seed{seed}" / "metrics.csv").exists()
               for w in ("best", "last"))
    if done:
        print(f"{tag} seed {seed} already done")
        return
    default = clean(TRIALS["default"])
    if tag == "default":
        cfg = default
    else:
        cfg = clean(json.loads(SELECTED.read_text(encoding="utf-8"))["selected"])
    work = RUNS / f"MRUF_{tag}_ckpt" / f"seed{seed}"
    r = reuse_trial(cfg, device) if seed == 0 else None
    if r is None:
        r = train(cfg, seed, work, device)
    work.mkdir(parents=True, exist_ok=True)
    for which in ("best", "last"):
        outdir = RUNS / f"MRUF_{tag}_{which}" / f"seed{seed}"
        outdir.mkdir(parents=True, exist_ok=True)
        df = evaluate(r["core"], r[which], device)
        (outdir / "info.json").write_text(json.dumps({
            "config": {"name": f"MRUF_{tag}_{which}", "dataset": "mosei",
                       "source": "external/MRUF official implementation @ c43c621",
                       "track": "matched", "hyperparameters": cfg,
                       "evaluated_weights": which},
            "seed": seed, "train_seconds": r["seconds"], "epochs": r["epochs"],
            "best_epoch": r["best_epoch"], "valid_curve": r["valid_curve"],
            "n_params": int(sum(p.numel() for p in r["core"].parameters())),
        }, indent=2), encoding="utf-8")
        df.to_csv(outdir / "metrics.csv", index=False)
        pert = float(df.loc[df.condition != "clean", "MAE"].mean())
        cl = float(df.loc[df.condition == "clean", "MAE"].iloc[0])
        print(f"MRUF {tag} seed {seed} {which}: clean {cl:.4f} avg_all {pert:.4f}")
    torch.save(r["best"], work / "best_state.pth")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=int, default=None)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", choices=("tuned", "default"), default="tuned")
    a = ap.parse_args()
    if a.select:
        select()
        return
    device = torch.device("cuda")
    if a.trial is not None:
        run_trial(a.trial, device)
    elif a.seed is not None:
        run_seed(a.seed, a.tag, device)
    else:
        raise SystemExit("give --trial, --select or --seed")


if __name__ == "__main__":
    main()
