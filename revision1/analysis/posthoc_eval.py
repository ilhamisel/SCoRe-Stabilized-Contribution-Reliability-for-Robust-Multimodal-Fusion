"""Per-sample quantities on the test split, for every condition, from saved models.

No training.  For each (arm, seed) the saved student -- and, where the run
recorded one, the saved EMA teacher -- is run over the 59 protocol conditions
and the following are stored per sample:

    gate        fusion weights of the student
    logit       pre-sigmoid reliability logits of the student
    mod_err     absolute error of each unimodal head (the input of Eq. 18)
    err         absolute error of the fused prediction
    c_student   signed leave-one-out contribution from the student weights
    c_teacher   signed leave-one-out contribution from the teacher weights

The fused error is checked against the run's own metrics.csv, so a model that
did not load as trained stops the script.

    python Revision_1/analysis/posthoc_eval.py --dataset mosei
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import RECORDED, ROOT, SEEDS, frozen_dir, recorded_dir  # noqa: E402
from src.data.dataset import build_eval_conditions, eval_loader, load_npz  # noqa: E402
from src.models.coalitions import CoalitionEvaluator  # noqa: E402
from src.train.loop import build_model  # noqa: E402

POST = ROOT / "results" / "revision1" / "posthoc"


def arms_for(dataset: str):
    out = {a: (lambda s, a=a: recorded_dir(dataset, a, s)) for a in RECORDED[dataset]}
    out["RADF"] = lambda s: frozen_dir(dataset, "RADF", s)
    return out


def load(run: Path, which: str, dims, device):
    cfg = json.loads((run / "info.json").read_text())["config"]
    model = build_model(cfg, dims)
    model.load_state_dict(torch.load(run / which, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mosei")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    dataset = args.dataset
    out_dir = POST / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = load_npz(dataset, ROOT)
    mods = ("text", "audio", "visual")
    dims = {m: int(npz[f"train_{m}"].shape[-1]) for m in mods}
    empty = float(np.asarray(npz["train_label"]).reshape(-1).mean())
    conditions = build_eval_conditions()
    names = list(conditions)
    assert len(names) == 59, len(names)

    arms = arms_for(dataset)
    if args.arms:
        arms = {a: arms[a] for a in args.arms.split(",")}

    jobs = []
    for arm, where in arms.items():
        for seed in SEEDS:
            run = where(seed)
            dst = out_dir / f"{arm}_seed{seed}.npz"
            if dst.exists():
                continue
            if not (run / "metrics.csv").exists():
                print(f"  missing run, skipped: {run}")
                continue
            student = load(run, "model.pt", dims, device)
            teacher = (load(run, "teacher.pt", dims, device)
                       if (run / "teacher.pt").exists() else None)
            jobs.append({
                "arm": arm, "seed": seed, "run": run, "dst": dst,
                "student": student,
                "s_eval": CoalitionEvaluator(student, empty_value=empty),
                "t_eval": (CoalitionEvaluator(teacher, empty_value=empty)
                           if teacher is not None else None),
                "acc": {},
            })
    print(f"{dataset}: {len(jobs)} models")
    if not jobs:
        return

    avail_rows = []
    for ci, name in enumerate(names):
        loader = eval_loader(npz, "test", conditions[name], 512, mods)
        batches = [{k: v.to(device) for k, v in b.items()} for b in loader]
        avail_rows.append(batches[0]["avail"][0].cpu().numpy())
        for j in jobs:
            got = {}
            for b in batches:
                y = b["label"].reshape(-1)
                o = j["student"](b)
                n = y.shape[0]
                parts = {
                    "gate": o.weights,
                    "logit": o.aux["reliability_logit"],
                    "mod_err": (o.mod_mu.reshape(n, -1) - y[:, None]).abs(),
                    "err": (o.mu.reshape(-1) - y).abs(),
                    "c_student": j["s_eval"].leave_one_out(
                        b, y, base_avail=b["avail"], clamp=False),
                }
                if j["t_eval"] is not None:
                    parts["c_teacher"] = j["t_eval"].leave_one_out(
                        b, y, base_avail=b["avail"], clamp=False)
                for k, v in parts.items():
                    got.setdefault(k, []).append(v.float().cpu().numpy())
            for k, v in got.items():
                j["acc"].setdefault(k, []).append(np.concatenate(v))
        del batches
        if ci % 10 == 0:
            print(f"  condition {ci + 1}/59", flush=True)

    label = np.asarray(npz["test_label"], dtype=np.float32).reshape(-1)
    for j in jobs:
        arrs = {k: np.stack(v) for k, v in j["acc"].items()}
        ref = pd.read_csv(j["run"] / "metrics.csv").set_index("condition").MAE
        got = arrs["err"].mean(axis=1)
        worst = max(abs(got[i] - ref[n]) for i, n in enumerate(names))
        if worst > 1e-4:
            raise SystemExit(f"{j['arm']} seed {j['seed']}: fused error differs "
                             f"from metrics.csv by {worst:.2e}")
        np.savez_compressed(j["dst"], conditions=np.asarray(names),
                            avail=np.stack(avail_rows), label=label, **arrs)
    print(f"{dataset}: wrote {len(jobs)} files to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
