"""Collect per-seed UMCB tables into one summary.

    python scripts/collect_results.py runs --dataset mosei

Writes ``results/<dataset>_per_seed.csv`` (one row per run per condition
family) and ``results/<dataset>_summary.csv`` (one row per configuration, mean
and standard deviation across seeds).

The aggregate is the mean over the 58 perturbed conditions; the clean condition
is carried in its own column rather than averaged in.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score.benchmark.conditions import build_conditions, condition_families
from score.benchmark.metrics import to_error

RUN = re.compile(r"^(?P<config>.+)_(?P<dataset>[^_]+)_seed(?P<seed>\d+)$")


def summarise_run(csv: Path, metric: str) -> dict:
    df = pd.read_csv(csv)
    if metric not in df.columns:
        raise SystemExit(f"{csv}: no column {metric!r}")
    score = {r["condition"]: to_error(metric, r[metric]) for _, r in df.iterrows()}
    fams = condition_families(build_conditions())

    def mean(names):
        vals = [score[n] for n in names if n in score]
        return sum(vals) / len(vals) if vals else float("nan")

    perturbed = [n for n in score if n != "clean"]
    return {
        "clean": score.get("clean", float("nan")),
        "avg_missing": mean(fams.get("missing", [])),
        "avg_corrupt": mean(fams.get("corrupt", [])),
        "avg_mixed": mean(fams.get("mixed", [])),
        "avg_all": mean(perturbed),
        "n_conditions": len(score),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--metric", default="MAE")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    rows = []
    for d in sorted(args.runs.glob("*")):
        csv = d / "umcb.csv"
        if not csv.exists():
            continue
        m = RUN.match(d.name)
        if not m:
            continue
        if args.dataset and m.group("dataset") != args.dataset:
            continue
        row = {"config": m.group("config"), "dataset": m.group("dataset"),
               "seed": int(m.group("seed"))}
        log = d / "train_log.json"
        if log.exists():
            info = json.loads(log.read_text(encoding="utf-8"))
            row["params"] = info.get("n_params")
            row["best_epoch"] = info.get("best_epoch")
        row.update(summarise_run(csv, args.metric))
        rows.append(row)

    if not rows:
        raise SystemExit(f"no completed runs under {args.runs}")

    per_seed = pd.DataFrame(rows).sort_values(["config", "seed"])
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.dataset or "all"
    per_seed.to_csv(args.out / f"{tag}_per_seed.csv", index=False)

    agg = (per_seed.groupby("config")
           .agg(seeds=("seed", "count"),
                clean=("clean", "mean"),
                avg_missing=("avg_missing", "mean"),
                avg_corrupt=("avg_corrupt", "mean"),
                avg_mixed=("avg_mixed", "mean"),
                avg_all=("avg_all", "mean"),
                avg_all_sd=("avg_all", "std"))
           .reset_index()
           .sort_values("avg_all"))
    agg.to_csv(args.out / f"{tag}_summary.csv", index=False)

    print(f"{len(per_seed)} runs, {len(agg)} configurations "
          f"({args.metric}, lower is better)")
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
