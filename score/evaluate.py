"""Evaluate a trained model on the UMCB grid.

    python -m score.evaluate --checkpoint runs/score_seed0/model.pt --protocol umcb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .benchmark.conditions import build_conditions
from .benchmark.data import load_npz
from .benchmark.runner import run_umcb, summarise
from .trainer import build_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--protocol", default="umcb", choices=("umcb", "clean"))
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--metric", default="MAE")
    ap.add_argument("--out", type=Path, default=None,
                    help="CSV for the per-condition table; defaults to "
                         "<checkpoint dir>/umcb.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    data = args.data or Path("data/processed") / f"{cfg.get('dataset', 'mosei')}.npz"
    npz = load_npz(data)

    mods = tuple(cfg.get("modalities", ("text", "audio", "visual")))
    dims = {m: int(npz[f"train_{m}"].shape[2]) for m in mods}
    model = build_model(cfg, dims)
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device)

    conditions = build_conditions(modalities=mods)
    if args.protocol == "clean":
        conditions = {"clean": conditions["clean"]}
    out_csv = args.out or args.checkpoint.parent / "umcb.csv"

    df = run_umcb(model, npz, torch.device(args.device),
                  batch_size=cfg.get("train", {}).get("eval_batch_size", 256),
                  split=args.split, modalities=mods,
                  task=cfg.get("task", "regression"),
                  conditions=conditions, out_csv=out_csv)
    summary = summarise(df, args.metric)
    (out_csv.parent / "umcb_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{len(df)} conditions -> {out_csv}")
    for k in ("clean", "avg_missing", "avg_corrupt", "avg_mixed", "avg_all"):
        print(f"  {k:<12} {summary[k]:.4f}")


if __name__ == "__main__":
    main()
