"""Train one SCoRe model.

    python -m score.train --config configs/score_frozen.yaml --seed 0
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from . import config as config_mod
from .benchmark.data import load_npz
from .trainer import train_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=None,
                    help="path to the feature archive; defaults to "
                         "data/processed/<dataset>.npz")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory; defaults to runs/<name>_seed<seed>")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = config_mod.load(args.config)
    name = cfg.get("name", args.config.stem)
    data = args.data or Path("data/processed") / f"{cfg.get('dataset', 'mosei')}.npz"
    out = args.out or Path("runs") / f"{name}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"config {args.config}  digest {config_mod.digest(cfg)[:16]}")
    npz = load_npz(data)
    model, info = train_model(cfg, npz, torch.device(args.device), args.seed)

    torch.save({"state_dict": model.state_dict(), "config": cfg,
                "seed": args.seed}, out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(info, indent=2),
                                        encoding="utf-8")
    print(f"wrote {out / 'model.pt'}")
    print(f"  best epoch {info['best_epoch']}  "
          f"validation score {info['best_val_score']:.4f}")


if __name__ == "__main__":
    main()
