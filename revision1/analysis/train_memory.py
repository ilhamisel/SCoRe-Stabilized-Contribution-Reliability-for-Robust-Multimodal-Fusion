"""R1 minor: peak GPU memory of training (Table 9 reports inference memory).

Three epochs of the unchanged training loop per arm, batch 128, seed 0.  The
peak covers everything the loop does on the GPU: forward, backward, optimiser
state, the coalition evaluations, the EMA teacher and the per-epoch validation.

    python Revision_1/analysis/train_memory.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import DATASETS, ROOT, write  # noqa: E402
from src.data.dataset import build_eval_conditions, load_npz  # noqa: E402
from src.train.loop import train_model  # noqa: E402
from src.utils.io import deep_update, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

ARMS = {"Gated backbone": ("configs/revision_selected.yaml", "radf_v2"),
        "M0 (student target)": ("configs/stage3/ablation.yaml", "M0_mruf_recipe"),
        "SCoRe (EMA teacher)": ("configs/stage3/ablation.yaml", "M3_loo_ema_kl_rank")}


def main() -> None:
    device = torch.device("cuda")
    base = load_config(ROOT / "configs/base.yaml")
    conditions = build_eval_conditions()
    rows = []
    for dataset in DATASETS:
        npz = load_npz(dataset, ROOT)
        dims = {m: int(npz[f"train_{m}"].shape[-1])
                for m in ("text", "audio", "visual")}
        for label, (zoo, name) in ARMS.items():
            patch = dict(yaml.safe_load((ROOT / zoo).read_text(encoding="utf-8"))[name])
            for k in ("group", "display", "selected_from"):
                patch.pop(k, None)
            cfg = deep_update(base, patch)
            cfg["name"], cfg["dataset"] = name, dataset
            cfg["train"]["epochs"] = 3
            set_seed(0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model, info = train_model(cfg, npz, dims, conditions, device, 0)
            rows.append({
                "corpus": DATASETS[dataset][1], "arm": label,
                "batch": cfg["train"]["batch_size"],
                "parameters": info["n_params"],
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20})
            print(rows[-1], flush=True)
            del model
    d = pd.DataFrame(rows)
    ref = d[d.arm == "Gated backbone"].set_index("corpus").peak_allocated_mb
    d["ratio_to_backbone"] = d.peak_allocated_mb / d.corpus.map(ref)
    write(d, "R1_minor_training_memory.csv")


if __name__ == "__main__":
    main()
