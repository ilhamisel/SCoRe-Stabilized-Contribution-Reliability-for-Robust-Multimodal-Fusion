"""R2.2: matching loss x target normalisation, from each run's metrics.csv.

Also checks that every recorded re-run of an existing arm reproduces the frozen
run it repeats, which is what licenses reading diagnostics off the re-runs.

    python Revision_1/analysis/arm_contrasts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (DATASETS, FROZEN, RECORDED, SEEDS, add_holm, frozen_dir,  # noqa: E402
                    load_metrics, mean_ci, paired, protocol_rows, recorded_dir,
                    write)


def reproduction() -> None:
    rows = []
    for dataset in DATASETS:
        for arm in RECORDED[dataset]:
            if arm not in FROZEN[dataset]:
                continue
            for seed in SEEDS:
                rec = recorded_dir(dataset, arm, seed) / "metrics.csv"
                if not rec.exists():
                    rows.append({"dataset": dataset, "arm": arm, "seed": seed,
                                 "status": "missing"})
                    continue
                a = pd.read_csv(frozen_dir(dataset, arm, seed) / "metrics.csv")
                b = pd.read_csv(rec)
                assert list(a.condition) == list(b.condition)
                diff = float((a.MAE - b.MAE).abs().max())
                rows.append({"dataset": dataset, "arm": arm, "seed": seed,
                             "max_abs_mae_diff": diff,
                             "status": "identical" if diff < 5e-5 else "DIFFERS"})
    d = pd.DataFrame(rows)
    write(d, "reproduction_check.csv")
    print(d.groupby(["dataset", "arm"]).status.value_counts().to_string())


def per_seed(dataset: str, arm: str) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        m = load_metrics(dataset, arm, seed)
        p = protocol_rows(m)
        row = {"seed": seed, "avg_all": p.MAE.mean(),
               "clean": float(m[m.condition == "clean"].MAE.iloc[0])}
        for fam in ("corrupt", "mixed", "missing"):
            row[fam] = p[p.family == fam].MAE.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("seed")


CELLS = {("MSE", "sum"): "M1", ("KL", "sum"): "R22_kl_sum",
         ("MSE", "softmax"): "R22_mse_softmax", ("KL", "softmax"): "M2"}
MEASURES = ("avg_all", "clean", "corrupt", "mixed", "missing")


def r22() -> None:
    cells, tests = [], []
    for dataset in DATASETS:
        corpus = DATASETS[dataset][1]
        v = {k: per_seed(dataset, arm) for k, arm in CELLS.items()}
        for (loss, norm), df in v.items():
            for m in MEASURES:
                cells.append({"corpus": corpus, "matching": loss,
                              "normalisation": norm, "measure": m,
                              **mean_ci(df[m])})
        for m in MEASURES:
            c = {k: df[m] for k, df in v.items()}
            contrasts = {
                "KL - MSE under sum": (c["KL", "sum"], c["MSE", "sum"]),
                "KL - MSE under softmax": (c["KL", "softmax"], c["MSE", "softmax"]),
                "softmax - sum under MSE": (c["MSE", "softmax"], c["MSE", "sum"]),
                "softmax - sum under KL": (c["KL", "softmax"], c["KL", "sum"]),
                "interaction": (c["KL", "softmax"] - c["MSE", "softmax"],
                                c["KL", "sum"] - c["MSE", "sum"]),
            }
            for name, (a, b) in contrasts.items():
                tests.append({"corpus": corpus, "measure": m, "contrast": name,
                              **paired(a, b)})
    write(pd.DataFrame(cells), "R2_2_cells.csv")
    write(add_holm(pd.DataFrame(tests), ["corpus", "measure"]), "R2_2_tests.csv")


if __name__ == "__main__":
    reproduction()
    r22()
