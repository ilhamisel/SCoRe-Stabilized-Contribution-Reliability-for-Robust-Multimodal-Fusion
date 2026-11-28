"""R1.3b: the four arms on the GRU backbone (ANALYSIS_PLAN.md section 13.2).

Primary: target stability, M0 against M1, by the same code as R2.3 with the
arm folders pointed at the GRU runs.  Secondary: aggregate error contrasts.

    python Revision_1/analysis/gru_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import stability_analysis as S  # noqa: E402
from common import DATASETS, RUNS, SEEDS, add_holm, paired, protocol_rows, write  # noqa: E402

GRU = {"RADF": "G_radf", "M0": "G_M0", "M1": "G_M1", "M3": "G_M3"}
LABEL = {"RADF": "Gated backbone", "M0": "M0 (student target)",
         "M1": "M1 (EMA teacher)", "M3": "SCoRe"}


def avg_all(dataset: str, arm: str, seed: int, metric: str = "MAE") -> float:
    df = pd.read_csv(RUNS / dataset / GRU[arm] / f"seed{seed}" / "metrics.csv")
    return float(protocol_rows(df)[metric].mean())


def stability() -> None:
    """R2.3's measures on the GRU runs: only the folders differ."""
    saved = {d: dict(common.RECORDED[d]) for d in common.RECORDED}
    for d in common.RECORDED:
        for arm in ("M0", "M1", "M3"):
            common.RECORDED[d][arm] = GRU[arm]
    S.write = lambda df, name: write(df, "R1_3b_gru_" + name)
    try:
        S.r23()
    finally:
        S.write = write
        for d in saved:
            common.RECORDED[d].clear()
            common.RECORDED[d].update(saved[d])


def performance() -> None:
    rows, tests = [], []
    for dataset in DATASETS:
        corpus = DATASETS[dataset][1]
        val = {a: [avg_all(dataset, a, s) for s in SEEDS] for a in GRU}
        clean = {a: [float(pd.read_csv(RUNS / dataset / GRU[a] / f"seed{s}" /
                                       "metrics.csv").set_index("condition")
                           .MAE["clean"]) for s in SEEDS] for a in GRU}
        for a in GRU:
            rows.append({"corpus": corpus, "arm": LABEL[a],
                         "clean": sum(clean[a]) / 10,
                         "avg_all": sum(val[a]) / 10,
                         "sd": pd.Series(val[a]).std(ddof=1)})
        for A, B in (("RADF", "M3"), ("M0", "M3"), ("M0", "M1")):
            tests.append({"corpus": corpus, "backbone": "GRU", "measure": "avg_all",
                          "A": LABEL[A], "B": LABEL[B], **paired(val[A], val[B])})
    write(pd.DataFrame(rows), "R1_3b_gru_performance.csv")
    write(add_holm(pd.DataFrame(tests), ["corpus"]), "R1_3b_gru_tests.csv")


if __name__ == "__main__":
    performance()
    stability()
