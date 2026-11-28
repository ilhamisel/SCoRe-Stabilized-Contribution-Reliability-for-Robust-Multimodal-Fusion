"""Tables that come from the existing registry, no training.

R1.3a  paired tests against the gated backbone
R1.4   the wider metric set over the 58 perturbed conditions
R1.1c  performance by corruption severity

    python Revision_1/analysis/registry_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import DATASETS, REG, add_holm, one_sample, paired, write  # noqa: E402
from experiments.umcb_leaderboard import ALIAS, PREFER  # noqa: E402

METRICS = ["MAE", "Corr", "Acc2_non0", "F1_non0", "Acc2_has0", "F1_has0", "Acc7"]
SEVERITIES = (0.1, 0.2, 0.4, 0.6)

#: Paper name of each row of the main comparison, in the order of Table 4.
ROWS = {
    "mosei": ["M3", "RADF", "M4", "R2", "M2", "M1", "M0", "MRUF-core", "QMF",
              "TMDC", "MRUF (matched, avail.)", "EBMC"],
    "chsims2": ["M3", "RADF", "M4", "R2", "M2", "M1", "M0", "MRUF-core", "QMF"],
}
LABEL = {"M3": "SCoRe", "RADF": "Gated backbone",
         "M4": "Exact Shapley + EMA + KL matching",
         "R2": "Exact Shapley + EMA + KL + ranking",
         "M2": "LOO + EMA + KL matching", "M1": "LOO + EMA + MSE matching",
         "M0": "MRUF-style LOO + MSE (shared backbone)",
         "MRUF-core": "MRUF (reimplemented)", "QMF": "QMF", "TMDC": "TMDC",
         "MRUF (matched, avail.)": "MRUF (official code)", "EBMC": "EBMC"}


def load(dataset: str) -> pd.DataFrame:
    name = DATASETS[dataset][0]
    d = pd.read_csv(REG / "ALL_RESULTS_MASTER.csv", low_memory=False)
    d = d[(d.dataset == name) & d.metric.isin(METRICS)].copy()
    d["paper"] = d.method.map(ALIAS)
    d = d[d.paper.isin(ROWS[dataset])]
    c = d.condition.astype(str)
    d = d[c.str.startswith(("corrupt::", "missing::", "mixed::"))]
    # one directory per (paper method, seed), by the leaderboard's own rule
    keep = []
    for (_, _), g in d.groupby(["paper", "seed"]):
        if g.method.nunique() > 1:
            for p in PREFER:
                if p in set(g.method):
                    g = g[g.method == p]
                    break
            else:
                g = g[g.method == sorted(g.method)[0]]
        keep.append(g)
    return pd.concat(keep, ignore_index=True)


def main() -> None:
    wide, sev_rows, sev_tests, r13 = [], [], [], []
    for dataset in DATASETS:
        d = load(dataset)
        corpus = DATASETS[dataset][1]

        # ---- coverage check: every row on the same 58 conditions, by name
        ref = set(d[d.paper == "M3"].condition.unique())
        assert len(ref) == 58, len(ref)
        for paper, g in d.groupby("paper"):
            for metric, gm in g.groupby("metric"):
                got = set(gm.condition.unique())
                if got != ref:
                    print(f"  ! {dataset} {paper} {metric}: {len(got)} conditions, "
                          f"missing {sorted(ref - got)[:3]}")

        # ---- R1.4
        per_seed = (d.groupby(["paper", "seed", "metric"]).value.mean()
                    .unstack("metric").reset_index())
        for paper in ROWS[dataset]:
            g = per_seed[per_seed.paper == paper]
            row = {"corpus": corpus, "method": LABEL[paper], "seeds": len(g)}
            for m in METRICS:
                if m in g:
                    row[m] = g[m].mean()
                    row[f"{m}_sd"] = g[m].std(ddof=1)
            wide.append(row)

        # ---- R1.3a
        mae = per_seed.pivot(index="seed", columns="paper", values="MAE")
        for other in ("RADF", "M0", "MRUF-core"):
            both = mae[[other, "M3"]].dropna()
            r13.append({"corpus": corpus, "A": LABEL[other], "B": "SCoRe",
                        **paired(both[other], both["M3"])})

        # ---- R1.1c
        s = d[(d.metric == "MAE") & d.severity.isin(SEVERITIES)]
        assert s.condition.nunique() == 52, s.condition.nunique()
        ps = s.groupby(["paper", "seed", "severity"]).value.mean().reset_index()
        for paper in ROWS[dataset]:
            for sev in SEVERITIES:
                g = ps[(ps.paper == paper) & (ps.severity == sev)]
                sev_rows.append({"corpus": corpus, "method": LABEL[paper],
                                 "severity": sev, "seeds": len(g),
                                 "MAE": g.value.mean(), "sd": g.value.std(ddof=1)})
        piv = ps.pivot_table(index=["seed", "severity"], columns="paper",
                             values="value").reset_index()
        slopes = []
        for sev in SEVERITIES:
            g = piv[piv.severity == sev]
            sev_tests.append({"corpus": corpus, "quantity": f"severity {sev}",
                              "A": "Gated backbone", "B": "SCoRe",
                              **paired(g["RADF"], g["M3"])})
        for seed, g in piv.groupby("seed"):
            diff = (g["RADF"] - g["M3"]).to_numpy()
            slopes.append(np.polyfit(g.severity.to_numpy(), diff, 1)[0])
        sev_tests.append({"corpus": corpus, "quantity": "slope of difference",
                          "A": "Gated backbone", "B": "SCoRe",
                          **one_sample(slopes)})

    write(pd.DataFrame(wide), "R1_4_metrics.csv")
    write(pd.DataFrame(r13), "R1_3a_backbone_tests.csv")
    write(pd.DataFrame(sev_rows), "R1_1c_severity.csv")
    write(pd.DataFrame(sev_tests), "R1_1c_severity_tests.csv")


if __name__ == "__main__":
    main()
