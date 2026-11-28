"""R3.3: the tuned and the re-evaluated MRUF runs (ANALYSIS_PLAN.md 13.1).

    python Revision_1/analysis/mruf_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (ROOT, RUNS, SEEDS, add_holm, load_metrics, paired,  # noqa: E402
                    protocol_rows, write)

OLD = ROOT / "results/stage7/runs/mosei/MRUF_matched_availability"
ARMS = {"MRUF tuned, best epoch": RUNS / "mosei" / "MRUF_tuned_best",
        "MRUF tuned, last epoch": RUNS / "mosei" / "MRUF_tuned_last",
        "MRUF default, best epoch": RUNS / "mosei" / "MRUF_default_best",
        "MRUF default, last epoch": RUNS / "mosei" / "MRUF_default_last",
        "MRUF default, last epoch (as submitted)": OLD}
FAMILIES = ("corrupt", "mixed", "missing")


def table(arm: str, seed: int) -> pd.DataFrame | None:
    if arm == "SCoRe":
        return load_metrics("mosei", "M3", seed)
    f = ARMS[arm] / f"seed{seed}" / "metrics.csv"
    return pd.read_csv(f) if f.exists() else None


def summary(df: pd.DataFrame) -> dict:
    p = protocol_rows(df)
    fam = p.condition.str.split("::").str[0]
    out = {"clean": float(df.loc[df.condition == "clean", "MAE"].iloc[0]),
           "avg_all": float(p.MAE.mean())}
    for f in FAMILIES:
        out[f] = float(p.MAE[fam == f].mean())
    for m in ("Corr", "Acc7", "Acc2", "F1", "Acc2_non0", "F1_non0"):
        if m in p:
            out[f"{m}_58"] = float(p[m].mean())
    return out


def main() -> None:
    arms = ["SCoRe", *ARMS]
    per = []
    for arm in arms:
        for s in SEEDS:
            df = table(arm, s)
            if df is not None:
                per.append({"arm": arm, "seed": s, **summary(df)})
    per = pd.DataFrame(per)
    write(per, "R3_3_mruf_per_seed.csv")
    num = [c for c in per.columns if c not in ("arm", "seed")]
    means = per.groupby("arm", sort=False)[num].mean()
    means.insert(0, "seeds", per.groupby("arm", sort=False).seed.count())
    means.insert(2, "sd_avg_all", per.groupby("arm", sort=False).avg_all.std(ddof=1))
    write(means.reset_index(), "R3_3_mruf_means.csv")

    wide = per.pivot(index="seed", columns="arm", values="avg_all")
    family = [("MRUF tuned, best epoch", "SCoRe", "primary"),
              ("MRUF default, best epoch", "SCoRe", "secondary"),
              ("MRUF tuned, best epoch", "MRUF tuned, last epoch", "secondary"),
              ("MRUF tuned, best epoch", "MRUF default, best epoch", "secondary")]
    extra = [("MRUF default, best epoch", "MRUF default, last epoch", "descriptive"),
             ("MRUF default, last epoch (as submitted)", "SCoRe", "as submitted"),
             ("MRUF default, last epoch", "MRUF default, last epoch (as submitted)",
              "reproduction")]
    rows = []
    for A, B, role in family + extra:
        if A not in wide or B not in wide:
            continue
        both = wide[[A, B]].dropna()
        if len(both) < 3:
            continue
        rows.append({"role": role, "A": A, "B": B, **paired(both[A], both[B])})
    t = pd.DataFrame(rows)
    fam = t.role.isin(["primary", "secondary"])
    t["family"] = np.where(fam, "R3.3", "outside")
    t = add_holm(t, ["family"])
    t.loc[~fam, "p_holm"] = np.nan
    write(t, "R3_3_mruf_tests.csv")

    # Does re-running the default reproduce the submitted last-epoch numbers?
    rep = []
    for s in SEEDS:
        new, old = table("MRUF default, last epoch", s), \
            table("MRUF default, last epoch (as submitted)", s)
        if new is None or old is None:
            continue
        a = new.set_index("condition").MAE
        b = old.set_index("condition").MAE
        rep.append({"seed": s, "max_abs_mae_diff": float((a - b[a.index]).abs().max()),
                    "avg_all_new": summary(new)["avg_all"],
                    "avg_all_submitted": summary(old)["avg_all"]})
    if rep:
        write(pd.DataFrame(rep), "R3_3_mruf_reproduction.csv")

    pd.set_option("display.width", 220)
    print(means.round(4).to_string())
    print(t.drop(columns=["t", "family"]).round(4).to_string())


if __name__ == "__main__":
    main()
