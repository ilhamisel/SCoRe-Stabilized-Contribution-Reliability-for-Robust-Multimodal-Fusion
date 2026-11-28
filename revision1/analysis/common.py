"""Shared helpers for the Revision 1 analyses (ANALYSIS_PLAN.md section 1)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "results" / "registry"
RUNS = ROOT / "results" / "revision1" / "runs"
OUT = ROOT / "Revision_1" / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = tuple(range(10))
EPS = 1e-3          # equality tolerance = the frozen rank_epsilon
MODS = ("text", "audio", "visual")

#: dataset key -> (name in the master table, name in the paper)
DATASETS = {"mosei": ("CMU-MOSEI", "CMU-MOSEI"),
            "chsims2": ("CH-SIMS-v2", "CH-SIMS v2.0")}

#: Where each arm's ten frozen runs live (performance numbers come from here).
FROZEN = {
    "mosei": {
        "M0": "results/stage3/runs/mosei/M0_mruf_recipe",
        "M1": "results/stage3/runs/mosei/M1_loo_ema_mse",
        "M2": "results/stage2/runs/mosei/D_B_loo",
        "M3": "results/stage3/runs/mosei/M3_loo_ema_kl_rank",
        "RADF": "results/revision/runs/mosei/radf_v2",
    },
    "chsims2": {
        "M0": "results/stage4/runs/chsims2/M0",
        "M1": "results/stage4/runs/chsims2/M1",
        "M2": "results/stage4/runs/chsims2/M2",
        "M3": "results/stage4/runs/chsims2/M3",
        "RADF": "results/stage4/runs/chsims2/radf_v2",
    },
}

#: Where the recorded Revision 1 runs live.
RECORDED = {
    "mosei": {"M0": "M0_mruf_recipe", "M1": "M1_loo_ema_mse", "M2": "M2_loo_ema_kl",
              "M3": "M3_loo_ema_kl_rank"},
    "chsims2": {"M0": "M0", "M1": "M1", "M2": "M2", "M3": "M3"},
}
for _d in RECORDED.values():
    for _a in ("R22_kl_sum", "R22_mse_softmax", "R24_M2_no_rel", "R24_M3_no_rel"):
        _d[_a] = _a


#: The manuscript's M2 row on CMU-MOSEI (0.6568) takes seeds 0-4 from the stage 3
#: runs and seeds 5-9 from stage 2; the stage 2 seeds 0-4 predate them.
M2_MOSEI_STAGE3 = "results/stage3/runs/mosei/M2_loo_ema_kl"


def frozen_dir(dataset: str, arm: str, seed: int) -> Path:
    if dataset == "mosei" and arm == "M2" and seed < 5:
        return ROOT / M2_MOSEI_STAGE3 / f"seed{seed}"
    return ROOT / FROZEN[dataset][arm] / f"seed{seed}"


def recorded_dir(dataset: str, arm: str, seed: int) -> Path:
    return RUNS / dataset / RECORDED[dataset][arm] / f"seed{seed}"


def run_dir(dataset: str, arm: str, seed: int) -> Path:
    """Frozen tree when the arm has one, the Revision 1 tree otherwise."""
    if arm in FROZEN[dataset]:
        return frozen_dir(dataset, arm, seed)
    return recorded_dir(dataset, arm, seed)


def protocol_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The 58 perturbed conditions, selected by name; stops if the count is off."""
    c = df.condition.astype(str)
    keep = c.str.startswith(("corrupt::", "missing::", "mixed::"))
    out = df[keep]
    n = out.condition.nunique()
    if n != 58:
        raise SystemExit(f"expected 58 perturbed conditions, found {n}")
    return out


def load_metrics(dataset: str, arm: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(run_dir(dataset, arm, seed) / "metrics.csv")


def avg_all(dataset: str, arm: str, seed: int, metric: str = "MAE") -> float:
    return float(protocol_rows(load_metrics(dataset, arm, seed))[metric].mean())


def paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired t-test of A - B over seeds, two-sided, with 95% CI and d_z."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    t = d.mean() / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), n - 1) if se > 0 else np.nan
    h = stats.t.ppf(0.975, n - 1) * se
    return {"n": n, "mean_A": a.mean(), "mean_B": b.mean(), "diff": d.mean(),
            "ci_low": d.mean() - h, "ci_high": d.mean() + h,
            "d_z": d.mean() / sd if sd > 0 else np.nan, "t": t, "p": p,
            "n_positive": int((d > 0).sum())}


def one_sample(x: Sequence[float]) -> Dict[str, float]:
    return paired(x, np.zeros(len(x)))


def mean_ci(x: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "sd": np.nan}
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean": x.mean(), "ci_low": x.mean() - h,
            "ci_high": x.mean() + h, "sd": x.std(ddof=1)}


def holm(p: Iterable[float]) -> List[float]:
    p = np.asarray(list(p), dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def add_holm(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Holm within each family named by the ``by`` columns."""
    df = df.copy()
    df["p_holm"] = np.nan
    for _, idx in df.groupby(list(by)).groups.items():
        sub = df.loc[idx]
        ok = sub.p.notna()
        df.loc[sub.index[ok], "p_holm"] = holm(sub.p[ok])
    return df


def write(df: pd.DataFrame, name: str) -> Path:
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)}  ({len(df)} rows)")
    return path
