"""R2.3 and R1.2: ties, rank flips on a common subset, agreement with a reference.

Reads the per-sample records the Revision 1 runs wrote:

    tracked.npz   512 training samples, every epoch, under the run's augmentation
    replay.npz    validation split, eight fixed conditions, every epoch

Definitions are those of Revision_1/ANALYSIS_PLAN.md sections 6 and 9.

    python Revision_1/analysis/stability_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (DATASETS, EPS, SEEDS, add_holm, mean_ci, paired,  # noqa: E402
                    recorded_dir, write)

REPLAY = ("clean", "missing__text", "missing__audio", "missing__visual",
          "corrupt__text__embedding_noise__0.4",
          "corrupt__audio__gaussian_noise__0.4",
          "corrupt__visual__feature_noise__0.4", "mixed__all_corrupt__0.4")
MOD_INDEX = {"text": 0, "audio": 1, "visual": 2}


# --------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------- #
def top_margin(cplus: np.ndarray, avail: np.ndarray):
    """Largest minus second-largest clamped contribution among the available."""
    v = np.where(avail > 0.5, cplus, -np.inf)
    s = np.sort(v, axis=-1)
    with np.errstate(invalid="ignore"):
        margin = s[..., -1] - s[..., -2]
    return margin, (avail > 0.5).sum(-1)


def sum_target(signed: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Eq. (9), as the training code computes it."""
    d = np.clip(signed, 0.0, None) * avail
    ssum = d.sum(-1, keepdims=True)
    unif = avail / np.clip(avail.sum(-1, keepdims=True), 1.0, None)
    return np.where(np.abs(ssum) < 1e-8, unif, d / np.clip(ssum, 1e-8, None))


def replay_avail(tag: str, n: int) -> np.ndarray:
    a = np.ones((n, 3), dtype=np.float32)
    if tag.startswith("missing__"):
        for m in tag.split("__", 1)[1].split("-"):
            a[:, MOD_INDEX[m]] = 0.0
    return a


def epoch_mean(values, masks):
    """Mean over epochs of the per-epoch rate inside ``mask`` (paper's rule)."""
    out = [v[m].mean() for v, m in zip(values, masks) if m.any()]
    return float(np.mean(out)) if out else np.nan


# --------------------------------------------------------------------------- #
# R2.3
# --------------------------------------------------------------------------- #
def r23_seed(dataset: str, seed: int, eps: float) -> dict:
    arms = {}
    for arm in ("M0", "M1"):
        run = recorded_dir(dataset, arm, seed)
        z = np.load(run / "tracked.npz")
        hist = json.loads((run / "info.json").read_text())["target_history"]
        cplus = np.clip(z["signed"], 0.0, None)
        margin, n_av = top_margin(cplus, z["avail"])
        arms[arm] = {"target": z["target"], "avail": z["avail"], "n_av": n_av,
                     "margin": margin, "cplus": cplus, "hist": hist}
    E = min(len(arms["M0"]["target"]), len(arms["M1"]["target"]))
    # the two arms see the same augmentation: the pairing rests on this
    assert np.array_equal(arms["M0"]["avail"][:E], arms["M1"]["avail"][:E])

    row = {"dataset": dataset, "seed": seed, "eps": eps, "common_epochs": E}
    for arm, a in arms.items():
        has = a["n_av"] >= 1
        allzero = has & (np.where(a["avail"] > 0.5, a["cplus"], 0).max(-1) <= 0)
        multi = a["n_av"] >= 2
        tie = multi & (a["margin"] <= eps)
        row[f"{arm}_freq_all_clamped"] = allzero.mean()
        row[f"{arm}_freq_top_tie"] = tie.mean()
        row[f"{arm}_freq_top_tie_given_multi"] = tie[multi].mean()
        row[f"{arm}_freq_single_modality"] = (a["n_av"] == 1).mean()
        row[f"{arm}_freq_no_modality"] = (a["n_av"] == 0).mean()
        row[f"{arm}_epochs"] = len(a["target"])
        a["unique"] = multi & (a["margin"] > eps)
        a["flip"] = a["target"][1:].argmax(-1) != a["target"][:-1].argmax(-1)
        a["drift"] = np.abs(a["target"][1:] - a["target"][:-1]).mean(-1)

    # measure 1: the paper's definition, each arm over its own epochs
    for arm, a in arms.items():
        row[f"{arm}_flip_paper"] = a["flip"].mean(-1).mean()
        row[f"{arm}_drift_paper"] = a["drift"].mean(-1).mean()
        logged = [h["target_rank_flip"] for h in a["hist"] if "target_rank_flip" in h]
        assert abs(np.mean(logged) - row[f"{arm}_flip_paper"]) < 1e-6, (arm, seed)

    # measures 2 and 3: transitions shared by both arms
    u0, u1 = arms["M0"]["unique"][:E], arms["M1"]["unique"][:E]
    common = u0[1:] & u0[:-1] & u1[1:] & u1[:-1]
    av = arms["M0"]["avail"][:E]
    same_set = (av[1:] == av[:-1]).all(-1)
    for tag, mask in (("common", common), ("common_sameset", common & same_set)):
        row[f"kept_{tag}"] = mask.mean()
        for arm, a in arms.items():
            row[f"{arm}_flip_{tag}"] = epoch_mean(a["flip"][:E - 1], mask)
            row[f"{arm}_drift_{tag}"] = epoch_mean(a["drift"][:E - 1], mask)

    # fixed replay, no augmentation
    for arm, key in (("M0", "c_student"), ("M1", "c_teacher")):
        z = np.load(recorded_dir(dataset, arm, seed) / "replay.npz")
        arms[arm]["replay"] = {t: z[f"{t}/{key}"][:E] for t in REPLAY}
    flips = {a: [] for a in arms}
    drifts = {a: [] for a in arms}
    flips_u = {a: [] for a in arms}
    kept = []
    for t in REPLAY:
        n = arms["M0"]["replay"][t].shape[1]
        avail = replay_avail(t, n)[None]
        tg, un = {}, {}
        for arm in arms:
            c = arms[arm]["replay"][t]
            tg[arm] = sum_target(c, avail)
            m, n_av = top_margin(np.clip(c, 0, None), np.broadcast_to(avail, c.shape))
            un[arm] = (n_av >= 2) & (m > eps)
        mask = un["M0"][1:] & un["M0"][:-1] & un["M1"][1:] & un["M1"][:-1]
        kept.append(mask.mean())
        for arm in arms:
            f = tg[arm][1:].argmax(-1) != tg[arm][:-1].argmax(-1)
            flips[arm].append(f.mean())
            drifts[arm].append(np.abs(tg[arm][1:] - tg[arm][:-1]).mean())
            flips_u[arm].append(epoch_mean(f, mask))
    row["kept_replay_common"] = float(np.mean(kept))
    for arm in arms:
        row[f"{arm}_flip_replay"] = float(np.mean(flips[arm]))
        row[f"{arm}_drift_replay"] = float(np.mean(drifts[arm]))
        row[f"{arm}_flip_replay_common"] = float(np.nanmean(flips_u[arm]))
    return row


def r23() -> None:
    rows = [r23_seed(d, s, eps) for d in DATASETS for s in SEEDS for eps in (EPS, 0.0)]
    per_seed = pd.DataFrame(rows)
    write(per_seed, "R2_3_per_seed.csv")

    tests, freq = [], []
    for (dataset, eps), g in per_seed.groupby(["dataset", "eps"]):
        corpus = DATASETS[dataset][1]
        for q in ("flip", "drift"):
            for tag in ("paper", "common", "common_sameset", "replay",
                        "replay_common"):
                if f"M0_{q}_{tag}" not in g:
                    continue
                kept = g.get(f"kept_{tag}", pd.Series([np.nan])).mean()
                if tag == "replay_common":
                    kept = g["kept_replay_common"].mean()
                tests.append({"corpus": corpus, "eps": eps, "quantity": q,
                              "measure": tag, "kept_fraction": kept,
                              "A": "student target (M0)", "B": "EMA teacher (M1)",
                              **paired(g[f"M0_{q}_{tag}"], g[f"M1_{q}_{tag}"])})
        for arm in ("M0", "M1"):
            for k in ("all_clamped", "top_tie", "top_tie_given_multi",
                      "single_modality", "no_modality"):
                freq.append({"corpus": corpus, "eps": eps, "arm": arm,
                             "event": k, **mean_ci(g[f"{arm}_freq_{k}"])})
    tests = pd.DataFrame(tests)
    tests["rel_change_pct"] = 100 * (tests.mean_B - tests.mean_A) / tests.mean_A
    main3 = tests.measure.isin(["paper", "common", "common_sameset"])
    tests = pd.concat([add_holm(tests[main3], ["corpus", "eps", "quantity"]),
                       tests[~main3]], ignore_index=True)
    write(tests, "R2_3_tests.csv")
    write(pd.DataFrame(freq), "R2_3_tie_frequency.csv")


# --------------------------------------------------------------------------- #
# R1.2
# --------------------------------------------------------------------------- #
PAIRS = ((0, 1), (0, 2), (1, 2))


def agreement(est: np.ndarray, ref: np.ndarray, avail: np.ndarray, clamp: bool):
    """est: (E, N, 3); ref, avail: (N, 3).  Returns three (E,) arrays."""
    if clamp:
        est_o, ref_o = np.clip(est, 0, None), np.clip(ref, 0, None)
    else:
        est_o, ref_o = est, ref
    ok_n, ok_d = np.zeros(len(est)), 0
    for a, b in PAIRS:
        rm = ref_o[:, a] - ref_o[:, b]
        valid = (avail[:, a] > 0.5) & (avail[:, b] > 0.5) & (np.abs(rm) > EPS)
        em = est_o[:, :, a] - est_o[:, :, b]
        ok_n += (np.sign(em[:, valid]) == np.sign(rm[valid])[None]).sum(-1)
        ok_d += valid.sum()
    margin, n_av = top_margin(ref_o, avail)
    uniq = (n_av >= 2) & (margin > EPS)
    r_top = np.where(avail > 0.5, ref_o, -np.inf).argmax(-1)
    e_top = np.where(avail[None] > 0.5, est_o, -np.inf).argmax(-1)
    top = (e_top[:, uniq] == r_top[uniq][None]).mean(-1)
    on = avail > 0.5
    mae = np.abs(np.clip(est, 0, None) - np.clip(ref, 0, None)[None])[:, on].mean(-1)
    return ok_n / max(ok_d, 1), top, mae


def r12() -> None:
    per_seed, curves = [], []
    for dataset in DATASETS:
        corpus = DATASETS[dataset][1]
        m3 = {s: np.load(recorded_dir(dataset, "M3", s) / "replay.npz") for s in SEEDS}
        best = {s: {t: m3[s][f"{t}/c_student"][int(m3[s]["best_epoch"])]
                    for t in REPLAY} for s in SEEDS}
        for seed in SEEDS:
            ref = {t: np.mean([best[o][t] for o in SEEDS if o != seed], axis=0)
                   for t in REPLAY}
            m0 = np.load(recorded_dir(dataset, "M0", seed) / "replay.npz")
            m1 = np.load(recorded_dir(dataset, "M1", seed) / "replay.npz")
            Ex = min(len(m0["clean/c_student"]), len(m1["clean/c_teacher"]))
            sources = {
                ("within-run", "student"): lambda t: m3[seed][f"{t}/c_student"],
                ("within-run", "teacher"): lambda t: m3[seed][f"{t}/c_teacher"],
                ("across arms", "student"): lambda t: m0[f"{t}/c_student"][:Ex],
                ("across arms", "teacher"): lambda t: m1[f"{t}/c_teacher"][:Ex],
            }
            for clamp in (False, True):
                for (comp, who), get in sources.items():
                    acc = []
                    for t in REPLAY:
                        est = get(t)
                        acc.append(agreement(est, ref[t],
                                             replay_avail(t, est.shape[1]), clamp))
                    pair, top, mae = (np.mean([a[i] for a in acc], axis=0)
                                      for i in range(3))
                    per_seed.append({
                        "dataset": dataset, "corpus": corpus, "seed": seed,
                        "comparison": comp, "source": who,
                        "ordering": "clamped" if clamp else "signed",
                        "pairwise_agreement": pair.mean(),
                        "top_agreement": top.mean(), "clamped_mae": mae.mean(),
                        "epochs": len(pair)})
                    for e in range(len(pair)):
                        curves.append({
                            "corpus": corpus, "seed": seed, "comparison": comp,
                            "source": who,
                            "ordering": "clamped" if clamp else "signed",
                            "epoch": e, "pairwise_agreement": pair[e],
                            "top_agreement": top[e], "clamped_mae": mae[e]})
    per_seed = pd.DataFrame(per_seed)
    write(per_seed, "R1_2_per_seed.csv")
    curves = pd.DataFrame(curves)
    write(curves.groupby(["corpus", "comparison", "source", "ordering", "epoch"])
          .agg(seeds=("seed", "nunique"),
               pairwise_agreement=("pairwise_agreement", "mean"),
               top_agreement=("top_agreement", "mean"),
               clamped_mae=("clamped_mae", "mean")).reset_index(),
          "R1_2_epoch_curves.csv")

    tests = []
    keys = ["corpus", "ordering", "comparison"]
    for (corpus, ordering, comp), g in per_seed.groupby(keys):
        t = g[g.source == "teacher"].set_index("seed")
        s = g[g.source == "student"].set_index("seed")
        for m in ("pairwise_agreement", "top_agreement", "clamped_mae"):
            tests.append({"corpus": corpus, "ordering": ordering,
                          "comparison": comp, "measure": m,
                          "A": "EMA teacher", "B": "student",
                          **paired(t[m].loc[list(SEEDS)], s[m].loc[list(SEEDS)])})
    write(add_holm(pd.DataFrame(tests), ["corpus", "ordering"]), "R1_2_tests.csv")


if __name__ == "__main__":
    which = sys.argv[1:] or ["r23", "r12"]
    if "r23" in which:
        r23()
    if "r12" in which:
        r12()
