"""R1.1a, R1.1b, R2.1, R2.4, and the counts R2.2, R3.2 and R3.4 ask for.

Reads results/revision1/posthoc/<dataset>/<arm>_seed<k>.npz, written by
posthoc_eval.py.  Definitions: Revision_1/ANALYSIS_PLAN.md sections 4, 5, 7, 8.

    python Revision_1/analysis/posthoc_analysis.py
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (DATASETS, EPS, MODS, ROOT, SEEDS, add_holm, mean_ci,  # noqa: E402
                    paired, recorded_dir, write)

POST = ROOT / "results" / "revision1" / "posthoc"
T_TARGET = 0.5      # Eq. (8)
T_REL = 0.5         # Eq. (18)
SEVS = (0.1, 0.2, 0.4, 0.6)


@lru_cache(maxsize=None)
def load(dataset: str, arm: str, seed: int):
    z = np.load(POST / dataset / f"{arm}_seed{seed}.npz")
    return {k: z[k] for k in z.files}


def cond_table(names) -> pd.DataFrame:
    rows = []
    for i, n in enumerate(names):
        p = str(n).split("::")
        fam = "clean" if p[0] == "clean" else p[0]
        sev = float(p[-1]) if fam in ("corrupt", "mixed") else np.nan
        mod = p[1] if fam in ("corrupt", "missing") else ""
        rows.append({"i": i, "name": str(n), "family": fam, "severity": sev,
                     "modality": mod})
    return pd.DataFrame(rows)


def masked_softmax(x, avail, temp):
    v = np.where(avail > 0.5, x / temp, -np.inf)
    v = v - v.max(-1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(-1, keepdims=True)


def sum_norm(cplus, avail):
    d = cplus * avail
    s = d.sum(-1, keepdims=True)
    unif = avail / np.clip(avail.sum(-1, keepdims=True), 1.0, None)
    return np.where(np.abs(s) < 1e-8, unif, d / np.clip(s, 1e-8, None))


def top_and_margin(v, avail):
    """argmax over the available entries and the gap to the runner-up."""
    w = np.where(avail > 0.5, v, -np.inf)
    s = np.sort(w, axis=-1)
    with np.errstate(invalid="ignore"):
        margin = s[..., -1] - s[..., -2]
    return w.argmax(-1), margin


def bcast(avail_c, like):
    """Per-condition availability (C, 3) -> (C, N, 3)."""
    return np.broadcast_to(avail_c[:, None, :], like.shape)


def summarise(per_seed: pd.DataFrame, keys, values) -> pd.DataFrame:
    rows = []
    for k, g in per_seed.groupby(keys, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        for v in values:
            rows.append({**dict(zip(keys, k)), "measure": v, **mean_ci(g[v])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# R1.1a  matching error between the gate and the teacher's target
# --------------------------------------------------------------------------- #
def r11a() -> None:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            m3 = load(dataset, "M3", seed)
            ct = cond_table(m3["conditions"])
            avail = bcast(m3["avail"], m3["gate"])
            cplus = np.clip(m3["c_teacher"], 0, None)
            q = masked_softmax(cplus, avail, T_TARGET)
            top_q, margin = top_and_margin(cplus, avail)
            multi = m3["avail"].sum(-1) >= 2          # per condition
            uniq = margin > EPS
            for arm in ("M3", "RADF"):
                g = load(dataset, arm, seed)["gate"]
                on = avail > 0.5
                with np.errstate(divide="ignore", invalid="ignore"):
                    kl = np.where(on & (q > 0),
                                  q * (np.log(np.clip(q, 1e-8, None))
                                       - np.log(np.clip(g, 1e-8, None))), 0.0).sum(-1)
                mad = (np.abs(q - g) * on).sum(-1) / on.sum(-1)
                top_g = np.where(on, g, -np.inf).argmax(-1)
                agree = top_g == top_q
                for _, c in ct[multi[ct.i.to_numpy()]].iterrows():
                    i = c.i
                    rows.append({
                        "dataset": dataset, "seed": seed, "arm": arm,
                        "condition": c["name"], "family": c.family,
                        "severity": c.severity,
                        "kl": kl[i].mean(), "abs_diff": mad[i].mean(),
                        "top_agreement": agree[i][uniq[i]].mean(),
                        "unique_top_fraction": uniq[i].mean()})
    d = pd.DataFrame(rows)
    d["corpus"] = d.dataset.map(lambda x: DATASETS[x][1])
    vals = ["kl", "abs_diff", "top_agreement", "unique_top_fraction"]
    overall = d.groupby(["corpus", "arm", "seed"])[vals].mean().reset_index()
    fam = d.groupby(["corpus", "arm", "family", "seed"])[vals].mean().reset_index()
    sev = (d[d.severity.notna()].groupby(["corpus", "arm", "severity", "seed"])[vals]
           .mean().reset_index())
    out = pd.concat([
        summarise(overall, ["corpus", "arm"], vals).assign(split="all 56 conditions"),
        summarise(fam, ["corpus", "arm", "family"], vals).assign(split="family"),
        summarise(sev, ["corpus", "arm", "severity"], vals).assign(split="severity"),
    ], ignore_index=True)
    write(out, "R1_1a_matching.csv")
    tests = []
    for corpus, g in overall.groupby("corpus"):
        a = g[g.arm == "M3"].set_index("seed")
        b = g[g.arm == "RADF"].set_index("seed")
        for v in vals[:3]:
            tests.append({"corpus": corpus, "measure": v, "A": "SCoRe",
                          "B": "Gated backbone", **paired(a[v], b[v])})
    t = pd.DataFrame(tests)
    t["family_all"] = "all"
    write(add_holm(t, ["family_all"]).drop(columns="family_all"),
          "R1_1a_tests.csv")


# --------------------------------------------------------------------------- #
# R1.1b  does the gate point at the damaged stream
# --------------------------------------------------------------------------- #
def r11b() -> None:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for arm in ("M3", "RADF", "M0"):
                z = load(dataset, arm, seed)
                ct = cond_table(z["conditions"])
                clean = int(ct[ct.family == "clean"].i.iloc[0])
                for _, c in ct[ct.family == "corrupt"].iterrows():
                    j = MODS.index(c.modality)
                    w_c, w_0 = z["gate"][c.i][:, j], z["gate"][clean][:, j]
                    y = np.r_[np.ones(len(w_c)), np.zeros(len(w_0))]
                    rows.append({
                        "dataset": dataset, "seed": seed, "arm": arm,
                        "condition": c["name"], "modality": c.modality,
                        "severity": c.severity,
                        "weight_drop_rate": (w_c < w_0).mean(),
                        "auroc_weight_drop": roc_auc_score(y, -np.r_[w_c, w_0]),
                        "lowest_weight_is_corrupted":
                            (z["gate"][c.i].argmin(-1) == j).mean()})
    d = pd.DataFrame(rows)
    d["corpus"] = d.dataset.map(lambda x: DATASETS[x][1])
    vals = ["weight_drop_rate", "auroc_weight_drop", "lowest_weight_is_corrupted"]
    overall = d.groupby(["corpus", "arm", "seed"])[vals].mean().reset_index()
    sev = d.groupby(["corpus", "arm", "severity", "seed"])[vals].mean().reset_index()
    mod = d.groupby(["corpus", "arm", "modality", "seed"])[vals].mean().reset_index()
    write(pd.concat([
        summarise(overall, ["corpus", "arm"], vals).assign(split="36 conditions"),
        summarise(sev, ["corpus", "arm", "severity"], vals).assign(split="severity"),
        summarise(mod, ["corpus", "arm", "modality"], vals).assign(split="modality"),
    ], ignore_index=True), "R1_1b_gate_decisions.csv")
    tests = []
    for corpus, g in overall.groupby("corpus"):
        a = g[g.arm == "M3"].set_index("seed")
        for other, label in (("RADF", "Gated backbone"), ("M0", "M0")):
            b = g[g.arm == other].set_index("seed")
            for v in vals:
                tests.append({"corpus": corpus, "measure": v, "A": "SCoRe",
                              "B": label, **paired(a[v], b[v])})
    write(add_holm(pd.DataFrame(tests), ["corpus"]), "R1_1b_tests.csv")


# --------------------------------------------------------------------------- #
# R2.1  does the teacher's pairwise order flip when the third stream changes
# --------------------------------------------------------------------------- #
def r21() -> None:
    rows, pre = [], []
    for dataset in DATASETS:
        for seed in SEEDS:
            z = load(dataset, "M3", seed)
            ct = cond_table(z["conditions"])
            clean = int(ct[ct.family == "clean"].i.iloc[0])
            n = z["gate"].shape[1]
            any_rev = {"clamped": np.zeros(n, bool), "signed": np.zeros(n, bool)}
            n_ctx = 0
            for third in MODS:
                a, b = [k for k in range(3) if k != MODS.index(third)]
                ctx = ct[((ct.family == "corrupt") & (ct.modality == third))
                         | ((ct.family == "missing") & (ct.modality == third))]
                assert len(ctx) == 13, len(ctx)
                l0 = z["logit"][clean][:, a] - z["logit"][clean][:, b]
                for _, c in ctx.iterrows():
                    n_ctx += 1
                    dl = np.abs((z["logit"][c.i][:, a] - z["logit"][c.i][:, b]) - l0)
                    pre.append({"dataset": dataset, "seed": seed,
                                "max_logit_ratio_change": dl.max(),
                                "frac_above_1e-5": (dl > 1e-5).mean()})
                    for kind in ("clamped", "signed"):
                        v0, v1 = z["c_teacher"][clean], z["c_teacher"][c.i]
                        if kind == "clamped":
                            v0, v1 = np.clip(v0, 0, None), np.clip(v1, 0, None)
                        m0, m1 = v0[:, a] - v0[:, b], v1[:, a] - v1[:, b]
                        valid = (np.abs(m0) > EPS) & (np.abs(m1) > EPS)
                        rev = valid & (np.sign(m0) != np.sign(m1))
                        any_rev[kind] |= rev
                        rows.append({
                            "dataset": dataset, "seed": seed, "contribution": kind,
                            "pair": f"{MODS[a]}-{MODS[b]}", "third": third,
                            "context": "missing" if c.family == "missing"
                            else f"severity {c.severity:g}",
                            "n": n, "valid": valid.sum(), "reversed": rev.sum(),
                            "median_margin_clean":
                                np.median(np.abs(m0[rev])) if rev.any() else np.nan,
                            "median_margin_context":
                                np.median(np.abs(m1[rev])) if rev.any() else np.nan})
            for kind in any_rev:
                rows.append({"dataset": dataset, "seed": seed, "contribution": kind,
                             "pair": "any", "third": "any",
                             "context": f"any of {n_ctx} comparisons", "n": n,
                             "valid": n, "reversed": any_rev[kind].sum(),
                             "median_margin_clean": np.nan,
                             "median_margin_context": np.nan})
    d = pd.DataFrame(rows)
    d["corpus"] = d.dataset.map(lambda x: DATASETS[x][1])
    main = d[d.pair != "any"]

    def rate(g):
        return pd.Series({"reversal_rate": g.reversed.sum() / max(g.valid.sum(), 1),
                          "valid_fraction": g.valid.sum() / g.n.sum(),
                          "median_margin_clean": g.median_margin_clean.median(),
                          "median_margin_context": g.median_margin_context.median()})

    vals = ["reversal_rate", "valid_fraction", "median_margin_clean",
            "median_margin_context"]
    parts = []
    for split, keys in (("all", []), ("pair", ["pair"]), ("context", ["context"])):
        ps = (main.groupby(["corpus", "contribution", "seed"] + keys)
              .apply(rate, include_groups=False).reset_index())
        parts.append(summarise(ps, ["corpus", "contribution"] + keys, vals)
                     .assign(split=split))
    anyr = d[d.pair == "any"].copy()
    anyr["reversal_rate"] = anyr.reversed / anyr.n
    parts.append(summarise(anyr, ["corpus", "contribution", "context"],
                           ["reversal_rate"]).assign(split="samples with >= 1"))
    write(pd.concat(parts, ignore_index=True), "R2_1_order_reversal.csv")
    p = pd.DataFrame(pre)
    p["corpus"] = p.dataset.map(lambda x: DATASETS[x][1])
    write(p.groupby("corpus").agg(
        max_logit_ratio_change=("max_logit_ratio_change", "max"),
        frac_above_1e_5=("frac_above_1e-5", "mean")).reset_index(),
        "R2_1_gate_invariance_check.csv")


# --------------------------------------------------------------------------- #
# R2.4  contribution target against competence target
# --------------------------------------------------------------------------- #
LEVELS = {"Eq. (13) level": ("R24_M2_no_rel", "RADF", "M2"),
          "full model": ("R24_M3_no_rel", "RADF", "M3")}
ROLE = ("contribution only", "competence only", "combination")


def r24() -> None:
    dis, beh = [], []
    for dataset in DATASETS:
        corpus = DATASETS[dataset][1]
        m3 = [load(dataset, "M3", s) for s in SEEDS]
        ct = cond_table(m3[0]["conditions"])
        avail_c = m3[0]["avail"]
        multi = avail_c.sum(-1) >= 2
        pert = (ct.family != "clean").to_numpy()

        def tops(c_signed, mod_err):
            av = bcast(avail_c, c_signed)
            tc, mc = top_and_margin(np.clip(c_signed, 0, None), av)
            te, me = top_and_margin(-mod_err, av)
            ok = (mc > EPS) & (me > EPS) & multi[:, None]
            return tc, te, ok

        # ---- how often the two targets disagree, per seed, own teacher
        for seed, z in zip(SEEDS, m3):
            tc, te, ok = tops(z["c_teacher"], z["mod_err"])
            diff = ok & (tc != te)
            for _, c in ct[multi[ct.i.to_numpy()]].iterrows():
                dis.append({"corpus": corpus, "seed": seed, "family": c.family,
                            "severity": c.severity, "condition": c["name"],
                            "disagree": diff[c.i].sum() / max(ok[c.i].sum(), 1),
                            "both_unique_fraction": ok[c.i].mean()})

        # ---- the common subsets
        ref_c = np.mean([z["c_teacher"] for z in m3], axis=0)
        ref_e = np.mean([z["mod_err"] for z in m3], axis=0)
        subsets = {"ten-seed reference": tops(ref_c, ref_e)}
        own = {s: tops(z["c_teacher"], z["mod_err"]) for s, z in zip(SEEDS, m3)}

        for level, arms in LEVELS.items():
            for role, arm in zip(ROLE, arms):
                for seed in SEEDS:
                    z = load(dataset, arm, seed)
                    av = bcast(avail_c, z["gate"])
                    top_g = np.where(av > 0.5, z["gate"], -np.inf).argmax(-1)
                    for definition, (tc, te, ok) in (
                            ("ten-seed reference", subsets["ten-seed reference"]),
                            ("own-seed M3", own[seed])):
                        for subset, mask in (("disagreement", ok & (tc != te)),
                                             ("agreement", ok & (tc == te)),
                                             ("all", np.broadcast_to(
                                                 multi[:, None], ok.shape))):
                            g = z["gate"][mask]
                            beh.append({
                                "corpus": corpus, "level": level, "role": role,
                                "arm": arm, "seed": seed,
                                "subset_definition": definition, "subset": subset,
                                "subset_fraction": mask.mean(),
                                "top_is_contribution": (top_g == tc)[mask].mean(),
                                "top_is_competence": (top_g == te)[mask].mean(),
                                "top_is_other": ((top_g != tc) & (top_g != te))[mask].mean(),
                                "weight_on_contribution_top":
                                    g[np.arange(len(g)), tc[mask]].mean(),
                                "weight_on_competence_top":
                                    g[np.arange(len(g)), te[mask]].mean(),
                                "mae": z["err"][mask].mean(),
                                "avg_all_58": z["err"][pert].mean()})
    d = pd.DataFrame(dis)
    vals = ["disagree", "both_unique_fraction"]
    overall = d.groupby(["corpus", "seed"])[vals].mean().reset_index()
    fam = d.groupby(["corpus", "family", "seed"])[vals].mean().reset_index()
    sev = d[d.severity.notna()].groupby(["corpus", "severity", "seed"])[vals].mean().reset_index()
    write(pd.concat([
        summarise(overall, ["corpus"], vals).assign(split="all 56 conditions"),
        summarise(fam, ["corpus", "family"], vals).assign(split="family"),
        summarise(sev, ["corpus", "severity"], vals).assign(split="severity"),
    ], ignore_index=True), "R2_4_target_disagreement.csv")

    b = pd.DataFrame(beh)
    write(b, "R2_4_per_seed.csv")
    vals = ["subset_fraction", "top_is_contribution", "top_is_competence",
            "top_is_other", "weight_on_contribution_top",
            "weight_on_competence_top", "mae", "avg_all_58"]
    keys = ["corpus", "level", "subset_definition", "subset", "role"]
    write(summarise(b, keys, vals), "R2_4_behaviour.csv")

    tests = []
    contrasts = (("combination", "contribution only"),
                 ("combination", "competence only"),
                 ("contribution only", "competence only"))
    main = b[(b.subset_definition == "ten-seed reference")]
    for (corpus, level), g in main.groupby(["corpus", "level"]):
        for A, B in contrasts:
            for measure, sub in (("mae on disagreement subset", "disagreement"),
                                 ("avg_all_58", "all")):
                col = "mae" if sub == "disagreement" else "avg_all_58"
                a = g[(g.role == A) & (g.subset == sub)].set_index("seed")[col]
                bb = g[(g.role == B) & (g.subset == sub)].set_index("seed")[col]
                tests.append({"corpus": corpus, "level": level, "measure": measure,
                              "A": A, "B": B, **paired(a.loc[list(SEEDS)],
                                                       bb.loc[list(SEEDS)])})
    write(add_holm(pd.DataFrame(tests), ["corpus", "level"]), "R2_4_tests.csv")


# --------------------------------------------------------------------------- #
# counts for R2.2 (secondary), R3.2 and R3.4
# --------------------------------------------------------------------------- #
CELLS = {"M1": ("MSE", "sum"), "R22_kl_sum": ("KL", "sum"),
         "R22_mse_softmax": ("MSE", "softmax"), "M2": ("KL", "softmax")}


def counts() -> None:
    r22, r32, r34 = [], [], []
    for dataset in DATASETS:
        corpus = DATASETS[dataset][1]
        for seed in SEEDS:
            # R2.2: what a zero-contribution modality is given
            for arm, (loss, norm) in CELLS.items():
                z = load(dataset, arm, seed)
                av = bcast(z["avail"], z["gate"])
                multi2 = (z["avail"].sum(-1) >= 2)[:, None]
                multi = multi2[:, :, None]
                cplus = np.clip(z["c_teacher"], 0, None)
                q = (sum_norm(cplus, av) if norm == "sum"
                     else masked_softmax(cplus, av, T_TARGET))
                zero = (av > 0.5) & (cplus <= 0) & multi
                with np.errstate(divide="ignore", invalid="ignore"):
                    ent = -np.where(q > 0, q * np.log(q), 0).sum(-1)
                r22.append({"corpus": corpus, "seed": seed, "matching": loss,
                            "normalisation": norm,
                            "zero_contribution_fraction":
                                zero.sum() / ((av > 0.5) & multi).sum(),
                            "target_weight_on_zero": q[zero].mean(),
                            "gate_weight_on_zero": z["gate"][zero].mean(),
                            "target_entropy":
                                ent[np.broadcast_to(multi2, ent.shape)].mean()})
            # R3.2: how much the clamp removes, from the frozen model's teacher
            z = load(dataset, "M3", seed)
            ct = cond_table(z["conditions"])
            av = bcast(z["avail"], z["gate"]) > 0.5
            neg = av & (z["c_teacher"] <= 0)
            strictly = av & (z["c_teacher"] < -EPS)
            for _, c in ct.iterrows():
                if z["avail"][c.i].sum() < 2:
                    continue
                r32.append({"corpus": corpus, "seed": seed, "family": c.family,
                            "severity": c.severity,
                            "any_clamped": neg[c.i].any(-1).mean(),
                            "all_clamped": (neg[c.i].sum(-1) == av[c.i].sum(-1)).mean(),
                            "any_harmful_beyond_eps": strictly[c.i].any(-1).mean(),
                            "gate_weight_on_clamped":
                                z["gate"][c.i][neg[c.i]].mean() if neg[c.i].any()
                                else np.nan})
            # R3.4: how many pairs the ranking term actually sees, training stream
            t = np.load(recorded_dir(dataset, "M3", seed) / "tracked.npz")
            a = t["avail"] > 0.5
            cp = np.clip(t["signed"], 0, None)
            kept = total = 0
            for i, j in ((0, 1), (0, 2), (1, 2)):
                both = a[..., i] & a[..., j]
                total += both.sum()
                kept += (both & (np.abs(cp[..., i] - cp[..., j]) > EPS)).sum()
            has = a.sum(-1) >= 2
            allz = has & (np.where(a, cp, 0).max(-1) <= 0)
            r34.append({"corpus": corpus, "seed": seed,
                        "pairs_in_ranking_set": kept / total,
                        "all_clamped_given_multi": allz.sum() / has.sum(),
                        "mean_clamped_contribution": cp[a].mean(),
                        "mean_top_margin": np.nanmean(
                            np.where(has, np.sort(np.where(a, cp, -np.inf), -1)[..., -1]
                                     - np.sort(np.where(a, cp, -np.inf), -1)[..., -2],
                                     np.nan))})
    d = pd.DataFrame(r22)
    write(summarise(d, ["corpus", "matching", "normalisation"],
                    ["zero_contribution_fraction", "target_weight_on_zero",
                     "gate_weight_on_zero", "target_entropy"]),
          "R2_2_zero_contribution_weight.csv")
    d = pd.DataFrame(r32)
    vals = ["any_clamped", "all_clamped", "any_harmful_beyond_eps",
            "gate_weight_on_clamped"]
    fam = d.groupby(["corpus", "family", "seed"])[vals].mean().reset_index()
    sev = d[d.severity.notna()].groupby(["corpus", "severity", "seed"])[vals].mean().reset_index()
    write(pd.concat([summarise(fam, ["corpus", "family"], vals).assign(split="family"),
                     summarise(sev, ["corpus", "severity"], vals).assign(split="severity")],
                    ignore_index=True), "R3_2_clamping.csv")
    write(summarise(pd.DataFrame(r34), ["corpus"],
                    ["pairs_in_ranking_set", "all_clamped_given_multi",
                     "mean_clamped_contribution", "mean_top_margin"]),
          "R3_4_ranking_pairs.csv")


if __name__ == "__main__":
    which = sys.argv[1:] or ["r11a", "r11b", "r21", "r24", "counts"]
    for name in which:
        {"r11a": r11a, "r11b": r11b, "r21": r21, "r24": r24, "counts": counts}[name]()
