#!/usr/bin/env python3
"""
Automated Statistical Aggregation & Hypothesis Testing Script (Phase 2.4).
Reads raw run snapshots from results/runs/*/metrics.json and outputs:
  results/summary/main_stats.json (Mean, SD, 95% Bootstrap CI, exact Welch t-test &
  Mann-Whitney U p-values, Holm-Bonferroni adjusted q-values, Cohen's d, Cliff's delta).
"""
import os
import json
import glob
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu


def bootstrap_ci(vals, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        return [float(arr[0]), float(arr[0])]
    means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(1, na + nb - 2))
    return float((a.mean() - b.mean()) / (pooled + 1e-12))


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum(x > y for x in a for y in b)
    lt = sum(x < y for x in a for y in b)
    return float((gt - lt) / (len(a) * len(b)))


def holm_bonferroni(pvals_dict):
    items = sorted(pvals_dict.items(), key=lambda x: x[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def summarize_suite(df, ref_method="ContraSelect", metrics=None):
    if metrics is None:
        metrics = [
            "top25_delta_e", "top25_le_alpha", "top25_le1", "hypervolume_3d",
            "n_strict_hits", "top25_pheno_rs", "top25_e_on", "top25_e_off",
            "top25_mw", "top25_sa", "top25_qed", "top25_diversity", "qualified_rate"
        ]
    methods = sorted(df["method"].unique())
    out = {"methods": {}, "comparisons_vs_" + ref_method: {}}

    for m in methods:
        sub = df[df["method"] == m]
        out["methods"][m] = {"n_seeds": int(len(sub))}
        for met in metrics:
            vals = sub[met].values
            out["methods"][m][met] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                "ci95": bootstrap_ci(vals),
            }

    if ref_method in methods:
        ref_df = df[df["method"] == ref_method]
        others = [m for m in methods if m != ref_method]
        for met in metrics:
            p_welch = {}
            p_mwu = {}
            details = {}
            ref_v = ref_df[met].values
            for m in others:
                oth_v = df[df["method"] == m][met].values
                _, pw = ttest_ind(ref_v, oth_v, equal_var=False)
                _, pm = mannwhitneyu(ref_v, oth_v, alternative="two-sided")
                p_welch[m] = float(pw) if not np.isnan(pw) else 1.0
                p_mwu[m] = float(pm)
                details[m] = {
                    "diff_mean": float(ref_v.mean() - oth_v.mean()),
                    "welch_p": p_welch[m],
                    "mwu_p": p_mwu[m],
                    "cohens_d": cohens_d(ref_v, oth_v),
                    "cliffs_delta": cliffs_delta(ref_v, oth_v),
                }
            q_welch = holm_bonferroni(p_welch)
            q_mwu = holm_bonferroni(p_mwu)
            for m in others:
                details[m]["welch_q_holm"] = q_welch[m]
                details[m]["mwu_q_holm"] = q_mwu[m]
            out["comparisons_vs_" + ref_method][met] = details
    return out


def main():
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sum_dir = os.path.join(base, "results/summary")
    os.makedirs(sum_dir, exist_ok=True)
    result = {}

    for name, fname in [
        ("main", "main_runs.csv"),
        ("ablation", "ablation_runs.csv"),
        ("sensitivity", "sensitivity_runs.csv"),
    ]:
        p = os.path.join(sum_dir, fname)
        if os.path.exists(p):
            df = pd.read_csv(p)
            if name == "ablation" and os.path.exists(os.path.join(sum_dir, "main_runs.csv")):
                df_m = pd.read_csv(os.path.join(sum_dir, "main_runs.csv"))
                df = pd.concat([df_m[df_m["method"] == "ContraSelect"], df], ignore_index=True)
            result[name] = summarize_suite(df, ref_method="ContraSelect")

    ext_p = os.path.join(base, "results/exp6_external/exp6_bike_mpsk1_runs.csv")
    if os.path.exists(ext_p):
        df_ext = pd.read_csv(ext_p)
        result["external_bike_mpsk1"] = summarize_suite(df_ext, ref_method="ContraSelect")

    out_p = os.path.join(sum_dir, "main_stats.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved aggregated statistics to {out_p}")


if __name__ == "__main__":
    main()
