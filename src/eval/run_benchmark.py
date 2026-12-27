#!/usr/bin/env python3
"""
Unified Benchmark Runner for Exp 2 (Main), Exp 3 (Ablations), and Exp 5 (Sensitivity).
Saves full reproducible snapshots under results/runs/<timestamp>_<suite>_<method>_seed<S>/.
"""
import os
import sys
import json
import time
import argparse
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import torch

# Ensure repo root is on path
sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.eval.docking_oracle import DualTargetVinaOracle
from src.models.optimizers import run_optimization

MAIN_METHODS = [
    "Random-Evo",
    "Graph-GA",
    "RL-Policy",
    "Raw-NSGA2",
    "MolSculptor-Base",
    "EVOSYNTH-Base",
    "ContraSelect",
]

ABLATION_METHODS = [
    "ContraSelect_noDebias",
    "ContraSelect_noContrastive",
    "ContraSelect_noLCB",
    "ContraSelect_noAL",
    "ContraSelect_noRxnOp",
]


def save_run_snapshot(out_root, suite, method, seed, cfg, res):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{suite}_{method}_seed{seed}"
    run_dir = os.path.join(out_root, run_id)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res["metrics"], f, indent=2)
    with open(os.path.join(run_dir, "trajectory.json"), "w", encoding="utf-8") as f:
        json.dump(res["trajectory"], f, indent=2)
    with open(os.path.join(run_dir, "surrogate_diag.json"), "w", encoding="utf-8") as f:
        json.dump(res["surrogate_diag"], f, indent=2)
    pd.DataFrame(res["molecules"]).to_csv(os.path.join(run_dir, "molecules.csv"), index=False)

    prov = {
        "run_id": run_id,
        "timestamp": ts,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": res["metrics"]["elapsed_sec"],
    }
    with open(os.path.join(run_dir, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    return run_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "main", "ablation", "sensitivity"], default="smoke")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 2026])
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=40)
    parser.add_argument("--exhaustiveness", type=int, default=6)
    parser.add_argument("--n_workers", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.80)
    parser.add_argument("--kappa", type=float, default=0.25)
    args = parser.parse_args()

    base = os.path.expanduser("~/rspk_opt")
    df_init = pd.read_csv(os.path.join(base, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    df_init = df_init.rename(columns={"RSPKDOCK": "e_on", "humanPKDOCK": "e_off"})
    pheno_ens = joblib.load(os.path.join(base, "results/exp1_diagnosis/phenotypic_rs_ensemble.joblib"))
    for m in pheno_ens:
        if hasattr(m, "n_jobs"):
            m.n_jobs = 1

    oracle = DualTargetVinaOracle(
        on_receptor=os.path.join(base, "dataset/rspk/rspk.pdbqt"),
        on_center=[30.4122219086, -4.90366665522, 12.7002222273],
        off_receptor=os.path.join(base, "dataset/humanpk/6ttf.pdbqt"),
        off_center=[31.7040000492, 64.6086658902, 102.128666348],
        box_size=[20.0, 20.0, 20.0],
        cache_db=os.path.join(base, "results/rspk_vina_cache.sqlite"),
        n_workers=args.n_workers,
        cpu_per_worker=1,
        vina_seed=2009,
        exhaustiveness=args.exhaustiveness,
    )
    oracle.start()

    runs_root = os.path.join(base, "results/runs")
    os.makedirs(runs_root, exist_ok=True)

    if args.suite == "smoke":
        jobs = [("Raw-NSGA2", 42, args.alpha, args.kappa),
                ("MolSculptor-Base", 42, args.alpha, args.kappa),
                ("ContraSelect", 42, args.alpha, args.kappa)]
    elif args.suite == "main":
        jobs = [(m, s, args.alpha, args.kappa) for s in args.seeds for m in MAIN_METHODS]
    elif args.suite == "ablation":
        jobs = [(m, s, args.alpha, args.kappa) for s in args.seeds for m in ABLATION_METHODS]
    elif args.suite == "sensitivity":
        jobs = []
        for s in args.seeds[:3]:
            for k in [0.0, 0.25, 0.5, 1.0, 1.5]:
                jobs.append((f"ContraSelect_k{k}", s, args.alpha, k))
            for a in [0.5, 0.75, 1.0]:
                jobs.append((f"ContraSelect_a{a}", s, a, args.kappa))

    sum_dir = os.path.join(base, "results/summary")
    os.makedirs(sum_dir, exist_ok=True)
    sum_csv = os.path.join(sum_dir, f"{args.suite}_runs.csv")
    summary_rows = []
    done_keys = set()
    if args.suite != "smoke" and os.path.exists(sum_csv):
        df_prev = pd.read_csv(sum_csv)
        summary_rows = df_prev.to_dict("records")
        done_keys = {(r["method"], int(r["seed"])) for r in summary_rows}
        print(f"Resuming suite '{args.suite}': {len(done_keys)} completed runs will be skipped.", flush=True)

    for method_tag, seed, alpha_val, kappa_val in jobs:
        if (method_tag, int(seed)) in done_keys:
            print(f">>> [SKIP] {method_tag} seed={seed} already completed.", flush=True)
            continue
        core_method = "ContraSelect" if method_tag.startswith("ContraSelect_k") or method_tag.startswith("ContraSelect_a") else method_tag
        print(f"\n>>> [{args.suite}] Running {method_tag} | seed={seed} | budget={args.budget} | ex={args.exhaustiveness}", flush=True)
        res = run_optimization(
            method=core_method,
            oracle=oracle,
            init_df=df_init,
            pheno_ensemble=pheno_ens,
            seed=seed,
            budget=args.budget,
            batch_size=args.batch_size,
            alpha=alpha_val,
            kappa=kappa_val,
        )
        cfg = {
            "suite": args.suite, "method": method_tag, "core_method": core_method,
            "seed": seed, "budget": args.budget, "batch_size": args.batch_size,
            "exhaustiveness": args.exhaustiveness, "alpha": alpha_val, "kappa": kappa_val,
        }
        run_id = save_run_snapshot(runs_root, args.suite, method_tag, seed, cfg, res)
        m = res["metrics"]
        m["run_id"] = run_id
        m["method"] = method_tag
        summary_rows.append(m)
        pd.DataFrame(summary_rows).to_csv(sum_csv, index=False)
        print(
            f"    DONE {method_tag} (seed={seed}) in {m['elapsed_sec']:.1f}s | "
            f"Top25 dE={m['top25_delta_e']:+.3f} | LE_a={m['top25_le_alpha']:.3f} | "
            f"HV={m['hypervolume_3d']:.4f} | Hits={m['n_strict_hits']} | "
            f"Pheno={m['top25_pheno_rs']:.1f} | MW={m['top25_mw']:.1f} | QualRate={100*m['qualified_rate']:.1f}%",
            flush=True,
        )

    oracle.close()
    print(f"\n=== Suite '{args.suite}' finished: {len(summary_rows)} runs saved. ===", flush=True)


if __name__ == "__main__":
    main()
