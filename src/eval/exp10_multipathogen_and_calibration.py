#!/usr/bin/env python3
"""
Exp 10: Broad-Spectrum Multi-Pathogen Antifungal Activity Modeling (BC_50 & FG_50)
        + Prospective Surrogate Epistemic Calibration & Active-Learning Diagnostics.

Part A: Train 5-fold Murcko-scaffold GroupKFold phenotypic calibration ensembles on
        the untapped 287 wet-lab Botrytis cinerea (BC_50) and Fusarium graminearum (FG_50)
        bioassay measurements in dataset/结构活性对应关系.xlsx, and evaluate broad-spectrum
        antifungal activity of Lead YZKC22, CS-1..CS-6, and all 7 benchmark methods.
Part B: Aggregate generation-wise prospective surrogate Spearman rho & MAE across all 5
        ContraSelect main runs (surrogate_diag.json), and compute held-out scaffold-CV
        epistemic uncertainty calibration (predicted sigma_dE vs realized |err| bins +
        error-uncertainty Spearman correlation) for the Hybrid Contrastive Surrogate.
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.models.surrogate import ContraSelectSurrogate

BASE = os.path.expanduser("~/rspk_opt")
OUT_DIR = os.path.join(BASE, "results/exp10_multipathogen_calibration")
os.makedirs(OUT_DIR, exist_ok=True)


def featurize_smiles_list(smiles_list):
    feats = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        arr = np.zeros((1024,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        physchem = np.array([
            Descriptors.MolWt(mol) / 500.0,
            Descriptors.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 140.0,
            Descriptors.NumHDonors(mol) / 5.0,
            Descriptors.NumHAcceptors(mol) / 10.0,
            Descriptors.NumRotatableBonds(mol) / 10.0,
            mol.GetNumHeavyAtoms() / 35.0,
            Descriptors.FractionCSP3(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol) / 5.0,
        ], dtype=np.float32)
        feats.append(np.concatenate([arr, physchem]))
    return np.vstack(feats)


def get_scaffold(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return sc if sc else smi


def train_pathogen_model(X, y, groups, name):
    valid = ~np.isnan(y)
    Xv, yv, gv = X[valid], y[valid], groups[valid]
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(yv), dtype=float)
    models = []
    for tr, va in gkf.split(Xv, yv, gv):
        m1 = LGBMRegressor(
            n_estimators=200, learning_rate=0.04, num_leaves=15,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.5,
            random_state=42, n_jobs=1, verbose=-1
        )
        m2 = ExtraTreesRegressor(n_estimators=200, max_features=0.35, random_state=42, n_jobs=1)
        m1.fit(Xv[tr], yv[tr])
        m2.fit(Xv[tr], yv[tr])
        oof[va] = 0.5 * m1.predict(Xv[va]) + 0.5 * m2.predict(Xv[va])
        models.append((m1, m2))

    rho, p_rho = spearmanr(yv, oof)
    r, p_r = pearsonr(yv, oof)
    mae = mean_absolute_error(yv, oof)
    auroc = roc_auc_score((yv >= 50.0).astype(int), oof) if len(np.unique(yv >= 50.0)) > 1 else np.nan
    print(f"  [{name}] n={len(yv)} | 5-fold Scaffold-CV: rho={rho:.3f} (p={p_rho:.2e}), r={r:.3f}, MAE={mae:.1f}%, AUROC(>=50%)={auroc:.3f}", flush=True)
    return {
        "name": name,
        "n": int(len(yv)),
        "n_active_ge50": int(np.sum(yv >= 50.0)),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "pearson_r": float(r),
        "mae": float(mae),
        "auroc_ge50": float(auroc),
    }, models


def predict_ens(models, X):
    preds = [0.5 * m1.predict(X) + 0.5 * m2.predict(X) for m1, m2 in models]
    return np.mean(preds, axis=0), np.std(preds, axis=0)


def run_part_a_multipathogen():
    print("\n=== Part A: Broad-Spectrum Multi-Pathogen Antifungal Modeling (RS, BC, FG) ===", flush=True)
    df_wet = pd.read_csv(os.path.join(BASE, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    X_wet = featurize_smiles_list(df_wet["smiles"].tolist())
    groups = np.array([get_scaffold(s) for s in df_wet["smiles"]])

    cv_stats = {}
    trained = {}
    for col, label in [("RS_50", "R. solani (RS_50)"), ("BC_50", "B. cinerea (BC_50)"), ("FG_50", "F. graminearum (FG_50)")]:
        y = pd.to_numeric(df_wet[col], errors="coerce").values
        st, mods = train_pathogen_model(X_wet, y, groups, label)
        cv_stats[col] = st
        trained[col] = mods

    # Evaluate on Lead YZKC22 + CS-1..CS-6
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        exp7 = json.load(f)
    mols = [("YZKC22", exp7["yzkc22_smiles"])] + [(h["id"], h["smiles"]) for h in exp7["top6_hits"]]
    X_top = featurize_smiles_list([s for _, s in mols])

    top_rows = []
    for idx, (mid, smi) in enumerate(mols):
        row = {"id": mid, "smiles": smi}
        for col in ["RS_50", "BC_50", "FG_50"]:
            mu, sd = predict_ens(trained[col], X_top[idx:idx+1])
            row[f"pred_{col}"] = float(mu[0])
            row[f"sd_{col}"] = float(sd[0])
        row["broad_spectrum_mean"] = float(np.mean([row["pred_RS_50"], row["pred_BC_50"], row["pred_FG_50"]]))
        top_rows.append(row)
        print(f"  {mid:8s}: RS={row['pred_RS_50']:.1f}% | BC={row['pred_BC_50']:.1f}% | FG={row['pred_FG_50']:.1f}% | Mean={row['broad_spectrum_mean']:.1f}%", flush=True)

    # Evaluate across all 7 methods' Exp 4 top-10 molecules
    df_hp = pd.read_csv(os.path.join(BASE, "results/exp4_mechanism/highprec_redock_top15.csv"))
    X_hp = featurize_smiles_list(df_hp["smiles"].tolist())
    for col in ["RS_50", "BC_50", "FG_50"]:
        mu, _ = predict_ens(trained[col], X_hp)
        df_hp[f"pred_{col}"] = mu
    df_hp["broad_mean"] = df_hp[["pred_RS_50", "pred_BC_50", "pred_FG_50"]].mean(axis=1)
    method_broad = df_hp.groupby("method")[["pred_RS_50", "pred_BC_50", "pred_FG_50", "broad_mean"]].agg(["mean", "std"])
    df_hp.to_csv(os.path.join(OUT_DIR, "multipathogen_top_predictions.csv"), index=False)

    method_summary = {}
    for m in df_hp["method"].unique():
        sub = df_hp[df_hp["method"] == m]
        method_summary[m] = {
            "RS_50_mean": float(sub["pred_RS_50"].mean()),
            "BC_50_mean": float(sub["pred_BC_50"].mean()),
            "FG_50_mean": float(sub["pred_FG_50"].mean()),
            "broad_mean": float(sub["broad_mean"].mean()),
        }
    return {"cv_stats": cv_stats, "top_hits_broad_spectrum": top_rows, "method_summary": method_summary}


def run_part_b_surrogate_calibration():
    print("\n=== Part B: Prospective Surrogate Calibration & Active-Learning Trajectory ===", flush=True)
    # 1. Aggregate generation-wise prospective surrogate_diag.json across 5 ContraSelect main seeds
    diag_files = sorted(glob.glob(os.path.join(BASE, "results/runs/*_main_ContraSelect_seed*/surrogate_diag.json")))
    gen_records = []
    for fp in diag_files:
        with open(fp) as f:
            d = json.load(f)
        for rec in d:
            gen_records.append(rec)
    df_gen = pd.DataFrame(gen_records)
    gen_agg = []
    if len(df_gen) > 0 and "gen" in df_gen.columns:
        for g, grp in df_gen.groupby("gen"):
            gen_agg.append({
                "gen": int(g),
                "n_seeds": int(len(grp)),
                "rho_de_mean": float(grp["rho_de"].mean()) if "rho_de" in grp else np.nan,
                "rho_de_sd": float(grp["rho_de"].std(ddof=1)) if "rho_de" in grp and len(grp) > 1 else 0.0,
                "mae_de_mean": float(grp["mae_de"].mean()) if "mae_de" in grp else np.nan,
                "mae_de_sd": float(grp["mae_de"].std(ddof=1)) if "mae_de" in grp and len(grp) > 1 else 0.0,
            })
        print(f"  Aggregated {len(diag_files)} ContraSelect main runs across {len(gen_agg)} active-learning generations.", flush=True)

    # 2. Held-out 5-fold Murcko-scaffold CV epistemic uncertainty calibration of HybridContrastiveSurrogate
    df_wet = pd.read_csv(os.path.join(BASE, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    smis = df_wet["smiles"].tolist()
    e_on = df_wet["RSPKDOCK"].values.astype(float)
    e_off = df_wet["humanPKDOCK"].values.astype(float)
    de_true = e_off - e_on
    groups = np.array([get_scaffold(s) for s in smis])

    X_all = featurize_smiles_list(smis)
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(smis))
    oof_sigma = np.zeros(len(smis))
    for fold, (tr, va) in enumerate(gkf.split(smis, de_true, groups)):
        surr = ContraSelectSurrogate(in_dim=X_all.shape[1], use_contrastive=True, hybrid=True, seed=42 + fold)
        surr.fit(X_all[tr], e_on[tr], e_off[tr])
        pred_d = surr.predict(X_all[va])
        oof_pred[va] = pred_d["delta_mean"]
        oof_sigma[va] = pred_d["delta_std"]

    abs_err = np.abs(oof_pred - de_true)
    rho_cal, p_cal = spearmanr(oof_sigma, abs_err)
    rho_oof, p_oof = spearmanr(de_true, oof_pred)
    # 5 quantile calibration bins
    qs = np.quantile(oof_sigma, np.linspace(0, 1, 6))
    bins = []
    for i in range(5):
        lo, hi = qs[i], qs[i + 1]
        mask = (oof_sigma >= lo) & (oof_sigma <= hi if i == 4 else oof_sigma < hi)
        bins.append({
            "bin": i + 1,
            "n": int(mask.sum()),
            "mean_pred_sigma": float(oof_sigma[mask].mean()),
            "mean_abs_err": float(abs_err[mask].mean()),
            "rmse": float(np.sqrt(np.mean((oof_pred[mask] - de_true[mask]) ** 2))),
            "coverage_1sigma": float(np.mean(abs_err[mask] <= oof_sigma[mask])),
            "coverage_2sigma": float(np.mean(abs_err[mask] <= 2.0 * oof_sigma[mask])),
        })
    print(
        f"  Scaffold-CV Surrogate Calibration (n={len(smis)}): OOF rho={rho_oof:.3f}, "
        f"Uncertainty-Error Spearman rho={rho_cal:.3f} (p={p_cal:.3g}), "
        f"1-sigma cov={np.mean(abs_err <= oof_sigma)*100:.1f}%, 2-sigma cov={np.mean(abs_err <= 2*oof_sigma)*100:.1f}%",
        flush=True,
    )
    pd.DataFrame({"smiles": smis, "de_true": de_true, "de_pred": oof_pred, "sigma_de": oof_sigma, "abs_err": abs_err}).to_csv(
        os.path.join(OUT_DIR, "surrogate_calibration_oof.csv"), index=False
    )
    return {
        "al_trajectory": gen_agg,
        "oof_rho": float(rho_oof),
        "oof_mae": float(np.mean(abs_err)),
        "uncertainty_error_rho": float(rho_cal),
        "uncertainty_error_p": float(p_cal),
        "overall_cov_1sigma": float(np.mean(abs_err <= oof_sigma)),
        "overall_cov_2sigma": float(np.mean(abs_err <= 2.0 * oof_sigma)),
        "calibration_bins": bins,
    }


def main():
    part_a = run_part_a_multipathogen()
    part_b = run_part_b_surrogate_calibration()
    out = {"part_a_multipathogen": part_a, "part_b_surrogate_calibration": part_b}
    with open(os.path.join(OUT_DIR, "exp10_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== Exp 10 Complete! Saved to results/exp10_multipathogen_calibration/ ===", flush=True)


if __name__ == "__main__":
    main()
