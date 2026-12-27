#!/usr/bin/env python3
"""
Exp 1: Empirical Diagnosis of Homologous Collinearity & Size-Inflation Confounding,
plus Leakage-Free 5-Fold Murcko-Scaffold CV Calibration of:
  (a) Size-debiased Ligand Efficiency exponent alpha (LE_alpha = -E_RsPK / N_heavy^alpha)
  (b) Phenotypic Antifungal Activity Surrogate (y_hat_RS)
"""
import os
import sys
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, mannwhitneyu
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, AllChem, MACCSkeys, RDConfig
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

# Import RDKit's official SA_Score
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer


def calc_esol_logs(mol):
    """Delaney ESOL aqueous solubility estimate (logS)."""
    logp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = Descriptors.NumRotatableBonds(mol)
    ap = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(1, mol.GetNumHeavyAtoms())
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def compute_sa(mol):
    try:
        return float(sascorer.calculateScore(mol))
    except Exception:
        return 5.0


def check_agro_likeness(props):
    """Tice / project agrochemical-likeness criteria from Excel header."""
    return (
        props["mw"] <= 500.0
        and props["logp"] <= 6.0
        and props["hba"] <= 6
        and props["hbd"] <= 2
        and props["rb"] <= 9
    )


def featurize_mol(mol):
    fp_morgan = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024), dtype=np.float32)
    fp_maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    physchem = np.array([
        Descriptors.MolWt(mol) / 500.0,
        Descriptors.MolLogP(mol) / 6.0,
        Descriptors.TPSA(mol) / 150.0,
        Descriptors.NumHAcceptors(mol) / 10.0,
        Descriptors.NumHDonors(mol) / 5.0,
        Descriptors.NumRotatableBonds(mol) / 10.0,
        QED.qed(mol),
        compute_sa(mol) / 10.0,
        mol.GetNumHeavyAtoms() / 40.0,
        Descriptors.FractionCSP3(mol),
        Descriptors.RingCount(mol) / 6.0,
        calc_esol_logs(mol) / 5.0,
    ], dtype=np.float32)
    return np.concatenate([fp_morgan, fp_maccs, physchem])


def main():
    t0 = time.time()
    base = os.path.expanduser("~/rspk_opt")
    ds_dir = os.path.join(base, "dataset")
    out_dir = os.path.join(base, "results/exp1_diagnosis")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load Excel SAR
    xlsx_path = os.path.join(ds_dir, "结构活性对应关系.xlsx")
    df_raw = pd.read_excel(xlsx_path, sheet_name=0)
    df = df_raw.iloc[3:].copy()
    df.columns = [
        "NO", "BC_50", "FG_50", "RS_50", "BC_EC50", "FG_EC50", "RS_EC50",
        "RSPKDOCK", "humanPKDOCK", "MW_x", "LogP_x", "LogS_x", "HBA_x", "HBD_x", "RB_x", "Note"
    ]
    for c in ["BC_50", "FG_50", "RS_50", "BC_EC50", "FG_EC50", "RS_EC50", "RSPKDOCK", "humanPKDOCK"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["mol_id"] = df["NO"].astype(str).str.replace("先导结构", "", regex=False).str.strip()

    # 2. Parse all 287 .mol2 files
    mols_root = os.path.join(ds_dir, "MOLS(YZKC22是原始先导结构)")
    mol_records = []
    feats = []
    for _, row in df.iterrows():
        mid = row["mol_id"]
        p = os.path.join(mols_root, mid, f"{mid}.mol2")
        m = Chem.MolFromMol2File(p, sanitize=True, removeHs=True)
        if m is None:
            m = Chem.MolFromMol2File(p, sanitize=False, removeHs=False)
            if m is not None:
                Chem.SanitizeMol(m)
                m = Chem.RemoveHs(m)
        assert m is not None, f"Failed to parse {mid}"
        smi = Chem.MolToSmiles(m, canonical=True)
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        props = {
            "mol_id": mid,
            "smiles": smi,
            "scaffold": scaf,
            "mw": float(Descriptors.MolWt(m)),
            "logp": float(Descriptors.MolLogP(m)),
            "logs": float(calc_esol_logs(m)),
            "hba": int(Descriptors.NumHAcceptors(m)),
            "hbd": int(Descriptors.NumHDonors(m)),
            "rb": int(Descriptors.NumRotatableBonds(m)),
            "tpsa": float(Descriptors.TPSA(m)),
            "qed": float(QED.qed(m)),
            "sa": float(compute_sa(m)),
            "n_heavy": int(m.GetNumHeavyAtoms()),
            "RS_50": float(row["RS_50"]),
            "BC_50": float(row["BC_50"]),
            "FG_50": float(row["FG_50"]),
            "RS_EC50": float(row["RS_EC50"]) if pd.notna(row["RS_EC50"]) else np.nan,
            "RSPKDOCK": float(row["RSPKDOCK"]),
            "humanPKDOCK": float(row["humanPKDOCK"]),
        }
        props["delta_dock"] = props["humanPKDOCK"] - props["RSPKDOCK"]
        props["le_rspk"] = -props["RSPKDOCK"] / props["n_heavy"]
        props["agro_pass"] = bool(check_agro_likeness(props))
        mol_records.append(props)
        feats.append(featurize_mol(m))

    data = pd.DataFrame(mol_records)
    X = np.vstack(feats)
    y_rs = data["RS_50"].values
    groups = data["scaffold"].values

    # Save cleaned master CSV
    data.to_csv(os.path.join(out_dir, "wetlab_287_cleaned.csv"), index=False)

    # 3. Empirical diagnosis statistics
    r_col, p_col = pearsonr(data["RSPKDOCK"], data["humanPKDOCK"])
    rho_col, p_rho_col = spearmanr(data["RSPKDOCK"], data["humanPKDOCK"])
    rho_size, p_size = spearmanr(data["n_heavy"], data["RSPKDOCK"])
    rho_mw, p_mw = spearmanr(data["mw"], data["RSPKDOCK"])
    rho_raw_rs, p_raw_rs = spearmanr(data["RSPKDOCK"], data["RS_50"])
    rho_le_rs, p_le_rs = spearmanr(data["le_rspk"], data["RS_50"])

    agro_t = data[data["agro_pass"]]
    agro_f = data[~data["agro_pass"]]
    u_stat, p_agro_rs = mannwhitneyu(agro_t["RS_50"], agro_f["RS_50"], alternative="two-sided")

    # 4. Alpha sweep for Size-Debiased Ligand Efficiency LE_alpha = -E_RsPK / N_heavy^alpha
    alpha_sweep = []
    for alpha in [0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.2]:
        le_a = -data["RSPKDOCK"].values / (data["n_heavy"].values ** alpha)
        rho_rs, p_rs = spearmanr(le_a, y_rs)
        rho_n, p_n = spearmanr(le_a, data["n_heavy"].values)
        sub_ec = data["RS_EC50"].notna().values
        rho_ec, p_ec = spearmanr(le_a[sub_ec], data["RS_EC50"].values[sub_ec])
        alpha_sweep.append({
            "alpha": alpha,
            "spearman_vs_RS50": float(rho_rs),
            "p_vs_RS50": float(p_rs),
            "spearman_vs_Nheavy": float(rho_n),
            "spearman_vs_EC50": float(rho_ec),
            "p_vs_EC50": float(p_ec),
        })

    # 5. Leakage-free 5-fold Murcko-scaffold-grouped CV for phenotypic RS_50 predictor
    gkf = GroupKFold(n_splits=5)
    models = {
        "RandomForest": lambda s: RandomForestRegressor(n_estimators=300, max_depth=12, random_state=s, n_jobs=-1),
        "ExtraTrees": lambda s: ExtraTreesRegressor(n_estimators=300, max_depth=12, random_state=s, n_jobs=-1),
        "LightGBM": lambda s: lgb.LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=15, subsample_for_bin=100, min_child_samples=10, random_state=s, verbose=-1),
    }
    cv_results = {}
    oof_preds = {}
    for name, ctor in models.items():
        oof = np.zeros(len(data))
        for fold, (tr, va) in enumerate(gkf.split(X, y_rs, groups)):
            # Verify zero scaffold leakage
            assert len(set(groups[tr]).intersection(set(groups[va]))) == 0
            mdl = ctor(42 + fold)
            mdl.fit(X[tr], y_rs[tr])
            oof[va] = mdl.predict(X[va])
        oof_preds[name] = oof
        rho, pval = spearmanr(y_rs, oof)
        r2 = r2_score(y_rs, oof)
        mae = mean_absolute_error(y_rs, oof)
        auroc70 = roc_auc_score((y_rs >= 70.0).astype(int), oof)
        cv_results[name] = {
            "oof_spearman": float(rho), "oof_p": float(pval),
            "oof_r2": float(r2), "oof_mae": float(mae), "oof_auroc_ge70": float(auroc70)
        }

    # Blended ensemble OOF
    oof_ens = (oof_preds["RandomForest"] + oof_preds["ExtraTrees"] + oof_preds["LightGBM"]) / 3.0
    rho_e, p_e = spearmanr(y_rs, oof_ens)
    cv_results["Ensemble_RF_ET_LGB"] = {
        "oof_spearman": float(rho_e), "oof_p": float(p_e),
        "oof_r2": float(r2_score(y_rs, oof_ens)),
        "oof_mae": float(mean_absolute_error(y_rs, oof_ens)),
        "oof_auroc_ge70": float(roc_auc_score((y_rs >= 70.0).astype(int), oof_ens))
    }

    # Fit final calibrated phenotypic ensemble on all 287 compounds and save with joblib
    import joblib
    final_pheno = []
    for name, ctor in models.items():
        for s in [42, 123]:
            mdl = ctor(s)
            mdl.fit(X, y_rs)
            final_pheno.append(mdl)
    joblib.dump(final_pheno, os.path.join(out_dir, "phenotypic_rs_ensemble.joblib"))

    summary = {
        "n_compounds": int(len(data)),
        "n_unique_smiles": int(data["smiles"].nunique()),
        "n_unique_scaffolds": int(data["scaffold"].nunique()),
        "collinearity": {
            "pearson_r": float(r_col), "pearson_p": float(p_col),
            "spearman_rho": float(rho_col), "spearman_p": float(p_rho_col),
            "delta_dock_mean": float(data["delta_dock"].mean()),
            "delta_dock_std": float(data["delta_dock"].std()),
            "delta_dock_max": float(data["delta_dock"].max()),
        },
        "size_confounding": {
            "nheavy_vs_rspkdock_rho": float(rho_size), "nheavy_vs_rspkdock_p": float(p_size),
            "mw_vs_rspkdock_rho": float(rho_mw), "mw_vs_rspkdock_p": float(p_mw),
            "raw_dock_vs_rs50_rho": float(rho_raw_rs), "raw_dock_vs_rs50_p": float(p_raw_rs),
            "le_vs_rs50_rho": float(rho_le_rs), "le_vs_rs50_p": float(p_le_rs),
            "agro_pass_n": int(len(agro_t)), "agro_fail_n": int(len(agro_f)),
            "agro_pass_rs50_mean": float(agro_t["RS_50"].mean()),
            "agro_fail_rs50_mean": float(agro_f["RS_50"].mean()),
            "agro_pass_vs_fail_p": float(p_agro_rs),
        },
        "alpha_sweep": alpha_sweep,
        "scaffold_cv_phenotypic": cv_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(os.path.join(out_dir, "exp1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EXP 1 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
