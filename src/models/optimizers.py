#!/usr/bin/env python3
"""
Unified Multi-Objective Optimization Engine for ContraSelect, 6 Fair Baselines, and 5 Ablations.
All methods share the EXACT same real AutoDock Vina 1.2.7 dual-target docking oracle budget,
initial seed population, and evaluation metrics.
"""
import os
import sys
import json
import time
import math
import random
import hashlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import torch
from scipy.stats import spearmanr

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, AllChem, MACCSkeys, DataStructs, RDConfig
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

from src.models.surrogate import ContraSelectSurrogate, ScoreInformedContrastiveSurrogate
from src.models.operators import ReactionFragmentOperator, GraphGAOperator, SMILESPolicyGenerator


def calc_esol_logs(mol):
    logp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = Descriptors.NumRotatableBonds(mol)
    ap = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(1, mol.GetNumHeavyAtoms())
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def compute_mol_properties(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    logs = float(calc_esol_logs(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    rb = int(Descriptors.NumRotatableBonds(mol))
    tpsa = float(Descriptors.TPSA(mol))
    qed = float(QED.qed(mol))
    sa = float(sascorer.calculateScore(mol))
    nh = int(mol.GetNumHeavyAtoms())
    agro_pass = (mw <= 500.0) and (logp <= 6.0) and (hba <= 6) and (hbd <= 2) and (rb <= 9)
    qualified_phys = agro_pass and (sa <= 4.0) and (qed >= 0.4)
    # Continuous constraint violation (0 if feasible)
    viol = (
        max(0.0, (mw - 500.0) / 100.0)
        + max(0.0, logp - 6.0)
        + max(0.0, hba - 6) * 0.5
        + max(0.0, hbd - 2) * 0.5
        + max(0.0, rb - 9) * 0.3
        + max(0.0, sa - 4.0) * 1.0
        + max(0.0, 0.4 - qed) * 2.0
    )
    fp_morgan = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024), dtype=np.float32)
    fp_maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    physchem = np.array([
        mw / 500.0, logp / 6.0, tpsa / 150.0, hba / 10.0, hbd / 5.0, rb / 10.0,
        qed, sa / 10.0, nh / 40.0, Descriptors.FractionCSP3(mol),
        Descriptors.RingCount(mol) / 6.0, logs / 5.0
    ], dtype=np.float32)
    feat = np.concatenate([fp_morgan, fp_maccs, physchem])
    scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    return {
        "smiles": smi, "scaffold": scaf,
        "mw": mw, "logp": logp, "logs": logs, "hba": hba, "hbd": hbd, "rb": rb,
        "tpsa": tpsa, "qed": qed, "sa": sa, "n_heavy": nh,
        "agro_pass": agro_pass, "qualified_phys": qualified_phys, "viol": float(viol),
        "feat": feat, "fp_bv": AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048),
    }


def constrained_nsga2_select(objs: np.ndarray, viols: np.ndarray, k: int):
    """
    Deb (2002) Constrained NSGA-II selection (maximization of objs, minimization of viols).
    """
    N = len(objs)
    if N <= k:
        return list(range(N))
    # Fast non-dominated sorting with constrained domination
    dom_count = np.zeros(N, dtype=int)
    dom_set = [[] for _ in range(N)]
    fronts = [[]]

    for i in range(N):
        for j in range(i + 1, N):
            # Check if i constrained-dominates j
            vi, vj = viols[i], viols[j]
            if vi == 0 and vj > 0:
                i_dom_j, j_dom_i = True, False
            elif vj == 0 and vi > 0:
                i_dom_j, j_dom_i = False, True
            elif vi > 0 and vj > 0:
                i_dom_j = vi < vj
                j_dom_i = vj < vi
            else:
                ge_ij = np.all(objs[i] >= objs[j]) and np.any(objs[i] > objs[j])
                ge_ji = np.all(objs[j] >= objs[i]) and np.any(objs[j] > objs[i])
                i_dom_j, j_dom_i = ge_ij, ge_ji

            if i_dom_j:
                dom_set[i].append(j)
                dom_count[j] += 1
            elif j_dom_i:
                dom_set[j].append(i)
                dom_count[i] += 1

    for i in range(N):
        if dom_count[i] == 0:
            fronts[0].append(i)

    f_idx = 0
    while fronts[f_idx]:
        nxt = []
        for i in fronts[f_idx]:
            for j in dom_set[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        f_idx += 1
        fronts.append(nxt)

    selected = []
    for front in fronts:
        if not front:
            continue
        if len(selected) + len(front) <= k:
            selected.extend(front)
        else:
            # Crowding distance
            m = objs.shape[1]
            crowd = np.zeros(len(front))
            sub = objs[front]
            for d in range(m):
                order = np.argsort(sub[:, d])
                crowd[order[0]] = crowd[order[-1]] = 1e9
                rng = sub[order[-1], d] - sub[order[0], d]
                if rng > 1e-9:
                    for r in range(1, len(front) - 1):
                        crowd[order[r]] += (sub[order[r + 1], d] - sub[order[r - 1], d]) / rng
            pick = np.argsort(-crowd)[: k - len(selected)]
            selected.extend([front[p] for p in pick])
            break
    return selected


def compute_hypervolume_3d(points: np.ndarray, ref=(0.0, 0.0, 0.0)):
    """Exact 3D hypervolume (maximization) via sweep-line over sorted first dimension."""
    if len(points) == 0:
        return 0.0
    pts = points[np.all(points > np.array(ref), axis=1)]
    if len(pts) == 0:
        return 0.0
    # Keep non-dominated
    order = np.argsort(-pts[:, 0])
    pts = pts[order]
    hv = 0.0
    for i in range(len(pts)):
        x_curr = pts[i, 0]
        x_next = pts[i + 1, 0] if i + 1 < len(pts) else ref[0]
        dx = x_curr - x_next
        if dx <= 0:
            continue
        # 2D area of prefix pts[:i+1, 1:3]
        sub2 = pts[: i + 1, 1:3]
        o2 = np.argsort(-sub2[:, 0])
        sub2 = sub2[o2]
        area = 0.0
        max_z = ref[2]
        for yv, zv in sub2:
            if zv > max_z:
                area += (yv - ref[1]) * (zv - max_z)
                max_z = zv
        hv += dx * area
    return float(hv)


def compute_internal_diversity(fp_list):
    n = len(fp_list)
    if n < 2:
        return 0.0
    dists = []
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[i + 1 :])
        dists.extend([1.0 - s for s in sims])
    return float(np.mean(dists))


def evaluate_run_metrics(archive_records, on_thresh=-6.5, hit_on_thresh=-7.0, hit_delta_thresh=1.2, alpha=0.75, use_pheno=True):
    """Compute all preregistered primary & secondary metrics on real Vina-docked archive."""
    valid_recs = [r for r in archive_records if r["e_on"] is not None and r["e_off"] is not None]
    qual = [r for r in valid_recs if r["qualified_phys"]]
    qual_potent = [r for r in qual if r["e_on"] <= on_thresh]

    # Top-25 by selectivity among qualified potent molecules (fallback to qual if <25)
    pool_25 = sorted(qual_potent, key=lambda r: (r["delta_e"], r["le_alpha"]), reverse=True)
    if len(pool_25) < 25:
        extra = [r for r in sorted(qual, key=lambda r: (r["delta_e"], r["le_alpha"]), reverse=True) if r not in pool_25]
        pool_25 = (pool_25 + extra)[:25]
    else:
        pool_25 = pool_25[:25]

    if pool_25:
        top25_delta = float(np.mean([r["delta_e"] for r in pool_25]))
        top25_le = float(np.mean([r["le_alpha"] for r in pool_25]))
        top25_le1 = float(np.mean([-r["e_on"] / r["n_heavy"] for r in pool_25]))
        top25_eon = float(np.mean([r["e_on"] for r in pool_25]))
        top25_eoff = float(np.mean([r["e_off"] for r in pool_25]))
        top25_pheno = float(np.mean([r["pheno_rs"] for r in pool_25]))
        top25_sa = float(np.mean([r["sa"] for r in pool_25]))
        top25_qed = float(np.mean([r["qed"] for r in pool_25]))
        top25_mw = float(np.mean([r["mw"] for r in pool_25]))
        top25_div = compute_internal_diversity([r["fp_bv"] for r in pool_25])
    else:
        top25_delta = top25_le = top25_le1 = top25_eon = top25_eoff = top25_pheno = top25_sa = top25_qed = top25_mw = top25_div = 0.0

    # Strict qualified selective hits: agro+SA+QED qualified AND e_on <= -7.0 AND delta_e >= 1.2
    strict_hits = [r for r in qual if (r["e_on"] <= hit_on_thresh and r["delta_e"] >= hit_delta_thresh)]
    # Hypervolume in normalized 3D space: (LE_alpha in [0, 1.5], delta_e in [0, 4.0], pheno_rs/100 in [0, 1.0])
    if qual:
        pts = np.array([
            [max(0.0, r["le_alpha"] / 1.5), max(0.0, r["delta_e"] / 4.0), max(0.0, (r["pheno_rs"] / 100.0) if use_pheno else r["qed"])]
            for r in qual
        ])
        hv = compute_hypervolume_3d(pts, ref=(0.0, 0.0, 0.0))
    else:
        hv = 0.0

    return {
        "n_docked": len(valid_recs),
        "n_qualified": len(qual),
        "qualified_rate": len(qual) / max(1, len(valid_recs)),
        "n_strict_hits": len(strict_hits),
        "strict_hit_rate": len(strict_hits) / max(1, len(valid_recs)),
        "top25_delta_e": top25_delta,
        "top25_le_alpha": top25_le,
        "top25_le1": top25_le1,
        "top25_e_on": top25_eon,
        "top25_e_off": top25_eoff,
        "top25_pheno_rs": top25_pheno,
        "top25_sa": top25_sa,
        "top25_qed": top25_qed,
        "top25_mw": top25_mw,
        "top25_diversity": top25_div,
        "hypervolume_3d": hv,
        "best_delta_e": float(max([r["delta_e"] for r in qual_potent], default=0.0)),
    }


def run_optimization(
    method: str,
    oracle,
    init_df: pd.DataFrame,
    pheno_ensemble=None,
    seed: int = 42,
    budget: int = 600,
    batch_size: int = 40,
    alpha: float = 0.75,
    kappa: float = 0.5,
    on_thresh: float = -6.5,
    hit_on_thresh: float = -7.0,
    hit_delta_thresh: float = 1.2,
    use_pheno: bool = True,
):
    """
    Run one complete optimization trial under strict real-docking oracle budget `budget`.
    Supported methods:
      Main: Random-Evo, Graph-GA, RL-Policy, Raw-NSGA2, MolSculptor-Base, EVOSYNTH-Base, ContraSelect
      Ablations: ContraSelect_noDebias, ContraSelect_noContrastive, ContraSelect_noLCB,
                 ContraSelect_noAL, ContraSelect_noRxnOp
    """
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Prepare initial training pool from init_df (already docked in Exp 1 / init)
    all_seed_smiles = init_df["smiles"].tolist()
    init_records = []
    seen = set()
    for _, row in init_df.iterrows():
        smi = row["smiles"]
        if smi in seen:
            continue
        p = compute_mol_properties(smi)
        if p is None:
            continue
        seen.add(smi)
        p["e_on"] = float(row["e_on"])
        p["e_off"] = float(row["e_off"])
        p["delta_e"] = p["e_off"] - p["e_on"]
        p["le_alpha"] = -p["e_on"] / (p["n_heavy"] ** alpha)
        init_records.append(p)
    if use_pheno and pheno_ensemble is not None and init_records:
        X_init = np.vstack([r["feat"] for r in init_records])
        ph_init = np.mean([m.predict(X_init) for m in pheno_ensemble], axis=0)
        for r, pv in zip(init_records, ph_init):
            r["pheno_rs"] = float(pv)
    else:
        for r in init_records:
            r["pheno_rs"] = r["qed"] * 100.0

    # Seed parent population: top 40 agro-compliant / high-activity leads (identical for all methods)
    seed_parents = sorted(
        [r for r in init_records if r["agro_pass"]] or init_records,
        key=lambda r: (r["delta_e"] + 2.0 * r["le_alpha"]),
        reverse=True,
    )[:40]
    parent_smiles = [r["smiles"] for r in seed_parents]

    # Operator setup
    if method in ("Graph-GA", "ContraSelect_noRxnOp"):
        op = GraphGAOperator(all_seed_smiles, seed=seed, max_heavy=38)
    elif method == "RL-Policy":
        # Augment pretraining corpus with 800 valid BRICS/reaction agro molecules (fast & rich prior)
        aug_op = ReactionFragmentOperator(all_seed_smiles, seed=seed, max_heavy=36, max_sa=4.5)
        aug_seen = set(all_seed_smiles)
        aug_smis = all_seed_smiles + aug_op.generate_offspring(all_seed_smiles, 800, aug_seen)
        rl_gen = SMILESPolicyGenerator(aug_smis, seed=seed)
        op = aug_op  # fallback if RL produces fewer unique
    elif method == "Raw-NSGA2" or method == "ContraSelect_noDebias":
        # Allow larger molecules to expose raw-docking size-inflation trap fairly
        op = ReactionFragmentOperator(all_seed_smiles, seed=seed, max_heavy=48, max_sa=5.0)
    else:
        op = ReactionFragmentOperator(all_seed_smiles, seed=seed, max_heavy=36, max_sa=4.2)

    # Surrogate setup
    in_dim = init_records[0]["feat"].shape[0]
    surrogate = None
    if method == "ContraSelect":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=True, hybrid=True, epochs=35, seed=seed)
    elif method == "ContraSelect_noDebias":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=True, hybrid=True, epochs=35, seed=seed)
    elif method == "ContraSelect_noContrastive":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=False, hybrid=True, epochs=35, seed=seed)
    elif method == "ContraSelect_noLCB":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=True, hybrid=True, epochs=35, seed=seed)
    elif method == "ContraSelect_noAL":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=True, hybrid=True, epochs=35, seed=seed)
    elif method == "ContraSelect_noRxnOp":
        surrogate = ContraSelectSurrogate(in_dim, n_members=5, use_contrastive=True, hybrid=True, epochs=35, seed=seed)
    elif method == "MolSculptor-Base":
        surrogate = ContraSelectSurrogate(in_dim, n_members=1, use_contrastive=False, hybrid=False, epochs=35, seed=seed)
    elif method == "EVOSYNTH-Base":
        surrogate = ScoreInformedContrastiveSurrogate(in_dim, epochs=35, seed=seed)

    # Training pool for surrogate (init_records + newly docked molecules)
    train_pool = list(init_records)
    # Generated archive (STRICTLY ONLY newly generated & Vina-docked molecules, excluding init_records!)
    gen_archive = []
    trajectory = []
    surrogate_diag = []

    if surrogate is not None:
        X_tr = np.vstack([r["feat"] for r in train_pool])
        surrogate.fit(X_tr, np.array([r["e_on"] for r in train_pool]), np.array([r["e_off"] for r in train_pool]))

    n_gens = math.ceil(budget / batch_size)
    docked_count = 0

    for gen in range(1, n_gens + 1):
        rem = budget - docked_count
        if rem <= 0:
            break
        cur_batch = min(batch_size, rem)

        # 1. Propose candidate pool
        if method == "RL-Policy":
            cand_smis = rl_gen.sample(cur_batch, seen)
            if len(cand_smis) < cur_batch:
                cand_smis.extend(op.generate_offspring(parent_smiles, cur_batch - len(cand_smis), seen))
            selected_smis = cand_smis[:cur_batch]
        elif surrogate is None:
            # Random-Evo, Graph-GA, Raw-NSGA2: no surrogate pre-screening
            selected_smis = op.generate_offspring(parent_smiles, cur_batch, seen)
        else:
            # Generate 12x candidate pool and pre-screen with surrogate (Active Learning + LCB)
            pool_seen = set(seen)
            cand_smis = op.generate_offspring(parent_smiles, cur_batch * 12, pool_seen)
            cand_props = [compute_mol_properties(s) for s in cand_smis]
            cand_props = [p for p in cand_props if p is not None]
            if not cand_props:
                break

            X_c = np.vstack([p["feat"] for p in cand_props])
            pred = surrogate.predict(X_c)
            e_on_p = pred["e_on_mean"]
            delta_p = pred["delta_mean"]
            delta_std = pred["delta_std"]

            if use_pheno and pheno_ensemble is not None:
                pheno_p = np.mean([m.predict(X_c) for m in pheno_ensemble], axis=0)
            else:
                pheno_p = np.array([p["qed"] * 100.0 for p in cand_props])

            n_heavy_arr = np.array([p["n_heavy"] for p in cand_props], dtype=np.float32)
            le_p = -e_on_p / (n_heavy_arr ** alpha)
            viols_c = np.array([p["viol"] for p in cand_props], dtype=np.float32)

            if method in ("ContraSelect", "ContraSelect_noContrastive", "ContraSelect_noAL", "ContraSelect_noRxnOp"):
                # Potency-Floor Size-Debiased Objective + Annealed Epistemic Exploration
                pot_debiased = le_p + 0.35 * (pheno_p / 100.0) - 0.30 * np.maximum(0.0, e_on_p - hit_on_thresh)
                delta_lcb = delta_p - kappa * delta_std
                objs_c = np.stack([pot_debiased, delta_lcb], axis=1)
                # Anneal exploration fraction from 20% in gen 1 to 0% in final gen
                exp_frac = max(0.0, 0.20 * (1.0 - (gen - 1) / max(1, n_gens - 1)))
                n_exploit = int(round(cur_batch * (1.0 - exp_frac)))
                idx_exp = constrained_nsga2_select(objs_c, viols_c, n_exploit)
                rem_idx = [i for i in range(len(cand_props)) if i not in set(idx_exp)]
                ucb = delta_p + 0.35 * delta_std + 0.6 * pot_debiased - 2.0 * viols_c
                rem_idx_sorted = sorted(rem_idx, key=lambda i: ucb[i], reverse=True)
                pick_idx = idx_exp + rem_idx_sorted[: cur_batch - len(idx_exp)]
            elif method == "ContraSelect_noDebias":
                # Raw -e_on instead of LE_alpha
                delta_lcb = delta_p - kappa * delta_std
                objs_c = np.stack([-e_on_p, delta_lcb], axis=1)
                pick_idx = constrained_nsga2_select(objs_c, viols_c, cur_batch)
            elif method == "ContraSelect_noLCB":
                # No uncertainty penalty (kappa = 0)
                pot_debiased = le_p + 0.35 * (pheno_p / 100.0) - 0.25 * np.maximum(0.0, e_on_p - hit_on_thresh)
                objs_c = np.stack([pot_debiased, delta_p], axis=1)
                pick_idx = constrained_nsga2_select(objs_c, viols_c, cur_batch)
            elif method == "MolSculptor-Base":
                # Raw -e_on and delta_mean with standard QED/SA constraints
                viols_ms = np.array([max(0.0, p["sa"] - 4.5) + max(0.0, 0.4 - p["qed"]) * 2.0 for p in cand_props])
                objs_c = np.stack([-e_on_p, delta_p], axis=1)
                pick_idx = constrained_nsga2_select(objs_c, viols_ms, cur_batch)
            elif method == "EVOSYNTH-Base":
                # Score-informed contrastive surrogate + hard agro/ADMET filter + NSGA-II on (-e_on, delta_mean)
                objs_c = np.stack([-e_on_p, delta_p], axis=1)
                pick_idx = constrained_nsga2_select(objs_c, viols_c, cur_batch)
            else:
                pick_idx = list(range(min(cur_batch, len(cand_props))))

            selected_smis = []
            pred_map = {}
            for i in pick_idx:
                s = cand_props[i]["smiles"]
                if s not in seen:
                    seen.add(s)
                    selected_smis.append(s)
                    pred_map[s] = (float(delta_p[i]), float(delta_std[i]))

        if not selected_smis:
            break

        # 2. Real AutoDock Vina 1.2.7 Dual-Target Docking Oracle Evaluation
        dock_res = oracle.dock_batch(selected_smis)
        new_recs = []
        pred_deltas, true_deltas, pred_stds = [], [], []

        for smi, (e_on, e_off, _, _) in zip(selected_smis, dock_res):
            docked_count += 1
            if e_on is None or e_off is None:
                continue
            p = compute_mol_properties(smi)
            if p is None:
                continue
            p["e_on"] = float(e_on)
            p["e_off"] = float(e_off)
            p["delta_e"] = float(e_off - e_on)
            p["le_alpha"] = float(-e_on / (p["n_heavy"] ** alpha))
            if use_pheno and pheno_ensemble is not None:
                p["pheno_rs"] = float(np.mean([m.predict(p["feat"].reshape(1, -1))[0] for m in pheno_ensemble]))
            else:
                p["pheno_rs"] = p["qed"] * 100.0
            p["gen"] = gen
            new_recs.append(p)
            gen_archive.append(p)
            train_pool.append(p)
            if surrogate is not None and smi in pred_map:
                pred_deltas.append(pred_map[smi][0])
                pred_stds.append(pred_map[smi][1])
                true_deltas.append(p["delta_e"])

        # Track surrogate prospective accuracy & calibration on newly docked molecules
        if len(true_deltas) >= 5:
            rho_d = float(spearmanr(pred_deltas, true_deltas)[0])
            mae_d = float(np.mean(np.abs(np.array(pred_deltas) - np.array(true_deltas))))
            abs_err = np.abs(np.array(pred_deltas) - np.array(true_deltas))
            rho_uq = float(spearmanr(pred_stds, abs_err)[0]) if np.std(pred_stds) > 1e-6 else 0.0
            surrogate_diag.append({
                "gen": gen, "n": len(true_deltas),
                "delta_spearman": rho_d if not math.isnan(rho_d) else 0.0,
                "delta_mae": mae_d,
                "uq_error_spearman": rho_uq if not math.isnan(rho_uq) else 0.0,
            })

        # 3. Update policy / surrogate (Active Learning)
        if method == "RL-Policy" and new_recs:
            rewards = [
                (0.5 * r["delta_e"] + 0.3 * (-r["e_on"] - 5.0) - 0.5 * r["viol"])
                for r in new_recs
            ]
            rl_gen.update_policy([r["smiles"] for r in new_recs], rewards)
        elif surrogate is not None and method != "ContraSelect_noAL" and len(new_recs) > 0:
            X_tr = np.vstack([r["feat"] for r in train_pool])
            surrogate.fit(X_tr, np.array([r["e_on"] for r in train_pool]), np.array([r["e_off"] for r in train_pool]))

        # 4. Select next-generation parents
        pool_all = seed_parents + gen_archive
        if method == "Random-Evo":
            parent_smiles = [r["smiles"] for r in random.sample(pool_all, min(40, len(pool_all)))]
        elif method == "Graph-GA":
            # Scalarized selectivity + affinity
            scored = sorted(pool_all, key=lambda r: (r["delta_e"] + 0.4 * (-r["e_on"]) - 0.8 * r["viol"]), reverse=True)
            parent_smiles = [r["smiles"] for r in scored[:40]]
        elif method in ("Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect_noDebias"):
            objs = np.array([[-r["e_on"], r["delta_e"]] for r in pool_all])
            viols = np.array([r["viol"] if method != "Raw-NSGA2" else 0.0 for r in pool_all])
            idx = constrained_nsga2_select(objs, viols, 40)
            parent_smiles = [pool_all[i]["smiles"] for i in idx]
        else:
            # ContraSelect & remaining ablations: Focused 2D Constrained NSGA-II with Potency-Floor Debiasing
            objs = np.array([
                [r["le_alpha"] + 0.35 * (r["pheno_rs"] / 100.0) - 0.25 * max(0.0, r["e_on"] - hit_on_thresh), r["delta_e"]]
                for r in pool_all
            ])
            viols = np.array([r["viol"] for r in pool_all])
            idx = constrained_nsga2_select(objs, viols, 40)
            parent_smiles = [pool_all[i]["smiles"] for i in idx]

        # Record trajectory snapshot
        m_snap = evaluate_run_metrics(
            gen_archive, on_thresh=on_thresh, hit_on_thresh=hit_on_thresh,
            hit_delta_thresh=hit_delta_thresh, alpha=alpha, use_pheno=use_pheno
        )
        m_snap["gen"] = gen
        m_snap["oracle_calls"] = docked_count
        trajectory.append(m_snap)

    final_metrics = evaluate_run_metrics(
        gen_archive, on_thresh=on_thresh, hit_on_thresh=hit_on_thresh,
        hit_delta_thresh=hit_delta_thresh, alpha=alpha, use_pheno=use_pheno
    )
    final_metrics["elapsed_sec"] = round(time.time() - t0, 2)
    final_metrics["method"] = method
    final_metrics["seed"] = seed
    final_metrics["budget"] = budget

    # Export clean molecule table (drop large numpy/RDKit objects)
    export_cols = [
        "smiles", "scaffold", "gen", "e_on", "e_off", "delta_e", "le_alpha", "pheno_rs",
        "mw", "logp", "logs", "hba", "hbd", "rb", "tpsa", "qed", "sa", "n_heavy",
        "agro_pass", "qualified_phys", "viol"
    ]
    mol_rows = [{k: r[k] for k in export_cols} for r in gen_archive]

    return {
        "metrics": final_metrics,
        "trajectory": trajectory,
        "surrogate_diag": surrogate_diag,
        "molecules": mol_rows,
    }
