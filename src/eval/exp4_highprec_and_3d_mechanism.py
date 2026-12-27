#!/usr/bin/env python3
"""
Exp 4: High-Precision Redocking Verification (exhaustiveness=32, 3 Vina seeds)
and 3D Residue-Level Mechanistic Interaction Analysis at the 10-15 A Divergent Pocket Rim.
"""
import os
import sys
import json
import glob
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio import Align

sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.eval.docking_oracle import DualTargetVinaOracle

AA3TO1 = {
    'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I','LYS':'K','LEU':'L',
    'MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S','THR':'T','VAL':'V','TRP':'W','TYR':'Y'
}


def parse_pdbqt_heavy_coords(pdbqt_str):
    coords, elems = [], []
    for line in pdbqt_str.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atom_type = line[77:79].strip()
            if atom_type.startswith("H") or atom_type == "HD":
                continue
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
            elems.append(atom_type)
    return np.array(coords, dtype=np.float64), elems


def analyze_3d_contacts(pdb_path, pose_pdbqt, cutoff=4.5):
    """Compute heavy-atom contacts (<= cutoff A) between docked ligand pose and receptor residues."""
    lig_coords, lig_elems = parse_pdbqt_heavy_coords(pose_pdbqt)
    if len(lig_coords) == 0:
        return {}
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("rec", pdb_path)
    contacts = {}
    for model in struct:
        for chain in model:
            for res in chain:
                if res.id[0] != ' ' or res.resname not in AA3TO1:
                    continue
                r_coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != 'H'], dtype=np.float64)
                if len(r_coords) == 0:
                    continue
                dmat = np.linalg.norm(r_coords[:, None, :] - lig_coords[None, :, :], axis=-1)
                min_d = float(dmat.min())
                n_cnt = int((dmat <= cutoff).sum())
                if min_d <= cutoff + 1.5:
                    contacts[res.id[1]] = {
                        "resname": res.resname,
                        "resnum": int(res.id[1]),
                        "min_dist": round(min_d, 3),
                        "n_contacts_4_5A": n_cnt,
                    }
        break
    return contacts


def get_divergent_pairs(rspk_pdb, hu_pdb):
    """Align RsPK and Human PKM2 (6TTF) and return aligned residue pairs within 15 A of pocket center."""
    parser = PDBParser(QUIET=True)
    s_rs = parser.get_structure("rs", rspk_pdb)
    s_hu = parser.get_structure("hu", hu_pdb)

    def extract(struct, center):
        seq, res_list, dist_map = [], [], {}
        c = np.array(center)
        for model in struct:
            for chain in model:
                for res in chain:
                    if res.id[0] == ' ' and res.resname in AA3TO1:
                        seq.append(AA3TO1[res.resname])
                        res_list.append((int(res.id[1]), res.resname, AA3TO1[res.resname]))
                        coords = np.array([a.get_coord() for a in res.get_atoms()])
                        dist_map[int(res.id[1])] = float(np.min(np.linalg.norm(coords - c, axis=1)))
            break
        return "".join(seq), res_list, dist_map

    seq_rs, res_rs, d_rs = extract(s_rs, [30.4122219086, -4.90366665522, 12.7002222273])
    seq_hu, res_hu, d_hu = extract(s_hu, [31.7040000492, 64.6086658902, 102.128666348])
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"; aligner.match_score = 2; aligner.mismatch_score = -1
    aligner.open_gap_score = -5; aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_rs, seq_hu)[0]

    pairs = []
    for (rs_s, rs_e), (hu_s, hu_e) in zip(aln.aligned[0], aln.aligned[1]):
        for i, j in zip(range(rs_s, rs_e), range(hu_s, hu_e)):
            r1, r2 = res_rs[i], res_hu[j]
            if min(d_rs[r1[0]], d_hu[r2[0]]) <= 15.0 and r1[2] != r2[2]:
                pairs.append({
                    "rspk_res": f"{r1[1]}{r1[0]}", "rspk_num": r1[0], "rspk_dist_center": round(d_rs[r1[0]], 2),
                    "human_res": f"{r2[1]}{r2[0]}", "human_num": r2[0], "human_dist_center": round(d_hu[r2[0]], 2),
                })
    return pairs


def main():
    t0 = time.time()
    base = os.path.expanduser("~/rspk_opt")
    runs_root = os.path.join(base, "results/runs")
    out_dir = os.path.join(base, "results/exp4_mechanism")
    os.makedirs(out_dir, exist_ok=True)

    # Collect top-15 unique qualified molecules per method from main suite runs
    method_top = {}
    for run_dir in sorted(glob.glob(os.path.join(runs_root, "*_main_*"))):
        cfg_p = os.path.join(run_dir, "config.json")
        mol_p = os.path.join(run_dir, "molecules.csv")
        if not (os.path.exists(cfg_p) and os.path.exists(mol_p)):
            continue
        with open(cfg_p) as f:
            cfg = json.load(f)
        m = cfg["method"]
        df = pd.read_csv(mol_p)
        df = df[df["qualified_phys"] == True]
        method_top.setdefault(m, []).append(df)

    # Deduplicate and take top-15 by (delta_e, le_alpha) among e_on <= -6.5 for each method
    top_smiles_by_method = {}
    all_to_redock = set()
    for m, dfs in method_top.items():
        cat = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["smiles"])
        pot = cat[cat["e_on"] <= -6.5].sort_values(["delta_e", "le_alpha"], ascending=False)
        if len(pot) < 15:
            extra = cat[~cat["smiles"].isin(pot["smiles"])].sort_values(["delta_e", "le_alpha"], ascending=False)
            pot = pd.concat([pot, extra], ignore_index=True)
        top15 = pot.head(10)
        top_smiles_by_method[m] = top15["smiles"].tolist()
        all_to_redock.update(top15["smiles"].tolist())

    all_to_redock = sorted(all_to_redock)
    print(f"High-precision redocking (ex=16, max_evals=150k x 3 seeds) for {len(all_to_redock)} unique top candidates across {len(method_top)} methods...", flush=True)

    # Redock with 3 independent Vina seeds at high precision (exhaustiveness=16, max_evals=150000)
    seeds = [2009, 2025, 2026]
    redock_scores = {s: {"e_on": [], "e_off": []} for s in all_to_redock}
    poses_best = {}

    for sd in seeds:
        oracle = DualTargetVinaOracle(
            on_receptor=os.path.join(base, "dataset/rspk/rspk.pdbqt"),
            on_center=[30.4122219086, -4.90366665522, 12.7002222273],
            off_receptor=os.path.join(base, "dataset/humanpk/6ttf.pdbqt"),
            off_center=[31.7040000492, 64.6086658902, 102.128666348],
            box_size=[20.0, 20.0, 20.0],
            cache_db=os.path.join(base, "results/rspk_vina_highprec_cache.sqlite"),
            n_workers=24, cpu_per_worker=1, vina_seed=sd, exhaustiveness=16,
        )
        save_p = (sd == 2009)
        res = oracle.dock_batch(all_to_redock, exhaustiveness=16, save_poses=save_p, max_evals=150000)
        oracle.close()
        for smi, (eo, ef, po, pf) in zip(all_to_redock, res):
            if eo is not None and ef is not None:
                redock_scores[smi]["e_on"].append(eo)
                redock_scores[smi]["e_off"].append(ef)
                if save_p and po and pf:
                    poses_best[smi] = (po, pf)

    # Summarize high-precision redocking per method
    hp_summary = {}
    hp_rows = []
    for m, smis in top_smiles_by_method.items():
        d_means, eo_means, ef_means, d_stds = [], [], [], []
        for s in smis:
            if redock_scores[s]["e_on"]:
                eo = float(np.mean(redock_scores[s]["e_on"]))
                ef = float(np.mean(redock_scores[s]["e_off"]))
                ds = [b - a for a, b in zip(redock_scores[s]["e_on"], redock_scores[s]["e_off"])]
                d_means.append(float(np.mean(ds)))
                d_stds.append(float(np.std(ds)))
                eo_means.append(eo)
                ef_means.append(ef)
                hp_rows.append({
                    "method": m, "smiles": s,
                    "hp_e_on": eo, "hp_e_off": ef,
                    "hp_delta_mean": float(np.mean(ds)), "hp_delta_std": float(np.std(ds)),
                })
        hp_summary[m] = {
            "n_verified": len(d_means),
            "hp_delta_mean": float(np.mean(d_means)) if d_means else 0.0,
            "hp_delta_sd": float(np.std(d_means)) if d_means else 0.0,
            "hp_seed_noise_sd": float(np.mean(d_stds)) if d_stds else 0.0,
            "hp_e_on_mean": float(np.mean(eo_means)) if eo_means else 0.0,
            "hp_e_off_mean": float(np.mean(ef_means)) if ef_means else 0.0,
        }

    pd.DataFrame(hp_rows).to_csv(os.path.join(out_dir, "highprec_redock_top15.csv"), index=False)

    # 3D residue contact analysis on top-5 ContraSelect hits
    rspk_pdb = os.path.join(base, "dataset/rspk/rspk.pdb")
    hu_pdb = os.path.join(base, "dataset/humanpk/6ttf.pdb")
    div_pairs = get_divergent_pairs(rspk_pdb, hu_pdb)

    cs_top = sorted(
        [r for r in hp_rows if r["method"] == "ContraSelect" and r["smiles"] in poses_best],
        key=lambda r: r["hp_delta_mean"], reverse=True
    )[:5]

    mech_cases = []
    for idx, rec in enumerate(cs_top, 1):
        smi = rec["smiles"]
        po, pf = poses_best[smi]
        with open(os.path.join(out_dir, f"CS_top{idx}_rspk.pdbqt"), "w") as f:
            f.write(po)
        with open(os.path.join(out_dir, f"CS_top{idx}_human.pdbqt"), "w") as f:
            f.write(pf)
        c_rs = analyze_3d_contacts(rspk_pdb, po, cutoff=4.5)
        c_hu = analyze_3d_contacts(hu_pdb, pf, cutoff=4.5)

        div_contacts = []
        for pair in div_pairs:
            rs_info = c_rs.get(pair["rspk_num"])
            hu_info = c_hu.get(pair["human_num"])
            if rs_info or hu_info:
                div_contacts.append({
                    "rspk_res": pair["rspk_res"],
                    "human_res": pair["human_res"],
                    "rspk_min_dist": rs_info["min_dist"] if rs_info else None,
                    "rspk_contacts_4_5A": rs_info["n_contacts_4_5A"] if rs_info else 0,
                    "human_min_dist": hu_info["min_dist"] if hu_info else None,
                    "human_contacts_4_5A": hu_info["n_contacts_4_5A"] if hu_info else 0,
                })
        mech_cases.append({
            "rank": idx, "smiles": smi,
            "hp_e_on": rec["hp_e_on"], "hp_e_off": rec["hp_e_off"], "hp_delta_mean": rec["hp_delta_mean"],
            "total_rspk_contacts": sum(v["n_contacts_4_5A"] for v in c_rs.values()),
            "total_human_contacts": sum(v["n_contacts_4_5A"] for v in c_hu.values()),
            "divergent_rim_contacts": div_contacts,
        })

    out_json = {
        "highprec_summary": hp_summary,
        "divergent_pocket_pairs_15A": div_pairs,
        "top5_3d_mechanism": mech_cases,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "exp4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print("=== EXP 4 COMPLETE ===", flush=True)
    print(json.dumps(hp_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
