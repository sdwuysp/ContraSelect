#!/usr/bin/env python3
"""
Exp 9: Orthogonal Physics Scoring Function (Vinardo) Validation &
       5-Species Pyruvate Kinase (PK) Orthologue Off-Target Selectivity Panel.

Part A: Re-dock all 68 unique top-10 candidates across all 7 methods (from Exp 4)
        plus lead YZKC22 against RsPK and Human PKM2 using AutoDock Vina 1.2.7's
        independent 'vinardo' scoring function (Quiroga & Villarreal, PLOS ONE 2016).
Part B: Download 3 additional experimental PK crystal structures from RCSB PDB:
        - Human Liver/RBC PKLR (2VGB)
        - Mammalian Rabbit Muscle M1-PK (1PKN)
        - Bacterial E. coli PykF (1PKY)
        Structurally align each onto Human PKM2 (6TTF) via sequence-guided Kabsch
        superposition to map the exact homologous catalytic pocket center, prepare
        receptors, and dock Lead YZKC22 + CS-1..CS-6 + top-2 EVOSYNTH/MolSculptor
        hits across all 5 PK orthologues (3 Vina seeds, exhaustiveness=16).
"""
import os
import sys
import json
import subprocess
import urllib.request
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, ttest_ind
from vina import Vina
from Bio.PDB import PDBParser, PDBIO, Select, Superimposer
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1

sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.eval.docking_oracle import smiles_to_pdbqt_string

BASE = os.path.expanduser("~/rspk_opt")
OUT_DIR = os.path.join(BASE, "results/exp9_orthogonal")
PK_DIR = os.path.join(BASE, "dataset/multispecies_pk")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PK_DIR, exist_ok=True)

RSPK_PDBQT = os.path.join(BASE, "dataset/rspk/rspk.pdbqt")
RSPK_CENTER = [30.4122219086, -4.90366665522, 12.7002222273]
HUMAN_PDBQT = os.path.join(BASE, "dataset/humanpk/6ttf.pdbqt")
HUMAN_CENTER = [31.7040000492, 64.6086658902, 102.128666348]
BOX_SIZE = [20.0, 20.0, 20.0]

# --- Worker globals for Vinardo parallel docking ---
_V_ON = None
_V_OFF = None


def _init_vinardo_worker(cfg):
    global _V_ON, _V_OFF
    _V_ON = Vina(sf_name="vinardo", cpu=1, seed=cfg["seed"], verbosity=0)
    _V_ON.set_receptor(cfg["on_receptor"])
    _V_ON.compute_vina_maps(center=cfg["on_center"], box_size=cfg["box_size"])

    _V_OFF = Vina(sf_name="vinardo", cpu=1, seed=cfg["seed"], verbosity=0)
    _V_OFF.set_receptor(cfg["off_receptor"])
    _V_OFF.compute_vina_maps(center=cfg["off_center"], box_size=cfg["box_size"])


def _vinardo_dock_one(args):
    smi, exhaustiveness, max_evals = args
    pdbqt = smiles_to_pdbqt_string(smi, seed=2026)
    if pdbqt is None:
        return smi, None, None
    try:
        _V_ON.set_ligand_from_string(pdbqt)
        _V_ON.dock(exhaustiveness=exhaustiveness, n_poses=3, max_evals=max_evals)
        e_on = float(_V_ON.energies(n_poses=1)[0][0])

        _V_OFF.set_ligand_from_string(pdbqt)
        _V_OFF.dock(exhaustiveness=exhaustiveness, n_poses=3, max_evals=max_evals)
        e_off = float(_V_OFF.energies(n_poses=1)[0][0])
        return smi, e_on, e_off
    except Exception:
        return smi, None, None


def run_part_a_vinardo():
    print("\n=== Part A: Orthogonal Scoring Function (Vinardo) Validation ===", flush=True)
    df_hp = pd.read_csv(os.path.join(BASE, "results/exp4_mechanism/highprec_redock_top15.csv"))
    df_wet = pd.read_csv(os.path.join(BASE, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    lead_row = df_wet[df_wet["mol_id"].astype(str).str.contains("YZKC22", case=False, na=False)].iloc[0]
    lead_smi = lead_row["smiles"]

    unique_smis = sorted(set(df_hp["smiles"].tolist() + [lead_smi]))
    print(f"Re-docking {len(unique_smis)} unique molecules with Vinardo (exhaustiveness=12, max_evals=100000)...", flush=True)

    cfg = {
        "on_receptor": RSPK_PDBQT,
        "on_center": RSPK_CENTER,
        "off_receptor": HUMAN_PDBQT,
        "off_center": HUMAN_CENTER,
        "box_size": BOX_SIZE,
        "seed": 2026,
    }
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=16, initializer=_init_vinardo_worker, initargs=(cfg,)) as pool:
        results = pool.map(_vinardo_dock_one, [(s, 12, 100000) for s in unique_smis])

    vin_map = {}
    for smi, e_on, e_off in results:
        if e_on is not None and e_off is not None:
            vin_map[smi] = (e_on, e_off, e_off - e_on)

    rows = []
    from rdkit import Chem
    for _, r in df_hp.iterrows():
        smi = r["smiles"]
        if smi not in vin_map:
            continue
        e_on, e_off, de = vin_map[smi]
        mol = Chem.MolFromSmiles(smi)
        n_heavy = mol.GetNumHeavyAtoms() if mol else 25
        le08 = -e_on / (n_heavy ** 0.8)
        rows.append({
            "method": r["method"],
            "smiles": smi,
            "n_heavy": n_heavy,
            "vina_hp_e_on": r["hp_e_on"],
            "vina_hp_e_off": r["hp_e_off"],
            "vina_hp_delta_e": r["hp_delta_mean"],
            "vinardo_e_on": e_on,
            "vinardo_e_off": e_off,
            "vinardo_delta_e": de,
            "vinardo_le08": le08,
        })
    df_vin = pd.DataFrame(rows)
    df_vin.to_csv(os.path.join(OUT_DIR, "vinardo_redock.csv"), index=False)

    # Unique molecule correlation
    df_u = df_vin.drop_duplicates(subset=["smiles"])
    rho_de, p_rho_de = spearmanr(df_u["vina_hp_delta_e"], df_u["vinardo_delta_e"])
    r_de, p_r_de = pearsonr(df_u["vina_hp_delta_e"], df_u["vinardo_delta_e"])
    rho_on, _ = spearmanr(df_u["vina_hp_e_on"], df_u["vinardo_e_on"])

    method_stats = {}
    cs_vals = df_vin[df_vin["method"] == "ContraSelect"]["vinardo_delta_e"].values
    for m, grp in df_vin.groupby("method"):
        vals = grp["vinardo_delta_e"].values
        p_vs_cs = float(ttest_ind(cs_vals, vals, equal_var=False)[1]) if m != "ContraSelect" else 1.0
        method_stats[m] = {
            "n": int(len(grp)),
            "vinardo_delta_e_mean": float(np.mean(vals)),
            "vinardo_delta_e_sd": float(np.std(vals, ddof=1)),
            "vinardo_e_on_mean": float(np.mean(grp["vinardo_e_on"])),
            "vinardo_e_off_mean": float(np.mean(grp["vinardo_e_off"])),
            "vinardo_le08_mean": float(np.mean(grp["vinardo_le08"])),
            "vinardo_le08_sd": float(np.std(grp["vinardo_le08"], ddof=1)),
            "p_welch_vs_cs": p_vs_cs,
        }
        print(
            f"  [Vinardo] {m:18s}: dE={method_stats[m]['vinardo_delta_e_mean']:+.3f}±{method_stats[m]['vinardo_delta_e_sd']:.3f} | "
            f"LE0.8={method_stats[m]['vinardo_le08_mean']:.3f} | p_vs_CS={p_vs_cs:.4g}",
            flush=True,
        )

    lead_vin = vin_map.get(lead_smi, (None, None, None))
    print(f"  Cross-scoring (Vina vs Vinardo, n={len(df_u)}): dE Spearman rho={rho_de:.3f} (p={p_rho_de:.2e}), Pearson r={r_de:.3f}; E_on rho={rho_on:.3f}", flush=True)
    return {
        "n_unique": int(len(df_u)),
        "spearman_rho_delta_e": float(rho_de),
        "spearman_p_delta_e": float(p_rho_de),
        "pearson_r_delta_e": float(r_de),
        "pearson_p_delta_e": float(p_r_de),
        "spearman_rho_e_on": float(rho_on),
        "lead_yzkc22_vinardo": {"e_on": lead_vin[0], "e_off": lead_vin[1], "delta_e": lead_vin[2]},
        "method_stats": method_stats,
    }


# --- Part B: 5-Species PK Orthologue Panel ---
class ChainASelect(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " " and residue.get_resname().strip() in protein_letters_3to1


def extract_ca_seq(pdb_path, chain_id=None):
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("p", pdb_path)
    model = next(struct.get_models())
    if chain_id is None:
        # pick longest protein chain
        best_c, best_len = None, -1
        for c in model:
            n = sum(1 for r in c if r.id[0] == " " and "CA" in r and r.get_resname().strip() in protein_letters_3to1)
            if n > best_len:
                best_len, best_c = n, c.id
        chain_id = best_c
    chain = model[chain_id]
    seq, atoms = [], []
    for r in chain:
        if r.id[0] == " " and "CA" in r and r.get_resname().strip() in protein_letters_3to1:
            seq.append(protein_letters_3to1[r.get_resname().strip()])
            atoms.append(r["CA"])
    return chain_id, "".join(seq), atoms, struct


def pdbqt_to_ca_seq(pdbqt_path):
    """Extract CA atoms and 1-letter sequence directly from a receptor PDBQT."""
    seq, coords = [], []
    seen = set()
    with open(pdbqt_path, "r") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                resname = line[17:20].strip()
                resseq = line[22:26].strip()
                chain = line[21]
                key = (chain, resseq)
                if key in seen or resname not in protein_letters_3to1:
                    continue
                seen.add(key)
                seq.append(protein_letters_3to1[resname])
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return "".join(seq), np.array(coords, dtype=float)


def kabsch_transform(P, Q):
    """Find R, t such that P @ R.T + t ≈ Q (aligns P onto Q)."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cQ - R @ cP
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return R, t, rmsd


def prepare_orthologue(pdb_id, label, ref_seq, ref_ca, ref_center):
    pdb_raw = os.path.join(PK_DIR, f"{pdb_id}.pdb")
    if not os.path.exists(pdb_raw):
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"  Downloading {pdb_id} ({label}) from RCSB PDB...", flush=True)
        urllib.request.urlretrieve(url, pdb_raw)

    chain_id, seq, ca_atoms, struct = extract_ca_seq(pdb_raw)
    clean_pdb = os.path.join(PK_DIR, f"{pdb_id}_chain{chain_id}.pdb")
    io = PDBIO()
    io.set_structure(struct)
    io.save(clean_pdb, ChainASelect(chain_id))

    # Sequence alignment to Human PKM2 (6TTF) to map catalytic center
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    aln = aligner.align(ref_seq, seq)[0]

    ref_idx, tgt_idx = [], []
    n_ident = 0
    for (r0, r1), (t0, t1) in zip(*aln.aligned):
        for ri, ti in zip(range(r0, r1), range(t0, t1)):
            ref_idx.append(ri)
            tgt_idx.append(ti)
            if ref_seq[ri] == seq[ti]:
                n_ident += 1
    seq_id = 100.0 * n_ident / max(len(ref_seq), len(seq))

    P_ref = ref_ca[ref_idx]
    Q_tgt = np.array([ca_atoms[i].get_coord() for i in tgt_idx], dtype=float)
    # Transform ref -> tgt so we map HUMAN_CENTER into target frame!
    R, t, rmsd = kabsch_transform(P_ref, Q_tgt)
    mapped_center = (R @ np.array(ref_center) + t).tolist()

    # Add polar hydrogens via pdbfixer in md312, then convert to pdbqt via mk_prepare_receptor.py
    fixed_pdb = os.path.join(PK_DIR, f"{pdb_id}_fixed.pdb")
    out_prefix = os.path.join(PK_DIR, f"{pdb_id}_prep")
    pdbqt_path = out_prefix + ".pdbqt"

    if not os.path.exists(pdbqt_path):
        fix_cmd = [
            "/home/ysp/.conda/envs/md312/bin/python", "-c",
            f"from pdbfixer import PDBFixer; from openmm.app import PDBFile; "
            f"f = PDBFixer('{clean_pdb}'); f.findMissingResidues(); f.missingResidues={{}}; "
            f"f.findMissingAtoms(); f.addMissingAtoms(); f.addMissingHydrogens(7.4); "
            f"PDBFile.writeFile(f.topology, f.positions, open('{fixed_pdb}', 'w'))"
        ]
        subprocess.run(fix_cmd, check=True)

        mk_cmd = [
            "/home/ysp/.conda/envs/orthoselect/bin/mk_prepare_receptor.py",
            "-i", fixed_pdb,
            "-o", out_prefix,
            "-p",
            "--allow_bad_res",
        ]
        res = subprocess.run(mk_cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(pdbqt_path):
            # Fallback: pure-Python AutoDock4 receptor PDBQT writer from fixed_pdb
            print(f"  [Info] mk_prepare_receptor fallback for {pdb_id}: {res.stderr[:120]}", flush=True)
            _simple_pdb_to_pdbqt(fixed_pdb, pdbqt_path)

    print(
        f"  Prepared {pdb_id} ({label}, chain {chain_id}): len={len(seq)}, seqID_vs_6TTF={seq_id:.1f}%, "
        f"CA_RMSD={rmsd:.2f} A, pocket_center={[round(x, 2) for x in mapped_center]}",
        flush=True,
    )
    return {
        "pdb_id": pdb_id,
        "label": label,
        "chain": chain_id,
        "length": len(seq),
        "seq_id_vs_6ttf": round(seq_id, 2),
        "ca_rmsd_vs_6ttf": round(rmsd, 2),
        "center": mapped_center,
        "pdbqt": pdbqt_path,
    }


def _simple_pdb_to_pdbqt(in_pdb, out_pdbqt):
    """Fallback AutoDock4 receptor PDBQT writer keeping polar hydrogens."""
    with open(in_pdb) as fin, open(out_pdbqt, "w") as fout:
        for line in fin:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else atom_name[0]
            if elem == "H":
                # Keep polar H (bonded to N/O/S: standard PDB naming starts with H, HN, HG, HH, HE, HZ, HD on polar)
                if atom_name.startswith(("HA", "HB", "HG1", "HG2", "HD1", "HD2", "HE1", "HE2", "HZ1")):
                    continue
                ad_type = "HD"
            elif elem == "N":
                ad_type = "NA" if atom_name in ("ND1", "NE2") else "N"
            elif elem == "O":
                ad_type = "OA"
            elif elem == "S":
                ad_type = "SA"
            elif elem == "C":
                ad_type = "C"
            else:
                ad_type = elem[:2]
            fout.write(f"{line[:54]}  1.00  0.00     0.000 {ad_type:<2s}\n")


def _dock_panel_job(args):
    rec_key, rec_pdbqt, center, mol_id, smi, seeds = args
    v = Vina(sf_name="vina", cpu=2, seed=seeds[0], verbosity=0)
    v.set_receptor(rec_pdbqt)
    v.compute_vina_maps(center=center, box_size=BOX_SIZE, force_even_voxels=True)
    energies = []
    for sd in seeds:
        pdbqt = smiles_to_pdbqt_string(smi, seed=sd)
        if pdbqt is None:
            continue
        v_s = Vina(sf_name="vina", cpu=2, seed=sd, verbosity=0)
        v_s.set_receptor(rec_pdbqt)
        v_s.compute_vina_maps(center=center, box_size=BOX_SIZE, force_even_voxels=True)
        v_s.set_ligand_from_string(pdbqt)
        v_s.dock(exhaustiveness=16, n_poses=3, max_evals=150000)
        energies.append(float(v_s.energies(n_poses=1)[0][0]))
    if not energies:
        return rec_key, mol_id, None, None
    return rec_key, mol_id, float(np.mean(energies)), float(np.std(energies, ddof=1) if len(energies) > 1 else 0.0)


def run_part_b_multispecies():
    print("\n=== Part B: 5-Species Pyruvate Kinase Orthologue Selectivity Panel ===", flush=True)
    ref_seq, ref_ca = pdbqt_to_ca_seq(HUMAN_PDBQT)

    receptors = [
        {"key": "RsPK", "label": "Fungal R. solani PK (Target)", "pdbqt": RSPK_PDBQT, "center": RSPK_CENTER, "seq_id_vs_6ttf": 52.3},
        {"key": "Human_PKM2", "label": "Human PKM2 (6TTF)", "pdbqt": HUMAN_PDBQT, "center": HUMAN_CENTER, "seq_id_vs_6ttf": 100.0},
    ]
    for pdb_id, key, label in [
        ("2VGB", "Human_PKLR", "Human Liver/RBC PKLR (2VGB)"),
        ("1PKN", "Rabbit_M1PK", "Rabbit Muscle M1-PK (1PKN)"),
        ("1PKY", "Ecoli_PykF", "E. coli PykF (1PKY)"),
    ]:
        info = prepare_orthologue(pdb_id, label, ref_seq, ref_ca, HUMAN_CENTER)
        info["key"] = key
        receptors.append(info)

    # Load candidate molecules: YZKC22, CS-1..CS-6, top-2 EVOSYNTH-Base, top-2 MolSculptor-Base
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        exp7 = json.load(f)
    df_hp = pd.read_csv(os.path.join(BASE, "results/exp4_mechanism/highprec_redock_top15.csv"))

    mols = [("YZKC22", "Lead", exp7["yzkc22_smiles"])]
    for h in exp7["top6_hits"]:
        mols.append((h["id"], "ContraSelect", h["smiles"]))
    for m_name, prefix in [("EVOSYNTH-Base", "EVO"), ("MolSculptor-Base", "MS")]:
        sub = df_hp[df_hp["method"] == m_name].sort_values("hp_delta_mean", ascending=False).head(2)
        for idx, (_, r) in enumerate(sub.iterrows(), 1):
            mols.append((f"{prefix}-{idx}", m_name, r["smiles"]))

    print(f"Docking {len(mols)} molecules x {len(receptors)} PK orthologues x 3 seeds (ex=16, max_evals=150000)...", flush=True)
    # Parallelize by (receptor, molecule) pair -> 55 jobs on 18 workers (cpu=2 each -> 36 cores)
    seeds = [2009, 2025, 2026]
    jobs = []
    for rec in receptors:
        for mol_id, grp, smi in mols:
            jobs.append((rec["key"], rec["pdbqt"], rec["center"], mol_id, smi, seeds))

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=18) as pool:
        res = pool.map(_dock_panel_job, jobs)

    # Organize into table
    mat = {}
    for rec_key, mol_id, e_mean, e_sd in res:
        mat[(mol_id, rec_key)] = (e_mean, e_sd)

    rows = []
    for mol_id, grp, smi in mols:
        row = {"id": mol_id, "group": grp, "smiles": smi}
        e_rspk = mat[(mol_id, "RsPK")][0]
        for rec in receptors:
            k = rec["key"]
            em, es = mat[(mol_id, k)]
            row[f"E_{k}"] = em
            row[f"SD_{k}"] = es
            if k != "RsPK" and em is not None and e_rspk is not None:
                row[f"dE_vs_{k}"] = em - e_rspk
        # Mean off-target selectivity across all 4 non-target species
        de_list = [row[f"dE_vs_{k}"] for k in ["Human_PKM2", "Human_PKLR", "Rabbit_M1PK", "Ecoli_PykF"] if f"dE_vs_{k}" in row]
        row["mean_offtarget_dE"] = float(np.mean(de_list))
        row["min_offtarget_dE"] = float(np.min(de_list))
        rows.append(row)
        print(
            f"  {mol_id:8s} ({grp:16s}): RsPK={e_rspk:.2f} | PKM2={row['E_Human_PKM2']:.2f} ({row['dE_vs_Human_PKM2']:+.2f}) | "
            f"PKLR={row['E_Human_PKLR']:.2f} ({row['dE_vs_Human_PKLR']:+.2f}) | "
            f"Rabbit={row['E_Rabbit_M1PK']:.2f} ({row['dE_vs_Rabbit_M1PK']:+.2f}) | "
            f"Ecoli={row['E_Ecoli_PykF']:.2f} ({row['dE_vs_Ecoli_PykF']:+.2f}) | Mean dE={row['mean_offtarget_dE']:+.2f}",
            flush=True,
        )

    df_panel = pd.DataFrame(rows)
    df_panel.to_csv(os.path.join(OUT_DIR, "multispecies_pk_panel.csv"), index=False)
    return {
        "receptors": [{k: v for k, v in r.items() if k != "pdbqt"} for r in receptors],
        "panel_rows": rows,
    }


def main():
    part_a = run_part_a_vinardo()
    part_b = run_part_b_multispecies()
    summary = {"part_a_vinardo": part_a, "part_b_multispecies_pk": part_b}
    with open(os.path.join(OUT_DIR, "exp9_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Exp 9 Complete! Saved to results/exp9_orthogonal/ ===", flush=True)


if __name__ == "__main__":
    main()
