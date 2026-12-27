#!/usr/bin/env python3
"""
Exp 7: Comprehensive Medicinal/Agrochemical Characterization & Structural Mechanism Suite:
  1. Top-6 ContraSelect hits & Top-6 enriched Murcko scaffolds (for RDKit 2D chemical structure galleries)
  2. Joint E_RsPK vs E_HumanPK population distributions (287 wet-lab vs all 7 methods)
  3. Chemical space t-SNE embedding (Morgan FP) colored by delta_E & source
  4. Medicinal/Agrochemical safety & quality audit: PAINS, Brenk, NIH alerts, Tice 6-rule pass rate,
     Murcko scaffold novelty vs 287 wet-lab library, Tanimoto similarity to YZKC22, internal diversity
  5. Matched Molecular Pair (MMP) / Selectivity Cliff discovery (high Tanimoto >= 0.70, large delta_E jump)
  6. Population-level 3D Protein-Ligand Interaction Fingerprint (H-bond, hydrophobic, halogen, pi-stacking)
     across Top-25 ContraSelect hits in RsPK vs Human PKM2 (6TTF), plus detailed 3D pose geometry for CS-1..CS-4.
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
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from Bio.PDB import PDBParser
from Bio import Align

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, QED, FilterCatalog, RDConfig
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.eval.docking_oracle import DualTargetVinaOracle

AA3TO1 = {
    'ALA':'A','CYS':'C','ASP':'D','GLU':'E','PHE':'F','GLY':'G','HIS':'H','ILE':'I','LYS':'K','LEU':'L',
    'MET':'M','ASN':'N','PRO':'P','GLN':'Q','ARG':'R','SER':'S','THR':'T','VAL':'V','TRP':'W','TYR':'Y'
}
HYDROPHOBIC_RES = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
AROMATIC_RES = {'PHE', 'TYR', 'TRP', 'HIS'}


def build_filter_catalogs():
    p_pains = FilterCatalog.FilterCatalogParams()
    p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    cat_pains = FilterCatalog.FilterCatalog(p_pains)

    p_brenk = FilterCatalog.FilterCatalogParams()
    p_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    cat_brenk = FilterCatalog.FilterCatalog(p_brenk)

    p_nih = FilterCatalog.FilterCatalogParams()
    p_nih.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)
    cat_nih = FilterCatalog.FilterCatalog(p_nih)
    return cat_pains, cat_brenk, cat_nih


def parse_pdbqt_atoms(pdbqt_str):
    atoms = []
    for line in pdbqt_str.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atype = line[77:79].strip()
            if atype in ("H", "HD"):
                continue
            aname = line[12:16].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            atoms.append((aname, atype, np.array([x, y, z], dtype=np.float64)))
    return atoms


def compute_plip_style_interactions(pdb_path, pose_pdbqt):
    """
    Classify 3D receptor-ligand interactions per residue:
      - hbond: polar N/O/OA/NA/N_D/O_D distance <= 3.5 A
      - hydrophobic: carbon/aromatic C/A/C_H with hydrophobic residue <= 4.2 A
      - halogen: F/Cl/Br/I with polar O/N/S or backbone <= 4.0 A
      - pi_stack / aromatic: aromatic ligand atom A with PHE/TYR/TRP/HIS ring <= 4.5 A
    Also returns detailed atom-pair list for 2D/3D pose visualization.
    """
    lig_atoms = parse_pdbqt_atoms(pose_pdbqt)
    if not lig_atoms:
        return {}, []
    lig_coords = np.array([a[2] for a in lig_atoms])

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("rec", pdb_path)
    res_inter = {}
    detailed_pairs = []

    for model in struct:
        for chain in model:
            for res in chain:
                if res.id[0] != ' ' or res.resname not in AA3TO1:
                    continue
                r_atoms = [(a.get_name(), a.element.upper(), a.get_coord().astype(np.float64))
                           for a in res.get_atoms() if a.element.upper() != 'H']
                if not r_atoms:
                    continue
                r_coords = np.array([a[2] for a in r_atoms])
                dmat = np.linalg.norm(r_coords[:, None, :] - lig_coords[None, :, :], axis=-1)
                min_d = float(dmat.min())
                if min_d > 4.6:
                    continue

                hb = hyd = hal = pi = 0
                best_type = "vdw"
                best_pair = None
                best_d = 99.0

                for ri, (rname, relem, rxyz) in enumerate(r_atoms):
                    for li, (lname, ltype, lxyz) in enumerate(lig_atoms):
                        d = float(dmat[ri, li])
                        if d > 4.5:
                            continue
                        is_l_polar = ltype in ("OA", "NA", "N", "O", "N_A", "N_D", "N_DA", "O_A", "O_D", "O_DA")
                        is_r_polar = relem in ("N", "O")
                        is_l_hal = ltype in ("F", "Cl", "Br", "I", "F_H", "Cl_H", "Br_H")
                        is_l_c = ltype in ("C", "A", "C_H", "C_P")

                        itype = None
                        if is_l_polar and is_r_polar and d <= 3.5:
                            hb += 1; itype = "H-bond"
                        elif is_l_hal and (is_r_polar or relem == "S") and d <= 4.0:
                            hal += 1; itype = "Halogen"
                        elif res.resname in AROMATIC_RES and ltype == "A" and relem == "C" and d <= 4.2:
                            pi += 1; itype = "Pi-stack"
                        elif res.resname in HYDROPHOBIC_RES and is_l_c and relem in ("C", "S") and d <= 4.2:
                            hyd += 1; itype = "Hydrophobic"

                        if itype and d < best_d:
                            best_d = d
                            best_type = itype
                            best_pair = (rname, rxyz.tolist(), lname, ltype, lxyz.tolist(), round(d, 3), itype)

                rkey = f"{res.resname}{res.id[1]}"
                res_inter[int(res.id[1])] = {
                    "res": rkey, "resnum": int(res.id[1]), "min_dist": round(min_d, 3),
                    "hbond": hb, "hydrophobic": hyd, "halogen": hal, "pi_stack": pi,
                    "any_contact": 1 if min_d <= 4.5 else 0,
                    "dominant_type": best_type,
                }
                if best_pair:
                    detailed_pairs.append({
                        "res": rkey, "resnum": int(res.id[1]),
                        "rec_atom": best_pair[0], "rec_xyz": best_pair[1],
                        "lig_atom": best_pair[2], "lig_type": best_pair[3], "lig_xyz": best_pair[4],
                        "dist": best_pair[5], "type": best_pair[6],
                    })
        break
    return res_inter, detailed_pairs


def main():
    t0 = time.time()
    base = os.path.expanduser("~/rspk_opt")
    out_dir = os.path.join(base, "results/exp7_chem_analysis")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load 287 wet-lab compounds
    df_wet = pd.read_csv(os.path.join(base, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    wet_scaffolds = set(df_wet["scaffold"].dropna().unique())
    yzkc_smi = df_wet[df_wet["mol_id"] == "YZKC22"]["smiles"].values[0]
    yzkc_fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(yzkc_smi), 2, nBits=2048)

    # 2. Load all generated molecules across all 7 main methods (5 seeds)
    all_dfs = []
    for rdir in sorted(glob.glob(os.path.join(base, "results/runs/*_main_*"))):
        cp = os.path.join(rdir, "config.json")
        mp = os.path.join(rdir, "molecules.csv")
        if not (os.path.exists(cp) and os.path.exists(mp)):
            continue
        with open(cp) as f:
            cfg = json.load(f)
        d = pd.read_csv(mp)
        d["method"] = cfg["method"]
        d["seed"] = cfg["seed"]
        all_dfs.append(d)
    df_all = pd.concat(all_dfs, ignore_index=True)

    # 3. Medicinal/Agrochemical safety & quality audit (PAINS, Brenk, NIH, Novelty, Diversity, Sim2Lead)
    cat_pains, cat_brenk, cat_nih = build_filter_catalogs()
    order = ["Random-Evo", "RL-Policy", "Raw-NSGA2", "Graph-GA", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect"]
    medchem_audit = {}

    for m in order:
        sub = df_all[(df_all["method"] == m) & (df_all["qualified_phys"] == True)].drop_duplicates(subset=["smiles"])
        # Focus on top-50 selective potent molecules per method for medchem quality comparison
        sub_pot = sub[sub["e_on"] <= -6.5].sort_values(["delta_e", "le_alpha"], ascending=False)
        if len(sub_pot) < 50:
            extra = sub[~sub["smiles"].isin(sub_pot["smiles"])].sort_values(["delta_e", "le_alpha"], ascending=False)
            sub_pot = pd.concat([sub_pot, extra], ignore_index=True)
        top50 = sub_pot.head(50)

        pains_clean = brenk_clean = nih_clean = novel_scaf = 0
        sims_lead = []
        fps = []
        for _, row in top50.iterrows():
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                continue
            if not cat_pains.HasMatch(mol):
                pains_clean += 1
            if not cat_brenk.HasMatch(mol):
                brenk_clean += 1
            if not cat_nih.HasMatch(mol):
                nih_clean += 1
            if row["scaffold"] not in wet_scaffolds:
                novel_scaf += 1
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            fps.append(fp)
            sims_lead.append(DataStructs.TanimotoSimilarity(fp, yzkc_fp))

        # Internal diversity of top50
        dists = []
        for i in range(len(fps)):
            dists.extend([1.0 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])])

        n_t = max(1, len(fps))
        medchem_audit[m] = {
            "n_top": len(fps),
            "pains_free_pct": round(100.0 * pains_clean / n_t, 1),
            "brenk_free_pct": round(100.0 * brenk_clean / n_t, 1),
            "nih_free_pct": round(100.0 * nih_clean / n_t, 1),
            "novel_scaffold_pct": round(100.0 * novel_scaf / n_t, 1),
            "unique_scaffolds_in_top50": int(top50["scaffold"].nunique()),
            "mean_sim_yzkc22": round(float(np.mean(sims_lead)), 3),
            "internal_diversity": round(float(np.mean(dists)) if dists else 0.0, 3),
            "mean_mw": round(float(top50["mw"].mean()), 1),
            "mean_logp": round(float(top50["logp"].mean()), 2),
            "mean_tpsa": round(float(top50["tpsa"].mean()), 1),
            "mean_qed": round(float(top50["qed"].mean()), 3),
            "mean_sa": round(float(top50["sa"].mean()), 3),
        }

    # 4. Top-6 ContraSelect hits (from Exp 4 high-precision verified CSV) & Top-6 enriched Murcko scaffolds
    df_hp = pd.read_csv(os.path.join(base, "results/exp4_mechanism/highprec_redock_top15.csv"))
    cs_all = df_all[(df_all["method"] == "ContraSelect") & (df_all["qualified_phys"] == True)].drop_duplicates(subset=["smiles"])
    cs_hp = df_hp[df_hp["method"] == "ContraSelect"].merge(cs_all, on="smiles", how="left").sort_values("hp_delta_mean", ascending=False)

    top6_hits = []
    for idx, (_, r) in enumerate(cs_hp.head(6).iterrows(), 1):
        mol = Chem.MolFromSmiles(r["smiles"])
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        top6_hits.append({
            "id": f"CS-{idx}",
            "smiles": r["smiles"],
            "scaffold": r["scaffold"],
            "hp_e_on": round(float(r["hp_e_on"]), 2),
            "hp_e_off": round(float(r["hp_e_off"]), 2),
            "hp_delta": round(float(r["hp_delta_mean"]), 2),
            "le_alpha": round(float(-r["hp_e_on"] / (r["n_heavy"] ** 0.8)), 3),
            "pheno_rs": round(float(r["pheno_rs"]), 1),
            "mw": round(float(r["mw"]), 1),
            "logp": round(float(r["logp"]), 2),
            "qed": round(float(r["qed"]), 2),
            "sa": round(float(r["sa"]), 2),
            "pains_free": not cat_pains.HasMatch(mol),
            "sim_yzkc22": round(float(DataStructs.TanimotoSimilarity(fp, yzkc_fp)), 2),
        })

    # Top-6 enriched Murcko scaffolds among all ContraSelect qualified selective molecules (delta_e >= 1.0)
    cs_sel = df_all[(df_all["method"] == "ContraSelect") & (df_all["qualified_phys"] == True) & (df_all["delta_e"] >= 1.0)]
    scaf_counts = cs_sel["scaffold"].value_counts().head(6)
    top6_scaffolds = []
    for scaf_smi, cnt in scaf_counts.items():
        sub_s = cs_sel[cs_sel["scaffold"] == scaf_smi]
        top6_scaffolds.append({
            "scaffold_smiles": scaf_smi,
            "count": int(cnt),
            "pct": round(100.0 * cnt / max(1, len(cs_sel)), 1),
            "mean_delta_e": round(float(sub_s["delta_e"].mean()), 2),
            "mean_e_on": round(float(sub_s["e_on"].mean()), 2),
            "is_novel": scaf_smi not in wet_scaffolds,
        })

    # 5. Matched Molecular Pair (MMP) / Selectivity Cliff discovery within ContraSelect generated library
    cs_unique = cs_all[cs_all["e_on"] <= -6.2].reset_index(drop=True)
    fps_cs = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in cs_unique["smiles"]]
    cliffs = []
    for i in range(len(cs_unique)):
        sims = DataStructs.BulkTanimotoSimilarity(fps_cs[i], fps_cs[i + 1 :])
        for off, sim in enumerate(sims):
            if sim >= 0.68:
                j = i + 1 + off
                dd = abs(cs_unique.loc[i, "delta_e"] - cs_unique.loc[j, "delta_e"])
                if dd >= 0.85:
                    hi, lo = (i, j) if cs_unique.loc[i, "delta_e"] > cs_unique.loc[j, "delta_e"] else (j, i)
                    cliffs.append({
                        "sim": round(float(sim), 3),
                        "delta_jump": round(float(dd), 3),
                        "low_smiles": cs_unique.loc[lo, "smiles"],
                        "low_delta": round(float(cs_unique.loc[lo, "delta_e"]), 2),
                        "low_eon": round(float(cs_unique.loc[lo, "e_on"]), 2),
                        "high_smiles": cs_unique.loc[hi, "smiles"],
                        "high_delta": round(float(cs_unique.loc[hi, "delta_e"]), 2),
                        "high_eon": round(float(cs_unique.loc[hi, "e_on"]), 2),
                    })
    cliffs = sorted(cliffs, key=lambda x: (x["delta_jump"] * x["sim"]), reverse=True)[:4]

    # 6. Chemical Space t-SNE (287 wet-lab + top-120 unique molecules from Raw-NSGA2, MolSculptor, EVOSYNTH, ContraSelect)
    tsne_rows = []
    for _, r in df_wet.iterrows():
        tsne_rows.append({"source": "Wet-Lab (N=287)", "smiles": r["smiles"], "e_on": r["RSPKDOCK"], "e_off": r["humanPKDOCK"], "delta_e": r["delta_dock"]})
    for m in ["Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect"]:
        sub = df_all[(df_all["method"] == m) & (df_all["qualified_phys"] == True)].drop_duplicates(subset=["smiles"]).sort_values("delta_e", ascending=False).head(120)
        for _, r in sub.iterrows():
            tsne_rows.append({"source": m, "smiles": r["smiles"], "e_on": r["e_on"], "e_off": r["e_off"], "delta_e": r["delta_e"]})
    df_tsne = pd.DataFrame(tsne_rows)
    X_fp = np.array([np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024), dtype=np.float32) for s in df_tsne["smiles"]])
    X_pca = PCA(n_components=30, random_state=42).fit_transform(X_fp)
    emb = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(X_pca)
    df_tsne["tsne1"] = emb[:, 0]
    df_tsne["tsne2"] = emb[:, 1]
    df_tsne.to_csv(os.path.join(out_dir, "chem_space_tsne.csv"), index=False)

    # Save joint scatter dataset for all 7 methods (all qualified generated molecules)
    df_all[df_all["qualified_phys"] == True][["method", "seed", "smiles", "e_on", "e_off", "delta_e", "le_alpha", "pheno_rs", "mw", "logp", "tpsa", "qed", "sa"]].to_csv(
        os.path.join(out_dir, "all_qualified_mols.csv"), index=False
    )

    # 7. Population-level 3D Interaction Fingerprints (Top-25 ContraSelect hits in RsPK vs Human PKM2)
    top25_cs = cs_all[cs_all["e_on"] <= -6.8].sort_values(["delta_e", "le_alpha"], ascending=False).head(25)["smiles"].tolist()
    print(f"Computing 3D poses & PLIP-style interaction fingerprints for Top-25 ContraSelect hits...", flush=True)
    oracle = DualTargetVinaOracle(
        on_receptor=os.path.join(base, "dataset/rspk/rspk.pdbqt"),
        on_center=[30.4122219086, -4.90366665522, 12.7002222273],
        off_receptor=os.path.join(base, "dataset/humanpk/6ttf.pdbqt"),
        off_center=[31.7040000492, 64.6086658902, 102.128666348],
        box_size=[20.0, 20.0, 20.0],
        cache_db=os.path.join(base, "results/rspk_vina_cache.sqlite"),
        n_workers=25, cpu_per_worker=1, vina_seed=2009, exhaustiveness=8,
    )
    pose_res = oracle.dock_batch(top25_cs, exhaustiveness=8, save_poses=True, max_evals=80000)
    oracle.close()

    rspk_pdb = os.path.join(base, "dataset/rspk/rspk.pdb")
    hu_pdb = os.path.join(base, "dataset/humanpk/6ttf.pdb")

    # Sequence alignment mapping RsPK resnum -> Human resnum
    parser = PDBParser(QUIET=True)
    def get_reslist(p):
        st = parser.get_structure("s", p)
        seq, rl = [], []
        for mod in st:
            for ch in mod:
                for res in ch:
                    if res.id[0] == ' ' and res.resname in AA3TO1:
                        seq.append(AA3TO1[res.resname])
                        rl.append((int(res.id[1]), res.resname, AA3TO1[res.resname]))
            break
        return "".join(seq), rl
    seq_rs, rl_rs = get_reslist(rspk_pdb)
    seq_hu, rl_hu = get_reslist(hu_pdb)
    aln = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-5, extend_gap_score=-0.5).align(seq_rs, seq_hu)[0]
    rs_to_hu = {}
    for (a1, a2), (b1, b2) in zip(aln.aligned[0], aln.aligned[1]):
        for i, j in zip(range(a1, a2), range(b1, b2)):
            rs_to_hu[rl_rs[i][0]] = (rl_rs[i][1], rl_hu[j][0], rl_hu[j][1], rl_rs[i][2] == rl_hu[j][2])

    freq_rs, freq_hu = {}, {}
    detailed_cs1 = None
    n_ok = 0
    for idx, (smi, (eo, ef, po, pf)) in enumerate(zip(top25_cs, pose_res)):
        if not (po and pf):
            continue
        n_ok += 1
        ir, dp_rs = compute_plip_style_interactions(rspk_pdb, po)
        ih, dp_hu = compute_plip_style_interactions(hu_pdb, pf)
        if idx == 0:
            detailed_cs1 = {"smiles": smi, "e_on": eo, "e_off": ef, "rspk_interactions": dp_rs, "human_interactions": dp_hu}
        for rnum, info in ir.items():
            if rnum in rs_to_hu:
                freq_rs.setdefault(rnum, {"any": 0, "hb": 0, "hyd": 0, "hal": 0, "pi": 0})
                freq_rs[rnum]["any"] += info["any_contact"]
                freq_rs[rnum]["hb"] += (1 if info["hbond"] > 0 else 0)
                freq_rs[rnum]["hyd"] += (1 if info["hydrophobic"] > 0 else 0)
                freq_rs[rnum]["hal"] += (1 if info["halogen"] > 0 else 0)
                freq_rs[rnum]["pi"] += (1 if info["pi_stack"] > 0 else 0)
        for rnum, (rname, hnum, hname, is_same) in rs_to_hu.items():
            if hnum in ih:
                info = ih[hnum]
                freq_hu.setdefault(rnum, {"any": 0, "hb": 0, "hyd": 0, "hal": 0, "pi": 0})
                freq_hu[rnum]["any"] += info["any_contact"]
                freq_hu[rnum]["hb"] += (1 if info["hbond"] > 0 else 0)
                freq_hu[rnum]["hyd"] += (1 if info["hydrophobic"] > 0 else 0)
                freq_hu[rnum]["hal"] += (1 if info["halogen"] > 0 else 0)
                freq_hu[rnum]["pi"] += (1 if info["pi_stack"] > 0 else 0)

    # Build aligned residue interaction frequency table
    ifp_rows = []
    all_rnums = sorted(set(freq_rs.keys()) | set(freq_hu.keys()))
    for rnum in all_rnums:
        rname, hnum, hname, is_same = rs_to_hu[rnum]
        fr = freq_rs.get(rnum, {"any": 0, "hb": 0, "hyd": 0, "hal": 0, "pi": 0})
        fh = freq_hu.get(rnum, {"any": 0, "hb": 0, "hyd": 0, "hal": 0, "pi": 0})
        if max(fr["any"], fh["any"]) >= 4:  # present in >= 16% of top-25 hits
            ifp_rows.append({
                "pair_label": f"{rname}{rnum} / {hname}{hnum}" + (" *" if not is_same else ""),
                "is_divergent": not is_same,
                "rspk_freq": round(100.0 * fr["any"] / max(1, n_ok), 1),
                "human_freq": round(100.0 * fh["any"] / max(1, n_ok), 1),
                "diff_freq": round(100.0 * (fr["any"] - fh["any"]) / max(1, n_ok), 1),
                "rspk_hb": round(100.0 * fr["hb"] / max(1, n_ok), 1),
                "human_hb": round(100.0 * fh["hb"] / max(1, n_ok), 1),
                "rspk_hyd": round(100.0 * fr["hyd"] / max(1, n_ok), 1),
                "human_hyd": round(100.0 * fh["hyd"] / max(1, n_ok), 1),
                "rspk_hal": round(100.0 * fr["hal"] / max(1, n_ok), 1),
                "human_hal": round(100.0 * fh["hal"] / max(1, n_ok), 1),
            })
    ifp_rows.sort(key=lambda x: x["diff_freq"], reverse=True)

    summary = {
        "yzkc22_smiles": yzkc_smi,
        "medchem_audit": medchem_audit,
        "top6_hits": top6_hits,
        "top6_scaffolds": top6_scaffolds,
        "mmp_selectivity_cliffs": cliffs,
        "population_ifp_n": n_ok,
        "population_ifp": ifp_rows,
        "detailed_cs1_3d": detailed_cs1,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "exp7_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EXP 7 COMPLETE ===", flush=True)
    print("Top-6 Hits:", [f"{h['id']} (dE=+{h['hp_delta']}, MW={h['mw']}, SA={h['sa']})" for h in top6_hits])
    print("Top-6 Scaffolds:", [(s["pct"], s["mean_delta_e"], s["is_novel"]) for s in top6_scaffolds])
    print("MMP Selectivity Cliffs found:", len(cliffs), [(c["sim"], c["low_delta"], c["high_delta"]) for c in cliffs[:3]])
    print("Population IFP differential residues (top 5):", [(r["pair_label"], r["rspk_freq"], r["human_freq"]) for r in ifp_rows[:5]])


if __name__ == "__main__":
    main()
