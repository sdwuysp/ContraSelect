#!/usr/bin/env python3
"""
Exp 6: External Cross-Domain Generalization Benchmark (Human Homologous Kinases)
On-target: BIKE (PDB 4W9W) vs. Off-target: MPSK1 (PDB 2BUJ) — same selective kinase task as MolSculptor.
Downloads experimental crystal structures from RCSB PDB, extracts co-crystal ligand pocket centers,
prepares receptor PDBQTs, and evaluates ContraSelect vs. baselines across 5 random seeds.
"""
import os
import sys
import json
import time
import urllib.request
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Select

sys.path.insert(0, os.path.expanduser("~/rspk_opt"))
from src.eval.docking_oracle import DualTargetVinaOracle
from src.models.optimizers import run_optimization


class ChainASelect(Select):
    def accept_chain(self, chain):
        return chain.id == "A"

    def accept_residue(self, residue):
        return residue.id[0] == " "


def download_and_prepare_pdb(pdb_id, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    raw_pdb = os.path.join(out_dir, f"{pdb_id}_raw.pdb")
    clean_pdb = os.path.join(out_dir, f"{pdb_id}_clean.pdb")
    pdbqt_path = os.path.join(out_dir, f"{pdb_id}.pdbqt")

    if not os.path.exists(raw_pdb):
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        urllib.request.urlretrieve(url, raw_pdb)

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_id, raw_pdb)

    # Find largest organic HETATM ligand in chain A to determine binding pocket center
    best_lig_coords = None
    best_n = 0
    for model in struct:
        for chain in model:
            if chain.id != "A":
                continue
            for res in chain:
                if res.id[0].startswith("H_") and res.resname not in ("HOH", "SO4", "PO4", "GOL", "EDO", "DMS", "CL", "NA", "MG", "ZN"):
                    coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"])
                    if len(coords) > best_n:
                        best_n = len(coords)
                        best_lig_coords = coords
        break
    assert best_lig_coords is not None, f"No ligand found in {pdb_id}"
    center = best_lig_coords.mean(axis=0).tolist()

    io = PDBIO()
    io.set_structure(struct)
    io.save(clean_pdb, ChainASelect())

    # Convert clean PDB to Vina-compatible receptor PDBQT (AutoDock4 atom types)
    elem_to_ad4 = {"C": "C", "N": "N", "O": "OA", "S": "S", "P": "P", "F": "F", "CL": "Cl", "BR": "Br", "I": "I"}
    lines_out = []
    with open(clean_pdb) as f:
        for line in f:
            if line.startswith("ATOM"):
                elem = line[76:78].strip().upper()
                if elem == "H" or not elem:
                    continue
                atom_name = line[12:16].strip()
                ad4 = elem_to_ad4.get(elem, "C")
                if elem == "C" and line[17:20].strip() in ("PHE", "TYR", "TRP", "HIS") and atom_name not in ("C", "CA", "CB"):
                    ad4 = "A"
                if elem == "N" and atom_name in ("N", "ND2", "NE2", "NZ", "NH1", "NH2", "NE", "NE1"):
                    ad4 = "NA"
                base_l = line[:54].ljust(54)
                lines_out.append(f"{base_l}  1.00  0.00     0.000 {ad4:>2s}\n")
    with open(pdbqt_path, "w") as f:
        f.writelines(lines_out)
    return pdbqt_path, center


# Diverse drug-like kinase hinge-binder seed library (30 known hinge scaffolds & kinase fragments)
KINASE_SEEDS = [
    "CN1CCN(c2ccc(Nc3nccc(-c4cn(C)nc4C)n3)cc2)CC1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "Nc1ncnc2c1c(-c1ccc(Oc3ccccc3)cc1)cn2C1CCCC1",
    "Cn1cc(-c2ccc3c(c2)nc(N)n3C)cn1",
    "Fc1ccc(-c2nc(-c3ccncc3)c[nH]2)cc1",
    "Cc1cnc(Nc2ccc(OCCN3CCCC3)cc2)nc1Nc1cccc(F)c1",
    "O=C(Nc1ccc(Cl)c(C(F)(F)F)c1)Nc1ccc(-c2ccncc2)cc1",
    "COc1ccc(-c2cnc3[nH]ccc3c2)cc1",
    "Cc1cc(-c2ccc3[nH]ncc3c2)ccn1",
    "Nc1nccc(-c2cn(C3CCCC3)nc2-c2ccc(F)cc2)n1",
    "COc1cc(Nc2ncc(Cl)c(Nc3ccccc3C(=O)NC)n2)ccc1N1CCOCC1",
    "Cc1ccc(-n2nc(C(C)(C)C)cc2NC(=O)Nc2ccc(OCCN3CCOCC3)c3ccccc23)cc1",
    "O=c1[nH]c2ccc(F)cc2c2c1c1ccccc1[nH]2",
    "Cc1[nH]c(-c2ccc(F)cc2)c(C(=O)NCC2CCNCC2)c1C",
    "Cn1cnc2c(Nc3ccc(Br)cc3F)ncnc21",
    "COc1ccc(Nc2ncnc3cc(OC)c(OC)cc23)cc1",
    "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1-c1ccc2nc[nH]c2c1",
    "Nc1nc(Nc2ccc(F)cc2)nc2c1cnn2C1CCCC1",
    "Fc1ccc(Nc2nccc(-c3ccncc3)n2)cc1Cl",
    "Cc1nc(Nc2ccc(Cl)cc2)nc2c1ccn2C",
    "COc1ccc(-c2nnc3c(N)ncnc23)cc1",
    "O=C(Nc1cccc(F)c1)c1ccc(-c2ccncc2)s1",
    "Cc1cc(Nc2ncc(F)c(-c3ccc(OC)cc3)n2)n[nH]1",
]


def main():
    t0 = time.time()
    base = os.path.expanduser("~/rspk_opt")
    ext_dir = os.path.join(base, "dataset/external_bike_mpsk1")
    out_dir = os.path.join(base, "results/exp6_external")
    os.makedirs(out_dir, exist_ok=True)

    bike_pdbqt, bike_c = download_and_prepare_pdb("4W9W", ext_dir)
    mpsk_pdbqt, mpsk_c = download_and_prepare_pdb("2BUJ", ext_dir)
    print(f"BIKE (4W9W) center: {np.round(bike_c, 2)} | MPSK1 (2BUJ) center: {np.round(mpsk_c, 2)}", flush=True)

    oracle = DualTargetVinaOracle(
        on_receptor=bike_pdbqt, on_center=bike_c,
        off_receptor=mpsk_pdbqt, off_center=mpsk_c,
        box_size=[22.0, 22.0, 22.0],
        cache_db=os.path.join(base, "results/bike_mpsk1_vina_cache.sqlite"),
        n_workers=24, cpu_per_worker=1, vina_seed=2009, exhaustiveness=4,
    )
    oracle.start()

    # Dock initial 24 kinase seeds
    init_res = oracle.dock_batch(KINASE_SEEDS)
    init_rows = []
    for s, (eo, ef, _, _) in zip(KINASE_SEEDS, init_res):
        if eo is not None and ef is not None:
            init_rows.append({"smiles": s, "e_on": eo, "e_off": ef})
    df_init = pd.DataFrame(init_rows)
    df_init.to_csv(os.path.join(out_dir, "kinase_seeds_docked.csv"), index=False)
    print(f"Docked {len(df_init)} kinase seeds. Mean BIKE={df_init['e_on'].mean():.2f}, MPSK1={df_init['e_off'].mean():.2f}, dE={(df_init['e_off']-df_init['e_on']).mean():+.2f}", flush=True)

    methods = ["Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect"]
    seeds = [42, 123, 456, 789, 2026]
    rows = []
    for sd in seeds:
        for m in methods:
            print(f">>> [Ext BIKE/MPSK1] {m} | seed={sd}", flush=True)
            res = run_optimization(
                method=m, oracle=oracle, init_df=df_init, pheno_ensemble=None,
                seed=sd, budget=150, batch_size=30, alpha=0.80, kappa=0.25,
                on_thresh=-7.5, hit_on_thresh=-8.0, hit_delta_thresh=1.5, use_pheno=False,
            )
            met = res["metrics"]
            rows.append(met)
            print(f"    DONE {m} s={sd} | Top25 dE={met['top25_delta_e']:+.3f} | LE={met['top25_le_alpha']:.3f} | HV={met['hypervolume_3d']:.4f} | Hits={met['n_strict_hits']}", flush=True)

    oracle.close()
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "exp6_bike_mpsk1_runs.csv"), index=False)
    print(f"=== EXP 6 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
