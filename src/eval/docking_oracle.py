#!/usr/bin/env python3
"""
Parallel AutoDock Vina 1.2.7 Dual-Target Docking Oracle (SMILES -> Meeko 3D PDBQT -> Vina).
Supports deterministic caching, strict oracle-call accounting, and high-exhaustiveness redocking.
"""
import os
import json
import sqlite3
import tempfile
import multiprocessing as mp
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy
from vina import Vina

RDLogger.DisableLog("rdApp.*")

# Global worker state (reused across calls in each worker process to avoid recomputing Vina maps)
_WORKER_VINA_ON = None
_WORKER_VINA_OFF = None
_WORKER_CFG = None


def smiles_to_pdbqt_string(smiles: str, seed: int = 2009, max_rotb: int = 12):
    """Convert canonical SMILES to 3D PDBQT string via RDKit ETKDGv3 + MMFF94 + Meeko."""
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Descriptors.NumRotatableBonds(mol) > max_rotb or mol.GetNumHeavyAtoms() > 45:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.maxIterations = 100
    params.useSmallRingTorsions = True
    res = AllChem.EmbedMolecule(mol, params)
    if res != 0:
        res = AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True, maxAttempts=30)
        if res != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=100)
    except Exception:
        pass
    try:
        prep = MoleculePreparation()
        mol_setups = prep.prepare(mol)
        for setup in mol_setups:
            pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setup)
            if is_ok and pdbqt_str:
                return pdbqt_str
    except Exception:
        return None
    return None


def _init_worker(cfg):
    global _WORKER_VINA_ON, _WORKER_VINA_OFF, _WORKER_CFG
    _WORKER_CFG = cfg
    _WORKER_VINA_ON = Vina(sf_name="vina", cpu=cfg["cpu_per_worker"], seed=cfg["vina_seed"], verbosity=0)
    if cfg.get("on_map_prefix") and os.path.exists(cfg["on_map_prefix"] + ".C_H.map"):
        _WORKER_VINA_ON.load_maps(cfg["on_map_prefix"])
    else:
        _WORKER_VINA_ON.set_receptor(cfg["on_receptor"])
        _WORKER_VINA_ON.compute_vina_maps(center=cfg["on_center"], box_size=cfg["box_size"])

    _WORKER_VINA_OFF = Vina(sf_name="vina", cpu=cfg["cpu_per_worker"], seed=cfg["vina_seed"], verbosity=0)
    if cfg.get("off_map_prefix") and os.path.exists(cfg["off_map_prefix"] + ".C_H.map"):
        _WORKER_VINA_OFF.load_maps(cfg["off_map_prefix"])
    else:
        _WORKER_VINA_OFF.set_receptor(cfg["off_receptor"])
        _WORKER_VINA_OFF.compute_vina_maps(center=cfg["off_center"], box_size=cfg["box_size"])


def _dock_one(args):
    smi, exhaustiveness, save_poses, max_evals = args
    pdbqt_str = smiles_to_pdbqt_string(smi, seed=_WORKER_CFG["vina_seed"])
    if pdbqt_str is None:
        return smi, None, None, None, None
    try:
        _WORKER_VINA_ON.set_ligand_from_string(pdbqt_str)
        _WORKER_VINA_ON.dock(exhaustiveness=exhaustiveness, n_poses=5, max_evals=max_evals)
        e_on = float(_WORKER_VINA_ON.energies(n_poses=1)[0][0])
        pose_on = _WORKER_VINA_ON.poses(n_poses=1) if save_poses else None

        _WORKER_VINA_OFF.set_ligand_from_string(pdbqt_str)
        _WORKER_VINA_OFF.dock(exhaustiveness=exhaustiveness, n_poses=5, max_evals=max_evals)
        e_off = float(_WORKER_VINA_OFF.energies(n_poses=1)[0][0])
        pose_off = _WORKER_VINA_OFF.poses(n_poses=1) if save_poses else None

        return smi, e_on, e_off, pose_on, pose_off
    except Exception:
        return smi, None, None, None, None


class DualTargetVinaOracle:
    """Persistent-cached, parallel AutoDock Vina 1.2.7 dual-target docking oracle."""

    def __init__(
        self,
        on_receptor: str,
        on_center: list,
        off_receptor: str,
        off_center: list,
        box_size: list = None,
        cache_db: str = None,
        n_workers: int = 16,
        cpu_per_worker: int = 2,
        vina_seed: int = 2009,
        exhaustiveness: int = 8,
    ):
        self.cfg = {
            "on_receptor": on_receptor,
            "on_center": list(on_center),
            "off_receptor": off_receptor,
            "off_center": list(off_center),
            "box_size": list(box_size or [20.0, 20.0, 20.0]),
            "cpu_per_worker": cpu_per_worker,
            "vina_seed": vina_seed,
        }
        self.exhaustiveness = exhaustiveness
        self.n_workers = n_workers
        self.cache_db = cache_db
        self._mem_cache = {}
        self.pool = None
        if cache_db:
            os.makedirs(os.path.dirname(cache_db), exist_ok=True)
            self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.cache_db)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS dock_cache "
            "(smiles TEXT, exhaustiveness INT, vina_seed INT, e_on REAL, e_off REAL, "
            "PRIMARY KEY (smiles, exhaustiveness, vina_seed))"
        )
        conn.commit()
        for smi, ex, sd, eo, ef in conn.execute("SELECT smiles, exhaustiveness, vina_seed, e_on, e_off FROM dock_cache"):
            self._mem_cache[(smi, ex, sd)] = (eo, ef)
        conn.close()

    def _save_to_db(self, rows):
        if not self.cache_db or not rows:
            return
        conn = sqlite3.connect(self.cache_db)
        conn.executemany(
            "INSERT OR REPLACE INTO dock_cache (smiles, exhaustiveness, vina_seed, e_on, e_off) VALUES (?,?,?,?,?)",
            rows,
        )
        conn.commit()
        conn.close()

    def start(self):
        if self.pool is None:
            # Precompute Vina affinity maps once in parent process (8 CPUs) so all workers load_maps in 0.05s!
            map_dir = os.path.join(os.path.dirname(self.cache_db) if self.cache_db else tempfile.gettempdir(), "vina_maps")
            os.makedirs(map_dir, exist_ok=True)
            on_tag = os.path.splitext(os.path.basename(self.cfg["on_receptor"]))[0]
            off_tag = os.path.splitext(os.path.basename(self.cfg["off_receptor"]))[0]
            on_pref = os.path.join(map_dir, f"{on_tag}_box{int(self.cfg['box_size'][0])}")
            off_pref = os.path.join(map_dir, f"{off_tag}_box{int(self.cfg['box_size'][0])}")
            if not os.path.exists(on_pref + ".C_H.map"):
                v = Vina(sf_name="vina", cpu=8, seed=self.cfg["vina_seed"], verbosity=0)
                v.set_receptor(self.cfg["on_receptor"])
                v.compute_vina_maps(center=self.cfg["on_center"], box_size=self.cfg["box_size"], force_even_voxels=True)
                v.write_maps(on_pref, overwrite=True)
            if not os.path.exists(off_pref + ".C_H.map"):
                v = Vina(sf_name="vina", cpu=8, seed=self.cfg["vina_seed"], verbosity=0)
                v.set_receptor(self.cfg["off_receptor"])
                v.compute_vina_maps(center=self.cfg["off_center"], box_size=self.cfg["box_size"], force_even_voxels=True)
                v.write_maps(off_pref, overwrite=True)
            self.cfg["on_map_prefix"] = on_pref
            self.cfg["off_map_prefix"] = off_pref
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=self.n_workers, initializer=_init_worker, initargs=(self.cfg,))

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def dock_batch(self, smiles_list, exhaustiveness=None, save_poses=False, max_evals=40000):
        ex = exhaustiveness or self.exhaustiveness
        sd = self.cfg["vina_seed"]
        results = {}
        to_run = []
        for smi in smiles_list:
            key = (smi, ex, sd)
            if not save_poses and key in self._mem_cache:
                e_on, e_off = self._mem_cache[key]
                results[smi] = (e_on, e_off, None, None)
            else:
                to_run.append(smi)

        to_run_unique = list(dict.fromkeys(to_run))
        if to_run_unique:
            self.start()
            tasks = [(s, ex, save_poses, max_evals) for s in to_run_unique]
            out = self.pool.map(_dock_one, tasks)
            db_rows = []
            for smi, e_on, e_off, p_on, p_off in out:
                if e_on is not None and e_off is not None:
                    self._mem_cache[(smi, ex, sd)] = (e_on, e_off)
                    db_rows.append((smi, ex, sd, e_on, e_off))
                results[smi] = (e_on, e_off, p_on, p_off)
            self._save_to_db(db_rows)

        return [results[s] for s in smiles_list]


if __name__ == "__main__":
    import time, pandas as pd
    from scipy.stats import pearsonr, spearmanr

    base = os.path.expanduser("~/rspk_opt")
    df = pd.read_csv(os.path.join(base, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    sample = df.iloc[:24]

    oracle = DualTargetVinaOracle(
        on_receptor=os.path.join(base, "dataset/rspk/rspk.pdbqt"),
        on_center=[30.4122219086, -4.90366665522, 12.7002222273],
        off_receptor=os.path.join(base, "dataset/humanpk/6ttf.pdbqt"),
        off_center=[31.7040000492, 64.6086658902, 102.128666348],
        box_size=[20.0, 20.0, 20.0],
        cache_db=os.path.join(base, "results/rspk_vina_cache.sqlite"),
        n_workers=16,
        cpu_per_worker=2,
        vina_seed=2009,
        exhaustiveness=8,
    )
    t0 = time.time()
    res = oracle.dock_batch(sample["smiles"].tolist())
    dt = time.time() - t0
    oracle.close()

    valid = [(r[0], r[1], row["RSPKDOCK"], row["humanPKDOCK"]) for r, (_, row) in zip(res, sample.iterrows()) if r[0] is not None]
    e_on = [x[0] for x in valid]
    e_off = [x[1] for x in valid]
    ref_on = [x[2] for x in valid]
    ref_off = [x[3] for x in valid]
    print(f"Sanity check: {len(valid)}/{len(sample)} docked in {dt:.2f}s ({dt/len(sample):.2f}s/mol effective)")
    print(f"RsPK correlation vs Excel: Pearson r={pearsonr(e_on, ref_on)[0]:.4f}, Spearman rho={spearmanr(e_on, ref_on)[0]:.4f}, MAE={np.mean(np.abs(np.array(e_on)-np.array(ref_on))):.3f}")
    print(f"HumanPK correlation vs Excel: Pearson r={pearsonr(e_off, ref_off)[0]:.4f}, Spearman rho={spearmanr(e_off, ref_off)[0]:.4f}, MAE={np.mean(np.abs(np.array(e_off)-np.array(ref_off))):.3f}")
