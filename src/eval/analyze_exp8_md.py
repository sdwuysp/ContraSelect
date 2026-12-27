#!/usr/bin/env python3
"""
Standalone PBC-unwrapped MD trajectory analyzer for Exp 8 (OpenMM DCD -> md_timeseries.csv & md_summary.json).
Ensures exact minimum-image PBC unwrapping of ligand relative to protein COM before RMSD & interaction energy.
"""
import os
import json
import numpy as np
import pandas as pd
import mdtraj as md
import openmm as mm
import openmm.app as app
import openmm.unit as unit

BASE = os.path.expanduser("~/rspk_opt")
MD_ROOT = os.path.join(BASE, "results/exp8_md")


def unwrap_ligand_pbc(traj, lig_resname="LIG"):
    ca = traj.topology.select("protein and name CA")
    lig_all = traj.topology.select(f"resname {lig_resname}")
    lig_heavy = traj.topology.select(f"resname {lig_resname} and not element H")
    if len(ca) > 0 and len(lig_heavy) > 0 and traj.unitcell_lengths is not None:
        prot_com = traj.xyz[:, ca, :].mean(axis=1)
        lig_com = traj.xyz[:, lig_heavy, :].mean(axis=1)
        box = traj.unitcell_lengths
        shift = np.round((lig_com - prot_com) / box) * box
        traj.xyz[:, lig_all, :] -= shift[:, None, :]
    return traj


def analyze_tag(tag, key_residues):
    work = os.path.join(MD_ROOT, tag)
    dry_pdb = os.path.join(work, "complex_dry.pdb")
    traj_dcd = os.path.join(work, "prod_dry.dcd")
    lig_xml = os.path.join(work, "ligand_mmff94s.xml")
    if not (os.path.exists(dry_pdb) and os.path.exists(traj_dcd)):
        print(f"Skipping {tag} (files missing)")
        return None

    traj = md.load(traj_dcd, top=dry_pdb)
    traj = unwrap_ligand_pbc(traj, lig_resname="LIG")
    ca_idx = traj.topology.select("protein and name CA")
    lig_heavy = traj.topology.select("resname LIG and not element H")
    traj.superpose(traj, frame=0, atom_indices=ca_idx)

    ca_rmsd_A = md.rmsd(traj, traj, frame=0, atom_indices=ca_idx) * 10.0
    lig_xyz = traj.xyz[:, lig_heavy, :] * 10.0
    lig_rmsd_A = np.sqrt(np.mean(np.sum((lig_xyz - lig_xyz[0:1]) ** 2, axis=-1), axis=-1))

    prod_ns = traj.n_frames * 0.02
    time_ns = np.linspace(0.02, prod_ns, traj.n_frames)
    df_ts = pd.DataFrame({"time_ns": time_ns, "protein_ca_rmsd_A": ca_rmsd_A, "ligand_rmsd_A": lig_rmsd_A})

    contact_occ = {}
    for res_label, res_seq in key_residues:
        res_atoms = traj.topology.select(f"protein and resSeq {res_seq} and not element H")
        if len(res_atoms) == 0:
            contact_occ[res_label] = {"occupancy_pct": 0.0, "occupancy_45_pct": 0.0, "mean_min_dist_A": None}
            continue
        pairs = np.array([(i, j) for i in res_atoms for j in lig_heavy])
        min_d = md.compute_distances(traj, pairs).min(axis=1) * 10.0
        df_ts[f"dist_{res_label}_A"] = min_d
        contact_occ[res_label] = {
            "occupancy_pct": float(100.0 * np.mean(min_d < 4.0)),
            "occupancy_45_pct": float(100.0 * np.mean(min_d < 4.5)),
            "mean_min_dist_A": float(np.mean(min_d)),
            "sd_min_dist_A": float(np.std(min_d, ddof=1)),
        }
    df_ts.to_csv(os.path.join(work, "md_timeseries.csv"), index=False)

    # Non-bonded interaction energy (last 50% frames, stride 2)
    ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", lig_xml)
    pdb_obj = app.PDBFile(dry_pdb)
    dry_sys = ff.createSystem(pdb_obj.topology, nonbondedMethod=app.NoCutoff)
    nb_force = next(f for f in dry_sys.getForces() if isinstance(f, mm.NonbondedForce))

    prot_atoms = sorted(traj.topology.select("protein").tolist())
    lig_atoms = sorted(traj.topology.select("resname LIG").tolist())

    def get_p(indices):
        q, sig, eps = [], [], []
        for idx in indices:
            qi, si, ei = nb_force.getParticleParameters(idx)
            q.append(qi.value_in_unit(unit.elementary_charge))
            sig.append(si.value_in_unit(unit.nanometer))
            eps.append(ei.value_in_unit(unit.kilojoule_per_mole))
        return np.array(q), np.array(sig), np.array(eps)

    q_p, sig_p, eps_p = get_p(prot_atoms)
    q_l, sig_l, eps_l = get_p(lig_atoms)
    sig_ij = 0.5 * (sig_p[:, None] + sig_l[None, :])
    eps_ij = np.sqrt(eps_p[:, None] * eps_l[None, :])
    qq_ij = q_p[:, None] * q_l[None, :]
    COUL_K = 138.935456 / 4.0
    KJ_TO_KCAL = 1.0 / 4.184

    start_f = traj.n_frames // 2
    frames = list(range(start_f, traj.n_frames, 2))
    e_lj_list, e_coul_list = [], []
    for fidx in frames:
        xyz_p = traj.xyz[fidx, prot_atoms, :]
        xyz_l = traj.xyz[fidx, lig_atoms, :]
        diff = xyz_p[:, None, :] - xyz_l[None, :, :]
        r = np.sqrt(np.sum(diff ** 2, axis=-1)) + 1e-9
        mask = r < 1.2
        sr = np.where(mask, sig_ij / r, 0.0)
        sr6 = sr ** 6
        e_lj_list.append(float(np.sum(4.0 * eps_ij * (sr6 ** 2 - sr6)) * KJ_TO_KCAL))
        e_coul_list.append(float(np.sum(np.where(mask, COUL_K * qq_ij / r, 0.0)) * KJ_TO_KCAL))

    e_tot = np.array(e_lj_list) + np.array(e_coul_list)
    half = traj.n_frames // 2
    summary = {
        "tag": tag,
        "prod_ns": round(prod_ns, 2),
        "n_frames": int(traj.n_frames),
        "protein_ca_rmsd_mean_A": float(np.mean(ca_rmsd_A[half:])),
        "protein_ca_rmsd_sd_A": float(np.std(ca_rmsd_A[half:], ddof=1)),
        "ligand_rmsd_all_mean_A": float(np.mean(lig_rmsd_A)),
        "ligand_rmsd_eq_mean_A": float(np.mean(lig_rmsd_A[half:])),
        "ligand_rmsd_eq_sd_A": float(np.std(lig_rmsd_A[half:], ddof=1)),
        "ligand_rmsd_max_A": float(np.max(lig_rmsd_A)),
        "contact_occupancy": contact_occ,
        "interaction_energy": {
            "e_lj_mean_kcal": float(np.mean(e_lj_list)),
            "e_lj_sd_kcal": float(np.std(e_lj_list, ddof=1)),
            "e_coul_mean_kcal": float(np.mean(e_coul_list)),
            "e_coul_sd_kcal": float(np.std(e_coul_list, ddof=1)),
            "e_total_mean_kcal": float(np.mean(e_tot)),
            "e_total_sd_kcal": float(np.std(e_tot, ddof=1)),
            "n_eval_frames": len(frames),
        },
    }
    with open(os.path.join(work, "md_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[{tag}] ({prod_ns:.2f} ns): CA_RMSD={summary['protein_ca_rmsd_mean_A']:.2f}±{summary['protein_ca_rmsd_sd_A']:.2f} A | "
        f"Lig_RMSD={summary['ligand_rmsd_eq_mean_A']:.2f}±{summary['ligand_rmsd_eq_sd_A']:.2f} A | "
        f"E_int={summary['interaction_energy']['e_total_mean_kcal']:.2f}±{summary['interaction_energy']['e_total_sd_kcal']:.2f} kcal/mol",
        flush=True,
    )
    return summary


def main():
    rspk_res = [("Met63", 63), ("Thr39", 39), ("Ile40", 40), ("His67", 67), ("Ser346", 346), ("Ala350", 350), ("Val253", 253)]
    human_res = [("Leu74", 74), ("Thr50", 50), ("Ile51", 51), ("His78", 78), ("Ser362", 362), ("Ala366", 366), ("Ser269", 269)]
    all_res = {}
    for tag, rlist in [
        ("CS1_RsPK", rspk_res),
        ("CS1_HumanPKM2", human_res),
        ("CS4_RsPK", rspk_res),
        ("CS4_HumanPKM2", human_res),
    ]:
        s = analyze_tag(tag, rlist)
        if s is not None:
            all_res[tag] = s
    with open(os.path.join(MD_ROOT, "exp8_md_all_summary.json"), "w") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
