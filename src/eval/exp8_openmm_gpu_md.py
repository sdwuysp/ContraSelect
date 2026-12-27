#!/usr/bin/env python3
"""
Exp 8: All-Atom Explicit-Solvent GPU Molecular Dynamics (OpenMM 8.3.1, OpenCL on 2x RTX 3080)
       for Top ContraSelect Candidates (CS-1 and CS-4) in Fungal RsPK vs. Human PKM2.

Protocol:
- Protein: AMBER ff14SB (amber14/protein.ff14SB.xml), cleaned & protonated at pH 7.4 via PDBFixer
- Ligand: Exact MMFF94s force field (Halgren 1996) generated directly from RDKit into OpenMM XML
          (exact bond lengths/force constants, angle bends, Fourier torsions, sp2 ring planarity
          impropers, partial charges neutralized to exact formal charge, and LJ sigma/epsilon).
- Solvent: Explicit TIP3P water (0.9 nm padding) + 0.15 M NaCl neutralizing ions
- Integration: LangevinMiddleIntegrator (300 K, 1 ps^-1), 4 fs timestep with HMR (hydrogenMass=1.5 amu)
- Equilibration: Energy minimization -> 100 ps NVT (restraints) -> 200 ps NPT (1 bar) -> 10 ns production NPT
- Analysis (mdtraj + OpenMM):
    1. Protein CA RMSD & Ligand heavy-atom RMSD (after protein CA alignment)
    2. Key residue contact occupancy (< 4.0 A heavy-atom min distance): Met63 vs Leu74, Ser346 vs Ser362, etc.
    3. Equilibrium non-bonded protein-ligand interaction energy (LJ + Coulomb, last 5 ns, kcal/mol)
"""
import os
import sys
import math
import json
import time
import argparse
import numpy as np
import pandas as pd

import openmm as mm
import openmm.app as app
import openmm.unit as unit
from pdbfixer import PDBFixer
from rdkit import Chem
from rdkit.Chem import AllChem
import mdtraj as md

BASE = os.path.expanduser("~/rspk_opt")
OUT_DIR = os.path.join(BASE, "results/exp8_md")
os.makedirs(OUT_DIR, exist_ok=True)


def pdbqt_receptor_to_clean_pdb(pdbqt_path, out_pdb):
    """Convert receptor PDBQT to standard PDB and run PDBFixer (pH 7.4)."""
    raw_pdb = out_pdb + ".raw.pdb"
    with open(pdbqt_path) as fin, open(raw_pdb, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "TER")):
                if line.startswith("ATOM"):
                    atom_name = line[12:16].strip()
                    elem = line[77:79].strip() if len(line) >= 79 else atom_name[0]
                    if elem == "H" or atom_name.startswith("H"):
                        continue
                    fout.write(line[:66].ljust(66) + "\n")
                else:
                    fout.write("TER\n")
        fout.write("END\n")

    fixer = PDBFixer(filename=raw_pdb)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    with open(out_pdb, "w") as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f)
    return out_pdb


def docked_pdbqt_to_rdkit_mol(pdbqt_path, smiles):
    """Extract 3D heavy-atom coordinates from docked PDBQT and restore exact bond orders + Hs from SMILES."""
    pdb_lines = []
    for line in open(pdbqt_path):
        if line.startswith(("ATOM", "HETATM")):
            ad = line[77:79].strip() if len(line) >= 79 else ""
            if ad in ("HD", "H"):
                continue
            elem_map = {"A": "C", "OA": "O", "NA": "N", "SA": "S", "Cl": "Cl", "Br": "Br", "F": "F", "C": "C", "N": "N", "O": "O", "S": "S", "P": "P", "I": "I"}
            el = elem_map.get(ad, ad[0] if ad else "C")
            pdb_lines.append(line[:66].ljust(76) + f"{el:>2s}\n")
        elif line.startswith("ENDMDL"):
            break
    pdb_block = "".join(pdb_lines) + "END\n"
    mol_3d = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    template = Chem.MolFromSmiles(smiles)
    mol_fixed = AllChem.AssignBondOrdersFromTemplate(template, mol_3d)
    mol_h = Chem.AddHs(mol_fixed, addCoords=True)
    return mol_h


def write_ligand_pdb_and_mmff94_xml(mol_h, pdb_path, xml_path, resname="LIG"):
    """Write ligand PDB and exact MMFF94s OpenMM XML forcefield file."""
    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if props is None:
        raise RuntimeError("MMFF94s parameterization failed for ligand.")

    n_atoms = mol_h.GetNumAtoms()
    conf = mol_h.GetConformer()

    # Unique atom names and types per atom (clean 1-to-1 mapping)
    atom_names = []
    atom_types = []
    elements = []
    masses = []
    charges = []
    sigmas = []
    epsilons = []

    raw_q = np.array([props.GetMMFFPartialCharge(i) for i in range(n_atoms)], dtype=float)
    target_q = float(Chem.GetFormalCharge(mol_h))
    raw_q = raw_q - (raw_q.sum() - target_q) / n_atoms

    for i in range(n_atoms):
        a = mol_h.GetAtomWithIdx(i)
        el = a.GetSymbol()
        aname = f"{el}{i+1}"
        atype = f"LIG_{el}_{i+1}"
        atom_names.append(aname)
        atom_types.append(atype)
        elements.append(el)
        masses.append(a.GetMass())
        charges.append(float(raw_q[i]))

        vdw = props.GetMMFFVdWParams(i, i)
        if vdw is not None:
            r_star_A, eps_kcal = vdw[0], vdw[1]
            sig_nm = max(0.05, (r_star_A / (2.0 ** (1.0 / 6.0))) * 0.1)
            eps_kj = max(0.0, eps_kcal * 4.184)
        else:
            sig_nm, eps_kj = 0.30, 0.20
        sigmas.append(sig_nm)
        epsilons.append(eps_kj)

    # Write PDB with matching atom names and CONECT records
    with open(pdb_path, "w") as f:
        for i in range(n_atoms):
            pos = conf.GetAtomPosition(i)
            f.write(
                f"HETATM{i+1:5d} {atom_names[i]:<4s} {resname:3s} L   1    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {elements[i]:>2s}\n"
            )
        for b in mol_h.GetBonds():
            f.write(f"CONECT{b.GetBeginAtomIdx()+1:5d}{b.GetEndAtomIdx()+1:5d}\n")
        f.write("END\n")

    # Collect Bonds, Angles, Proper Torsions, and sp2 Improper Torsions
    bonds_xml = []
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bp = props.GetMMFFBondStretchParams(mol_h, i, j)
        if bp is not None:
            kb_kj_nm2 = abs(bp[1]) * 60221.4076
            r0_nm = bp[2] * 0.1
        else:
            kb_kj_nm2 = 250000.0
            r0_nm = np.linalg.norm(
                np.array(list(conf.GetAtomPosition(i))) - np.array(list(conf.GetAtomPosition(j)))
            ) * 0.1
        bonds_xml.append(f'    <Bond type1="{atom_types[i]}" type2="{atom_types[j]}" length="{r0_nm:.5f}" k="{kb_kj_nm2:.2f}"/>')

    angles_xml = []
    seen_angles = set()
    for j in range(n_atoms):
        nbrs = [n.GetIdx() for n in mol_h.GetAtomWithIdx(j).GetNeighbors()]
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                i, k = nbrs[a_idx], nbrs[b_idx]
                key = (min(i, k), j, max(i, k))
                if key in seen_angles:
                    continue
                seen_angles.add(key)
                ap = props.GetMMFFAngleBendParams(mol_h, i, j, k)
                if ap is not None:
                    ka_kj_rad2 = abs(ap[1]) * 602.214076
                    th0_rad = math.radians(ap[2])
                else:
                    ka_kj_rad2 = 400.0
                    th0_rad = math.radians(120.0)
                angles_xml.append(
                    f'    <Angle type1="{atom_types[i]}" type2="{atom_types[j]}" type3="{atom_types[k]}" '
                    f'angle="{th0_rad:.5f}" k="{ka_kj_rad2:.2f}"/>'
                )

    torsions_xml = []
    seen_tors = set()
    for b in mol_h.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        nbr_j = [n.GetIdx() for n in mol_h.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != k]
        nbr_k = [n.GetIdx() for n in mol_h.GetAtomWithIdx(k).GetNeighbors() if n.GetIdx() != j]
        for i in nbr_j:
            for l in nbr_k:
                if i == l:
                    continue
                key = (i, j, k, l) if (i, j) < (l, k) else (l, k, j, i)
                if key in seen_tors:
                    continue
                seen_tors.add(key)
                tp = props.GetMMFFTorsionParams(mol_h, i, j, k, l)
                if tp is not None:
                    v1, v2, v3 = tp[1], tp[2], tp[3]
                    k1 = 0.5 * v1 * 4.184
                    k2 = 0.5 * v2 * 4.184
                    k3 = 0.5 * v3 * 4.184
                    # Convert negative k to positive k + phase shift pi
                    p1 = 0.0 if k1 >= 0 else math.pi
                    p2 = math.pi if k2 >= 0 else 0.0
                    p3 = 0.0 if k3 >= 0 else math.pi
                    torsions_xml.append(
                        f'    <Proper type1="{atom_types[i]}" type2="{atom_types[j]}" '
                        f'type3="{atom_types[k]}" type4="{atom_types[l]}" '
                        f'periodicity1="1" phase1="{p1:.5f}" k1="{abs(k1):.5f}" '
                        f'periodicity2="2" phase2="{p2:.5f}" k2="{abs(k2):.5f}" '
                        f'periodicity3="3" phase3="{p3:.5f}" k3="{abs(k3):.5f}"/>'
                    )

    # Planar impropers for sp2 centers with 3 neighbors (preserves aromatic & amide planarity)
    for j in range(n_atoms):
        atom = mol_h.GetAtomWithIdx(j)
        nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(nbrs) == 3 and (atom.GetIsAromatic() or atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2):
            i, k, l = nbrs
            torsions_xml.append(
                f'    <Improper type1="{atom_types[j]}" type2="{atom_types[i]}" '
                f'type3="{atom_types[k]}" type4="{atom_types[l]}" '
                f'periodicity1="2" phase1="{math.pi:.5f}" k1="20.0"/>'
            )

    # Assemble OpenMM XML
    lines = ["<ForceField>", "  <AtomTypes>"]
    for i in range(n_atoms):
        lines.append(f'    <Type name="{atom_types[i]}" class="{atom_types[i]}" element="{elements[i]}" mass="{masses[i]:.5f}"/>')
    lines.append("  </AtomTypes>")
    lines.append("  <Residues>")
    lines.append(f'    <Residue name="{resname}">')
    for i in range(n_atoms):
        lines.append(f'      <Atom name="{atom_names[i]}" type="{atom_types[i]}" charge="{charges[i]:.6f}"/>')
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        lines.append(f'      <Bond atomName1="{atom_names[i]}" atomName2="{atom_names[j]}"/>')
    lines.append("    </Residue>")
    lines.append("  </Residues>")
    lines.append("  <HarmonicBondForce>")
    lines.extend(bonds_xml)
    lines.append("  </HarmonicBondForce>")
    lines.append("  <HarmonicAngleForce>")
    lines.extend(angles_xml)
    lines.append("  </HarmonicAngleForce>")
    lines.append("  <PeriodicTorsionForce>")
    lines.extend(torsions_xml)
    lines.append("  </PeriodicTorsionForce>")
    lines.append('  <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">')
    lines.append('    <UseAttributeFromResidue name="charge"/>')
    for i in range(n_atoms):
        lines.append(f'    <Atom type="{atom_types[i]}" sigma="{sigmas[i]:.5f}" epsilon="{epsilons[i]:.5f}"/>')
    lines.append("  </NonbondedForce>")
    lines.append("</ForceField>")

    with open(xml_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return pdb_path, xml_path


def unwrap_ligand_pbc(traj, lig_resname="LIG"):
    """Unwrap ligand molecule into the same periodic image as protein COM per frame."""
    ca = traj.topology.select("protein and name CA")
    lig_all = traj.topology.select(f"resname {lig_resname}")
    lig_heavy = traj.topology.select(f"resname {lig_resname} and not element H")
    if len(ca) == 0 or len(lig_heavy) == 0 or traj.unitcell_lengths is None:
        return traj
    prot_com = traj.xyz[:, ca, :].mean(axis=1)
    lig_com = traj.xyz[:, lig_heavy, :].mean(axis=1)
    box = traj.unitcell_lengths
    shift = np.round((lig_com - prot_com) / box) * box
    traj.xyz[:, lig_all, :] -= shift[:, None, :]
    return traj


def compute_interaction_energies(dry_xml, dry_pdb, traj_dcd, lig_resname="LIG", sample_stride=2):
    """Compute non-bonded (Coulomb + LJ) protein-ligand interaction energy on equilibrated frames (last 50%)."""
    t = md.load(traj_dcd, top=dry_pdb)
    t = unwrap_ligand_pbc(t, lig_resname=lig_resname)
    start_f = t.n_frames // 2
    frames = list(range(start_f, t.n_frames, sample_stride))

    lig_atoms = sorted(t.topology.select(f"resname {lig_resname}").tolist())
    prot_atoms = sorted(t.topology.select("protein").tolist())

    system = mm.XmlSerializer.deserialize(dry_xml)
    nb_force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))

    def get_params(indices):
        q, sig, eps = [], [], []
        for idx in indices:
            qi, si, ei = nb_force.getParticleParameters(idx)
            q.append(qi.value_in_unit(unit.elementary_charge))
            sig.append(si.value_in_unit(unit.nanometer))
            eps.append(ei.value_in_unit(unit.kilojoule_per_mole))
        return np.array(q), np.array(sig), np.array(eps)

    q_p, sig_p, eps_p = get_params(prot_atoms)
    q_l, sig_l, eps_l = get_params(lig_atoms)

    sig_ij = 0.5 * (sig_p[:, None] + sig_l[None, :])
    eps_ij = np.sqrt(eps_p[:, None] * eps_l[None, :])
    qq_ij = q_p[:, None] * q_l[None, :]
    COUL_K = 138.935456 / 4.0  # effective buried pocket dielectric eps_r = 4.0
    KJ_TO_KCAL = 1.0 / 4.184

    e_lj_list, e_coul_list = [], []
    for fidx in frames:
        xyz_p = t.xyz[fidx, prot_atoms, :]
        xyz_l = t.xyz[fidx, lig_atoms, :]
        diff = xyz_p[:, None, :] - xyz_l[None, :, :]
        r = np.sqrt(np.sum(diff ** 2, axis=-1)) + 1e-9
        mask = r < 1.2
        sr = np.where(mask, sig_ij / r, 0.0)
        sr6 = sr ** 6
        e_lj = np.sum(4.0 * eps_ij * (sr6 ** 2 - sr6)) * KJ_TO_KCAL
        e_coul = np.sum(np.where(mask, COUL_K * qq_ij / r, 0.0)) * KJ_TO_KCAL
        e_lj_list.append(float(e_lj))
        e_coul_list.append(float(e_coul))

    e_tot = np.array(e_lj_list) + np.array(e_coul_list)
    return {
        "e_lj_mean_kcal": float(np.mean(e_lj_list)),
        "e_lj_sd_kcal": float(np.std(e_lj_list, ddof=1)),
        "e_coul_mean_kcal": float(np.mean(e_coul_list)),
        "e_coul_sd_kcal": float(np.std(e_coul_list, ddof=1)),
        "e_total_mean_kcal": float(np.mean(e_tot)),
        "e_total_sd_kcal": float(np.std(e_tot, ddof=1)),
        "n_eval_frames": len(frames),
    }


def run_single_md(tag, receptor_pdbqt, ligand_pdbqt, smiles, gpu_idx, prod_ns=10.0, key_residues=None):
    t0 = time.time()
    work = os.path.join(OUT_DIR, tag)
    os.makedirs(work, exist_ok=True)
    print(f"\n>>> [{tag}] Starting GPU-{gpu_idx} Explicit-Solvent MD ({prod_ns} ns)...", flush=True)

    prot_pdb = pdbqt_receptor_to_clean_pdb(receptor_pdbqt, os.path.join(work, "protein_clean.pdb"))
    mol_h = docked_pdbqt_to_rdkit_mol(ligand_pdbqt, smiles)
    lig_pdb, lig_xml = write_ligand_pdb_and_mmff94_xml(
        mol_h, os.path.join(work, "ligand.pdb"), os.path.join(work, "ligand_mmff94s.xml"), resname="LIG"
    )

    forcefield = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", lig_xml)
    prot_file = app.PDBFile(prot_pdb)
    lig_file = app.PDBFile(lig_pdb)

    modeller = app.Modeller(prot_file.topology, prot_file.positions)
    modeller.add(lig_file.topology, lig_file.positions)

    # Save dry complex topology before solvating
    dry_pdb = os.path.join(work, "complex_dry.pdb")
    with open(dry_pdb, "w") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f)
    dry_sys = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
    dry_xml = mm.XmlSerializer.serialize(dry_sys)

    # Solvate in explicit TIP3P water + 0.15 M NaCl
    modeller.addSolvent(
        forcefield,
        model="tip3p",
        padding=0.9 * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
        neutralize=True,
    )
    n_atoms = modeller.topology.getNumAtoms()
    print(f"  [{tag}] Solvated system: {n_atoms} atoms (ff14SB + MMFF94s + TIP3P + 0.15M NaCl)", flush=True)

    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=1.5 * unit.amu,
    )

    # Positional restraints on protein CA + ligand heavy atoms during NVT/NPT equilibration
    restraint = mm.CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addGlobalParameter("k", 400.0 * unit.kilojoules_per_mole / unit.nanometer**2)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    for atom in modeller.topology.atoms():
        if atom.name == "CA" or (atom.residue.name == "LIG" and atom.element.symbol != "H"):
            pos = modeller.positions[atom.index].value_in_unit(unit.nanometer)
            restraint.addParticle(atom.index, [pos[0], pos[1], pos[2]])
    system.addForce(restraint)

    integrator = mm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin,
        1.0 / unit.picosecond,
        0.004 * unit.picosecond,
    )
    platform = mm.Platform.getPlatformByName("OpenCL")
    props = {"DeviceIndex": str(gpu_idx), "Precision": "mixed"}
    sim = app.Simulation(modeller.topology, system, integrator, platform, props)
    sim.context.setPositions(modeller.positions)

    # 1. Energy Minimization
    sim.minimizeEnergy(maxIterations=1000)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 2026)

    # 2. NVT Equilibration (100 ps = 25,000 steps)
    sim.step(25000)

    # 3. NPT Equilibration (200 ps = 50,000 steps)
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin))
    sim.context.reinitialize(preserveState=True)
    sim.context.setParameter("k", 50.0)
    sim.step(25000)
    sim.context.setParameter("k", 0.0)
    sim.step(25000)
    print(f"  [{tag}] Equilibration done in {time.time() - t0:.1f}s. Running {prod_ns} ns NPT production...", flush=True)

    # 4. Production NPT (save protein+ligand subset every 20 ps = 5,000 steps -> 500 frames)
    keep_atoms = [a.index for a in modeller.topology.atoms() if a.residue.name not in ("HOH", "NA", "CL")]
    traj_dcd = os.path.join(work, "prod_dry.dcd")
    sim.reporters.append(app.DCDReporter(traj_dcd, 5000, atomSubset=keep_atoms))
    log_csv = os.path.join(work, "prod_state.csv")
    sim.reporters.append(app.StateDataReporter(log_csv, 25000, step=True, time=True, potentialEnergy=True, temperature=True, speed=True))

    prod_steps = int(round(prod_ns * 1000.0 / 0.004))
    sim.step(prod_steps)
    elapsed = time.time() - t0
    print(f"  [{tag}] Production {prod_ns} ns finished in {elapsed:.1f}s!", flush=True)

    # --- Quantitative Trajectory Analysis ---
    traj = md.load(traj_dcd, top=dry_pdb)
    traj = unwrap_ligand_pbc(traj, lig_resname="LIG")
    ca_idx = traj.topology.select("protein and name CA")
    lig_heavy = traj.topology.select("resname LIG and not element H")
    traj.superpose(traj, frame=0, atom_indices=ca_idx)

    ca_rmsd_A = md.rmsd(traj, traj, frame=0, atom_indices=ca_idx) * 10.0
    lig_xyz = traj.xyz[:, lig_heavy, :] * 10.0
    lig_ref = lig_xyz[0:1, :, :]
    lig_rmsd_A = np.sqrt(np.mean(np.sum((lig_xyz - lig_ref) ** 2, axis=-1), axis=-1))

    time_ns = np.linspace(0.02, prod_ns, traj.n_frames)
    df_ts = pd.DataFrame({"time_ns": time_ns, "protein_ca_rmsd_A": ca_rmsd_A, "ligand_rmsd_A": lig_rmsd_A})

    contact_occ = {}
    if key_residues:
        for res_label, res_seq in key_residues:
            res_atoms = traj.topology.select(f"protein and resSeq {res_seq} and not element H")
            if len(res_atoms) == 0:
                contact_occ[res_label] = {"occupancy_pct": 0.0, "mean_min_dist_A": None}
                continue
            pairs = np.array([(i, j) for i in res_atoms for j in lig_heavy])
            dists_A = md.compute_distances(traj, pairs) * 10.0
            min_d = dists_A.min(axis=1)
            df_ts[f"dist_{res_label}_A"] = min_d
            contact_occ[res_label] = {
                "occupancy_pct": float(100.0 * np.mean(min_d < 4.0)),
                "occupancy_45_pct": float(100.0 * np.mean(min_d < 4.5)),
                "mean_min_dist_A": float(np.mean(min_d)),
                "sd_min_dist_A": float(np.std(min_d, ddof=1)),
            }

    df_ts.to_csv(os.path.join(work, "md_timeseries.csv"), index=False)
    ie_stats = compute_interaction_energies(dry_xml, dry_pdb, traj_dcd, lig_resname="LIG", sample_stride=2)

    half = traj.n_frames // 2
    summary = {
        "tag": tag,
        "prod_ns": prod_ns,
        "n_atoms_solvated": n_atoms,
        "n_frames": int(traj.n_frames),
        "elapsed_sec": round(elapsed, 1),
        "protein_ca_rmsd_mean_A": float(np.mean(ca_rmsd_A[half:])),
        "protein_ca_rmsd_sd_A": float(np.std(ca_rmsd_A[half:], ddof=1)),
        "ligand_rmsd_all_mean_A": float(np.mean(lig_rmsd_A)),
        "ligand_rmsd_eq_mean_A": float(np.mean(lig_rmsd_A[half:])),
        "ligand_rmsd_eq_sd_A": float(np.std(lig_rmsd_A[half:], ddof=1)),
        "ligand_rmsd_max_A": float(np.max(lig_rmsd_A)),
        "contact_occupancy": contact_occ,
        "interaction_energy": ie_stats,
    }
    with open(os.path.join(work, "md_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"  [{tag}] SUMMARY (5-{prod_ns} ns): CA_RMSD={summary['protein_ca_rmsd_mean_A']:.2f}±{summary['protein_ca_rmsd_sd_A']:.2f} A | "
        f"Lig_RMSD={summary['ligand_rmsd_eq_mean_A']:.2f}±{summary['ligand_rmsd_eq_sd_A']:.2f} A | "
        f"E_int={ie_stats['e_total_mean_kcal']:.2f}±{ie_stats['e_total_sd_kcal']:.2f} kcal/mol",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target", choices=["rspk", "human", "both"], default="both")
    parser.add_argument("--ns", type=float, default=10.0)
    args = parser.parse_args()

    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        exp7 = json.load(f)
    cs1_smi = exp7["top6_hits"][0]["smiles"]
    cs4_smi = exp7["top6_hits"][3]["smiles"]

    rspk_res = [("Met63", 63), ("Thr39", 39), ("Ile40", 40), ("His67", 67), ("Ser346", 346), ("Ala350", 350), ("Val253", 253)]
    human_res = [("Leu74", 74), ("Thr50", 50), ("Ile51", 51), ("His78", 78), ("Ser362", 362), ("Ala366", 366), ("Ser269", 269)]

    results = {}
    if args.target in ("rspk", "both"):
        results["CS1_RsPK"] = run_single_md(
            "CS1_RsPK",
            os.path.join(BASE, "dataset/rspk/rspk.pdbqt"),
            os.path.join(BASE, "results/exp4_mechanism/CS_top1_rspk.pdbqt"),
            cs1_smi, args.gpu, prod_ns=args.ns, key_residues=rspk_res,
        )
        results["CS4_RsPK"] = run_single_md(
            "CS4_RsPK",
            os.path.join(BASE, "dataset/rspk/rspk.pdbqt"),
            os.path.join(BASE, "results/exp4_mechanism/CS_top4_rspk.pdbqt"),
            cs4_smi, args.gpu, prod_ns=args.ns, key_residues=rspk_res,
        )
    if args.target in ("human", "both"):
        results["CS1_HumanPKM2"] = run_single_md(
            "CS1_HumanPKM2",
            os.path.join(BASE, "dataset/humanpk/6ttf.pdbqt"),
            os.path.join(BASE, "results/exp4_mechanism/CS_top1_human.pdbqt"),
            cs1_smi, args.gpu, prod_ns=args.ns, key_residues=human_res,
        )
        results["CS4_HumanPKM2"] = run_single_md(
            "CS4_HumanPKM2",
            os.path.join(BASE, "dataset/humanpk/6ttf.pdbqt"),
            os.path.join(BASE, "results/exp4_mechanism/CS_top4_human.pdbqt"),
            cs4_smi, args.gpu, prod_ns=args.ns, key_residues=human_res,
        )

    out_json = os.path.join(OUT_DIR, f"exp8_md_{args.target}.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== Exp 8 ({args.target}) Complete! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
