#!/usr/bin/env python3
"""
Exp 11: Retrosynthetic Disconnection & BRICS Building-Block Reuse Analysis
        for ContraSelect Top Candidates (CS-1..CS-6) vs. Wet-Lab Library.
"""
import os
import json
from collections import Counter
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors

BASE = os.path.expanduser("~/rspk_opt")
OUT_DIR = os.path.join(BASE, "results/exp11_retrosynthesis")
os.makedirs(OUT_DIR, exist_ok=True)


def clean_brics_frag(smi):
    # Strip dummy atom isotope labels for readability while preserving attachment point [*]
    import re
    return re.sub(r"\[\d+\*\]", "[*]", smi)


def main():
    df_wet = pd.read_csv(os.path.join(BASE, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        exp7 = json.load(f)

    # BRICS building-block frequency in wet-lab library
    wet_frags = Counter()
    for smi in df_wet["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            for fr in BRICS.BRICSDecompose(mol):
                wet_frags[clean_brics_frag(fr)] += 1

    # Analyze Top-6 ContraSelect hits
    retro_records = []
    for h in exp7["top6_hits"]:
        smi = h["smiles"]
        mol = Chem.MolFromSmiles(smi)
        brics_frags = sorted(clean_brics_frag(fr) for fr in BRICS.BRICSDecompose(mol))
        in_wet = [fr for fr in brics_frags if wet_frags[fr] > 0]
        novel_fr = [fr for fr in brics_frags if wet_frags[fr] == 0]
        has_oxadiazole = mol.HasSubstructMatch(Chem.MolFromSmarts("c1nnco1"))
        has_thiazole = mol.HasSubstructMatch(Chem.MolFromSmarts("c1cscn1"))
        has_urea_amide = mol.HasSubstructMatch(Chem.MolFromSmarts("[#7]-C(=O)-[#7,#6]"))

        # Classical agrochemical synthetic route classification (matching Gao et al. JAFC 2025):
        # Step 1: Substituted aryl/heteroaryl ester -> acyl hydrazide (NH2NH2·H2O, EtOH, reflux, ~90%)
        # Step 2: Hydrazide + thiazole-2-carboxylic acid / CS2 -> 2-(thiazol-2-yl)-1,3,4-oxadiazole cyclodehydration (POCl3, ~78%)
        # Step 3: Late-stage N-acylation / S-alkylation / Suzuki coupling (~75-85%)
        n_steps = 3 if (has_oxadiazole and has_thiazole and not has_urea_amide) else 4
        retro_records.append({
            "id": h["id"],
            "smiles": smi,
            "mw": round(Descriptors.MolWt(mol), 1),
            "sa_score": h.get("sa_score", None),
            "n_brics_blocks": len(brics_frags),
            "n_wetlab_reused_blocks": len(in_wet),
            "n_novel_blocks": len(novel_fr),
            "wetlab_block_reuse_pct": round(100.0 * len(in_wet) / max(1, len(brics_frags)), 1),
            "brics_blocks": brics_frags,
            "has_134_oxadiazole": bool(has_oxadiazole),
            "has_thiazole": bool(has_thiazole),
            "est_convergent_steps": n_steps,
            "route_class": "Convergent Hydrazide-POCl3 Oxadiazole Cyclization + Late-Stage Coupling" if (has_oxadiazole and has_thiazole) else "Convergent Heterocycle Coupling",
        })
        print(
            f"  {h['id']}: {len(brics_frags)} BRICS blocks ({len(in_wet)} wet-lab reused, {len(novel_fr)} novel) | "
            f"Oxadiazole={has_oxadiazole}, Thiazole={has_thiazole} | Est. {n_steps} steps",
            flush=True,
        )

    out = {
        "n_wetlab_unique_brics": len(wet_frags),
        "top10_wetlab_brics": wet_frags.most_common(10),
        "top6_retrosynthesis": retro_records,
    }
    with open(os.path.join(OUT_DIR, "exp11_retrosynthesis.json"), "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame(retro_records).to_csv(os.path.join(OUT_DIR, "exp11_retrosynthesis.csv"), index=False)
    print("\n=== Exp 11 Complete! Saved to results/exp11_retrosynthesis/ ===", flush=True)


if __name__ == "__main__":
    main()
