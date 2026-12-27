# ContraSelect

**Size-Debiased, Uncertainty-Aware Contrastive Evolutionary Optimization for Cross-Species Selective Antifungal Design**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

**ContraSelect** is a surrogate-assisted evolutionary multi-objective optimization framework designed to discover cross-species selective agricultural fungicides targeting fungal *Rhizoctonia solani* pyruvate kinase (*Rs*PK, UniProt `A0A0K6G6B7`) while minimizing off-target binding to Human PKM2 (PDB `6TTF`), Human liver/RBC PKLR (`2VGB`), Rabbit M1-PK (`1PKN`), and bacterial *E. coli* PykF (`1PKY`).

### Key Algorithmic Components
1. **Size-Debiased Ligand Efficiency Objective ($\mathrm{LE}_{0.8}$)**: Counteracts heavy-atom docking confounding ($\rho = -0.882$) calibrated against 287 experimentally assayed antifungal derivatives.
2. **Hybrid Contrastive Multi-Family Ensemble + Epistemic LCB**: Combines 2 pairwise-margin contrastive ResMLPs, 2 direct-$\Delta E$ LightGBMs, and 1 ExtraTrees regressor with pessimistic lower-confidence-bound ($\mathrm{LCB}_{\Delta E} = \mu_{\Delta E} - \kappa\sigma_{\Delta E}$) acquisition.
3. **In-Loop Agrochemical Reaction-Fragment NSGA-II**: Enforces Tice agrochemical-likeness, PAINS/Brenk safety, and synthetic accessibility ($\mathrm{SA} \le 4.0$) during parallel AutoDock Vina 1.2.7 active learning.

## Repository Structure

```text
ContraSelect/
├── src/
│   ├── models/          # Hybrid contrastive surrogate, reaction-fragment operators, NSGA-II & baselines
│   ├── eval/            # Exp 1-11 pipelines (Vina, Vinardo, 5-species PK panel, OpenMM GPU MD, BIKE/MPSK1)
│   └── viz/             # Automated figure & LaTeX table generation scripts
├── results/             # Curated experimental outputs, summary statistics, MD & 5-species PK tables
├── docs/                # DATA_PROVENANCE.md and REPORTING_SUMMARY.md
└── reproduce_all.sh     # End-to-end reproduction pipeline
```

## Quick Start

```bash
# 1. Main benchmark (7 methods x 5 seeds, AutoDock Vina 1.2.7)
python src/eval/run_benchmark.py --suite main --budget 240 --exhaustiveness 6

# 2. Component ablations & hyperparameter sensitivity
python src/eval/run_benchmark.py --suite ablation --budget 240 --exhaustiveness 6
python src/eval/run_benchmark.py --suite sensitivity --budget 240 --exhaustiveness 6

# 3. Orthogonal validations (Vinardo + 5-species PK panel + OpenMM 10 ns GPU MD)
python src/eval/exp9_vinardo_and_multispecies_pk.py
python src/eval/exp8_openmm_gpu_md.py --gpu 0 --target rspk --ns 10.0
python src/eval/exp10_multipathogen_and_calibration.py
python src/eval/exp11_retrosynthesis_analysis.py
```

## Authors & Contact

- **Shengpeng Yu*** (`ysp@sdwu.edu.cn`, ORCID: 0000-0003-2288-5906) — School of Data and Computer Science, Shandong Women's University, Jinan, Shandong, China.
- **Shuo Li** (ORCID: 0009-0007-8656-8324), **Wenjie Cai** (ORCID: 0009-0001-8475-9879), **Changyun Wen** (ORCID: 0009-0005-8396-7632) — Faculty of Computer Science and Technology, Qilu University of Technology (Shandong Academy of Sciences), Jinan, Shandong, China.
- **Zhen Cui** (ORCID: 0009-0007-0447-4931) — School of Data and Computer Science, Shandong Women's University, Jinan, Shandong, China.

## Acknowledgments

This work is supported by the National Natural Science Foundation of China (No. 62502290), the Youth Science Foundation Project of Shandong Province (No. ZR2025QC652), and the Young Talent of Lifting Engineering for Science and Technology in Shandong, China (No. SDAST2026QTB048).
