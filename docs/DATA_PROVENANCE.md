# Data Provenance Ledger (`paper/DATA_PROVENANCE.md`)

Every figure, table, and quantitative claim in `paper/main.tex` is 100% traceable to raw experimental output files and deterministic generation scripts.

| Manuscript Element | Exact Raw Data Source(s) | Generation Script | Random Seeds / Config |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`fig1_framework.pdf`) | Architectural summary of `ContraSelect` + Exp 1 empirical constants (`exp1_summary.json`) | `src/viz/plot_all_figures.py` | Deterministic vector diagram |
| **Fig. 2** (`fig2_empirical_diagnosis.pdf`) | `results/exp1_diagnosis/wetlab_287_cleaned.csv`, `results/exp1_diagnosis/exp1_summary.json` | `src/eval/exp1_diagnosis_and_calibration.py` → `src/viz/plot_all_figures.py` | 5-fold Murcko-scaffold `GroupKFold`, seeds `42, 123` |
| **Fig. 3** (`fig3_main_benchmark.pdf`) & **Table 1** (`tab_main.tex`) | `results/summary/main_runs.csv`, `results/summary/main_stats.json`, `results/runs/*_main_*/trajectory.json` (35 run snapshots) | `src/eval/run_benchmark.py --suite main` → `src/eval/aggregate_stats.py` → `src/viz/plot_all_figures.py` & `src/viz/make_tables.py` | $n = 5$ seeds (`42, 123, 456, 789, 2026`), budget = 240 real Vina 1.2.7 dual-dockings/run, `ex=4, max_evals=40000`, Vina seed `2009` |
| **Fig. 4a** & **Table 2** (`tab_ablation.tex`) | `results/summary/ablation_runs.csv`, `results/summary/main_stats.json`, `results/runs/*_ablation_*/metrics.json` (25 run snapshots) | `src/eval/run_benchmark.py --suite ablation` → `src/eval/aggregate_stats.py` → `src/viz/make_tables.py` | $n = 5$ seeds (`42, 123, 456, 789, 2026`), budget = 240/run |
| **Fig. 4b** & **Table 1 (High-Prec. col)** | `results/exp4_mechanism/highprec_redock_top15.csv`, `results/exp4_mechanism/exp4_summary.json` | `src/eval/exp4_highprec_and_3d_mechanism.py` → `src/viz/plot_all_figures.py` | 68 unique top-10 hits/method, `ex=16, max_evals=150000`, 3 Vina seeds (`2009, 2025, 2026`) |
| **Fig. 4c** & **Table 3** (`tab_external.tex`) | `results/exp6_external/exp6_bike_mpsk1_runs.csv`, `results/summary/main_stats.json` | `src/eval/exp6_external_bike_mpsk1.py` → `src/eval/aggregate_stats.py` | PDB `4W9W` (BIKE) vs. `2BUJ` (MPSK1), $n = 5$ seeds, budget = 150/run |
| **Fig. 5** (`fig5_3d_mechanism.pdf`) | `results/exp4_mechanism/exp4_summary.json`, `results/exp4_mechanism/CS_top{1..5}_{rspk,human}.pdbqt` | `src/eval/exp4_highprec_and_3d_mechanism.py` → `src/viz/plot_all_figures.py` | Heavy-atom contact cutoff $\le 4.5$~\AA\ on Vina top-ranked poses |
| **Hybrid Surrogate Scaffold-CV Upgrade (0.261 → 0.419)** | `LAB_NOTEBOOK.md` Iteration 2 diagnostic (`wetlab_287_cleaned.csv`) | 5-fold `GroupKFold` over 120 unique Murcko scaffolds | Seeds `42..46` |

## Hardware & Software Snapshot
- **Server**: Dual NVIDIA GeForce RTX 3080 (10 GB VRAM each), 40 CPU cores, 187 GiB RAM.
- **Software**: Python 3.10, PyTorch 2.14.1+cu130, RDKit 2026.09.2, AutoDock Vina 1.2.7, Meeko 0.9.0, Biopython 1.89, LightGBM, scikit-learn 1.7.2, SciPy 1.15.3, TeX Live 2026.
| **Fig. 4** (`fig4_chemical_space_and_distributions.pdf`) | `results/exp7_chem_analysis/all_qualified_mols.csv`, `chem_space_tsne.csv`, `exp7_summary.json` | `src/eval/exp7_chem_analysis_and_3d_poses.py` → `src/viz/plot_drug_chemistry_figures.py` | Joint KDE, Morgan t-SNE (perplexity=30), MW/SA violins, 6-axis radar |
| **Fig. 5** (`fig5_molecular_gallery_scaffolds_mmp.pdf`) & **Table 3** (`tab_medchem.tex`) | `results/exp7_chem_analysis/exp7_summary.json` | `src/eval/exp7_chem_analysis_and_3d_poses.py` → `src/viz/plot_drug_chemistry_figures.py` | RDKit 2D structures (`YZKC22`, `CS-1`–`CS-6`, Top-6 Murcko scaffolds, MMP-1/MMP-2 cliffs), RDKit PAINS/Brenk/NIH FilterCatalogs |
| **Fig. 6** (`fig6_3d_binding_and_ifp.pdf`) | `results/exp7_chem_analysis/exp7_summary.json`, `results/exp4_mechanism/CS_top1_{rspk,human}.pdbqt`, `highprec_redock_top15.csv` | `src/eval/exp7_chem_analysis_and_3d_poses.py` → `src/viz/plot_drug_chemistry_figures.py` | Full 3D heavy-atom ligand pose projection, Top-25 PLIP residue IFP heatmap, `ex=16` × 3-seed redocking |

## Nature-Grade Depth Upgrade Provenance (Exp 5, Exp 8, Exp 9, Exp 10, Exp 11)
| Paper Element | Source Raw Data File(s) | Generator Script | Seeds / Protocol |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`fig1_framework.pdf`) | Nature-print 4-panel schematic (upgraded v2, no PPT banner, exact `LE_0.8` & 5-membered oxadiazole-thiazole) | `image-generator` + PIL 300 DPI tight-crop export | Final print spec |
| **Fig. 7a–b** (10 ns GPU Explicit-Solvent MD) | `results/exp8_md/CS1_RsPK/{md_summary.json,md_timeseries.csv}`, `results/exp8_md/CS1_HumanPKM2/{md_summary.json,md_timeseries.csv}` | `src/eval/exp8_openmm_gpu_md.py` + `src/eval/analyze_exp8_md.py` -> `src/viz/plot_nature_upgrade_figures.py` | OpenMM 8.3.1, 2x RTX 3080, ff14SB + MMFF94s + TIP3P + 0.15M NaCl, 10 ns NPT (4 fs HMR) |
| **Fig. 7c & Supp. Table S1** (Vinardo Validation) | `results/exp9_orthogonal/{vinardo_redock.csv,exp9_summary.json}` | `src/eval/exp9_vinardo_and_multispecies_pk.py` -> `plot_nature_upgrade_figures.py` & `make_supplementary_tables.py` | AutoDock Vina 1.2.7 `sf_name='vinardo'`, $n=68$, ex=12, seed 2026 |
| **Fig. 7d & Supp. Table S2** (5-Species PK Panel) | `results/exp9_orthogonal/multispecies_pk_panel.csv` | `src/eval/exp9_vinardo_and_multispecies_pk.py` -> `plot_nature_upgrade_figures.py` & `make_supplementary_tables.py` | RsPK, 6TTF, 2VGB, 1PKN, 1PKY; 3 seeds (`2009,2025,2026`), ex=16 |
| **Fig. 8a & Supp. Table S3** (Sensitivity Sweep) | `results/summary/sensitivity_runs.csv` (24 runs) | `src/eval/run_benchmark.py --suite sensitivity` -> `plot_nature_upgrade_figures.py` & `make_supplementary_tables.py` | 3 seeds (`42,123,456`), $\kappa\in\{0,0.25,0.5,1.0,1.5\}$, $\alpha\in\{0.5,0.75,1.0\}$ |
| **Fig. 8b–c** (Calibration & Multi-Pathogen) | `results/exp10_multipathogen_calibration/{exp10_summary.json,surrogate_calibration_oof.csv}` | `src/eval/exp10_multipathogen_and_calibration.py` -> `plot_nature_upgrade_figures.py` | 5-fold Murcko-scaffold GroupKFold ($n=287$, `RS_50`, `BC_50`, `FG_50`) |
| **Fig. 8d** (Retrosynthesis & BRICS Reuse) | `results/exp11_retrosynthesis/exp11_retrosynthesis.json` | `src/eval/exp11_retrosynthesis_analysis.py` -> `plot_nature_upgrade_figures.py` | RDKit BRICS decomposition on 287 wet-lab vs. CS-1..CS-6 |
| **Supp. Table S4** (Top-20 ContraSelect SMILES) | `results/runs/*_main_ContraSelect_seed*/molecules.csv` | `src/viz/make_supplementary_tables.py` | 5 seeds (`42,123,456,789,2026`), unique top-20 |
