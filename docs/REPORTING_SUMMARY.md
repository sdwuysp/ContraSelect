# Nature Portfolio Reporting Summary Compliance Checklist (`paper/REPORTING_SUMMARY.md`)

- **Statistics & Reproducibility**:
  - Sample size: $n = 5$ independent random seeds (`42, 123, 456, 789, 2026`) for all main, ablation, and external benchmarks; $N = 287$ experimentally assayed antifungal compounds for empirical diagnosis and calibration; 3 independent Vina docking seeds (`2009, 2025, 2026`) for high-precision verification.
  - Statistical tests: Two-sided Welch's $t$-tests and Mann--Whitney $U$ tests with Holm--Bonferroni multiple-comparison adjustment, reporting exact $p$-values, adjusted $q$-values, 95% bootstrap confidence intervals, and Cohen's $d$.
  - Data exclusion: None. All valid docked molecules within the fixed oracle budget are retained in `results/runs/*/molecules.csv`.
  - Anti-leakage: Strict 5-fold Murcko-scaffold-grouped cross-validation (`GroupKFold`) verified by assertion (`zero scaffold overlap`) for phenotypic calibration and surrogate validation.
- **Software & Code**:
  - Open-source scientific stack: Python 3.10, PyTorch 2.14.1, RDKit 2026.09.2, AutoDock Vina 1.2.7, Meeko 0.9.0, Biopython 1.89, LightGBM, scikit-learn 1.7.2.
  - Full reproduction pipeline provided in `reproduce_all.sh`.
- **Data**:
  - Curated 287-compound experimental SAR dataset (`input/dataset/结构活性对应关系.xlsx` and `.mol2`/`.pdbqt` structures), *Rs*PK (UniProt A0A0K6G6B7), Human PKM2 (PDB 6TTF), and public external kinase structures (PDB 4W9W, 2BUJ).
- **Ethics & Dual-Use**:
  - Does not involve human subjects, clinical trials, protected patient records, or biological agents of concern; explicitly aims to *reduce* off-target mammalian toxicity of agricultural fungicides.
- **Limitations Disclosure**:
  - Candidly documented in `paper/sections/discussion.tex` (prospective chemical synthesis & enzymatic $\mathrm{IC}_{50}$ validation, rigid-receptor docking vs. MD/FEP, environmental fate & eco-toxicity profiling).
