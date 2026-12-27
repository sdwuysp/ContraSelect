#!/usr/bin/env bash
# End-to-End Reproduction Script for ContraSelect (Phase 0 -> Phase 6 PDF)
set -e
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=${PYTHON_BIN:-python}

echo "[1/7] Exp 1: Empirical diagnosis & 5-fold Murcko-scaffold CV calibration"
$PY src/eval/exp1_diagnosis_and_calibration.py

echo "[2/7] Exp 2: Main benchmark (7 methods x 5 seeds, budget=240 real Vina 1.2.7 calls)"
$PY src/eval/run_benchmark.py --suite main --seeds 42 123 456 789 2026 --budget 240 --batch_size 30 --exhaustiveness 4 --n_workers 30 --kappa 0.25

echo "[3/7] Exp 3: Component ablation study (5 variants x 5 seeds, budget=240)"
$PY src/eval/run_benchmark.py --suite ablation --seeds 42 123 456 789 2026 --budget 240 --batch_size 30 --exhaustiveness 4 --n_workers 30 --kappa 0.25

echo "[4/7] Exp 4: High-precision multi-seed re-docking (ex=16 x 3 seeds) & 3D contact mechanism"
$PY src/eval/exp4_highprec_and_3d_mechanism.py

echo "[5/7] Exp 6: External cross-domain validation (BIKE 4W9W vs MPSK1 2BUJ, 5 seeds)"
$PY src/eval/exp6_external_bike_mpsk1.py

echo "[6/7] Statistical aggregation, LaTeX tables, and publication-grade figures"
$PY src/eval/aggregate_stats.py
$PY src/viz/make_tables.py
$PY src/viz/plot_all_figures.py

echo "[7/7] Compile Springer Nature compatible LaTeX manuscript"
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
echo "Reproduction complete: paper/main.pdf generated."
