#!/usr/bin/env bash
# Re-runs every statistical analysis and figure of the manuscript from the archived prediction files.
# Model training and test-set evaluation ran on Kaggle (kaggle_cells/) and are NOT repeated here.
# Typical runtime on a laptop: 20-40 min (the bootstrap calibration simulation takes most of it).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

echo "== 1/6 checksums of archived inputs"
sha256sum --quiet -c MANIFEST_SHA256.txt

echo "== 2/6 install and test dcboot"
python -m pip install --quiet ./dcboot pytest
python -m pytest -q dcboot/tests

echo "== 3/6 E11 statistical analysis (GDSC2, Tables S11-S15)"
python analysis/e11_main/e11.py | tail -3

echo "== 4/6 Review-1 analyses: power, variance decomposition, calibration (Tables S8-S10, S33-S34)"
cd analysis/review1
python s0_reproduce.py
python s1_power.py
python s2_simulation.py
python s3_cells288.py
python s4_make_supp.py
python "$ROOT/tools/compare_outputs.py" out expected
cd "$ROOT"

echo "== 5/6 figures"
mkdir -p analysis/figures/data analysis/figures/out
cp analysis/review1/out/P2_*.csv analysis/figures/data/
cp data/ctrp/NAFIZ_CTRP/C3/CTRP_C3_*.csv analysis/figures/data/
for f in fig1_design fig7_power_and_ranking fig8_ctrp_replication; do python "analysis/figures/$f.py"; done

echo "== 6/6 done: outputs in analysis/*/out and analysis/figures/out"
