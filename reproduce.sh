#!/usr/bin/env bash
# Re-runs every statistical analysis and figure of the manuscript from the archived prediction files.
# Model training and test-set evaluation ran on Kaggle (kaggle_cells/) and are NOT repeated here.
# Runtime: about 10 min on 2 CPU cores, plus the one-off download of CTRPv2.zip (about 520 MB) from Zenodo.
# Set CTRPV2_CSV=/path/to/CTRPv2.csv to use a copy you already have, and E10_DIR=/path/to/unzipped/NAFIZ_E10_EXPLAINABILITY
# (Zenodo) to include the explanation post hoc tables.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)

echo "== 1/8 checksums of archived inputs"
sha256sum --quiet -c MANIFEST_SHA256.txt

echo "== 2/8 install and test dcboot"
python -m pip install --quiet ./dcboot pytest
python -m pytest -q dcboot/tests

echo "== 3/8 E11 statistical analysis (GDSC2, Tables S4-S7)"
python analysis/e11_main/e11.py | tail -3

echo "== 4/8 Review-1 analyses: power, variance decomposition, calibration (Tables S8-S10, S33-S34)"
cd analysis/review1
python s0_reproduce.py
python s1_power.py
python s2_simulation.py
python s3_cells288.py
python s4_make_supp.py
python "$ROOT/tools/compare_outputs.py" out expected
cd "$ROOT"

echo "== 5/8 CTRPv2 replication: re-evaluation of the locked predictions (Tables S30-S32)"
CSV=${CTRPV2_CSV:-$(python tools/get_ctrpv2.py)}
cd analysis/ctrp
python c3_reproduce.py "$CSV" | tail -1
python "$ROOT/tools/compare_outputs.py" out expected
cd "$ROOT"

echo "== 6/8 post hoc analyses: within-range (S11-S13), ranking granularity (S14-S15), selected epochs (S16)"
cd analysis/posthoc
python within_range.py > /dev/null
python granularity.py > /dev/null
python epochs.py > /dev/null
if [ -n "${E10_DIR:-}" ]; then
  python xai_posthoc.py "$E10_DIR" > /dev/null          # consensus pathways (S24) and case studies (S25)
else
  echo "   E10_DIR not set: skipping S24-S25 (needs NAFIZ_E10_EXPLAINABILITY.zip from the Zenodo record)"
fi
SKIP=XAI_; [ -n "${E10_DIR:-}" ] && SKIP=""
python "$ROOT/tools/compare_outputs.py" out expected "$SKIP"
cd "$ROOT"

echo "== 7/8 figures"
mkdir -p analysis/figures/data analysis/figures/out
cp analysis/review1/out/P2_*.csv analysis/figures/data/
cp analysis/ctrp/out/CTRP_C3_*.csv analysis/figures/data/
for f in fig1_design fig7_power_and_ranking fig8_ctrp_replication; do python "analysis/figures/$f.py"; done

echo "== 8/8 done: outputs in analysis/*/out and analysis/figures/out"
