# drp-coldstart-benchmark

Code, locked predictions and the `dcboot` package for the article

> Akondo MN *et al.* Drug-level uncertainty in cold-start benchmarks of cancer drug response models: a locked evaluation protocol. Submitted to *PLOS Computational Biology* (2026).

The study evaluates seven models (global mean, Ridge, XGBoost, GCNPath, DeepFusionCDR, HypergraphCDR and PPG-DRN) on GDSC2 under
strict drug- and cell-blind, scaffold drug-blind and cell-blind splits, with every checkpoint locked before a single test read.
A two-way (drug × cell) cluster bootstrap, power analysis and variance decomposition show how much of the test uncertainty comes
from the small number of unseen drugs. The findings are replicated on CTRPv2 and checked against an external ChEMBL 33 audit.

## Changes in v1.0.4

Integrity check, remaining items: `kaggle_cells/gdsc2/P10_auc_and_prior_cell.py` (classical models refitted with the GDSC2 AUC
label on all 15 frozen splits, predictions locked before the single read of the AUC test labels; export of the frozen
drug-pathway prior), outputs in `data/gdsc2/P10`, `analysis/review1/s14_prior_enrichment_intervals.py` (prior enrichment with
drug-resampled intervals; needs the E10 release asset of v1.0.1) and `analysis/review1/s15_gdsc2_auc_label.py` (two-way
bootstrap for the AUC label). S1 Appendix Section S28.

## Changes in v1.0.3

Integrity check before submission (all on archived predictions; no retraining and no new test read):
`analysis/review1/s13_integrity_check.py` (seed-averaged PPG-DRN over five seeds; two-way bootstrap for within-drug
ranking; S1 Appendix Section S27), `analysis/figures/fig9_external.py` (Fig 5 with pooled, drug-level and within-drug
ranking by similarity), `DATA_LICENSES.md` (licence of every data folder) and exact versions in `requirements.txt`.

## Changes in v1.0.2

Analyses added for the internal review of the manuscript (all on locked predictions; every new model run was locked before
its single test read): BCa and t-based interval calibration (`analysis/review1/s2b_simulation_bca.py`,
`s11_t_interval_verdicts.py`); five training seeds of PPG-DRN per strict replicate (`kaggle_cells/gdsc2/PPG_SEED2_cell.py`,
`data/ppg_drn/seeds2`, `analysis/review1/s8b_seed_variance_5seeds.py`) and a crossed random-effects decomposition of the
error (`s12_crossed_variance_decomposition.py`); CTRPv2 replication with training-only cell features
(`kaggle_cells/ctrp/P9A_ctrp_trainonly_pca_cell.py`, `data/ctrp/P9A`); decomposition of the external error
(`analysis/posthoc/external_decomposition.py`); training histories of all deep models (`data/deep_models`); updated figure
scripts. Model checkpoints of the new seed runs are attached to the GitHub release as `PPG_SEED2_CHECKPOINTS.zip`.

## Quick start

```bash
git clone https://github.com/NafizNoyon/drp-coldstart-benchmark.git
cd drp-coldstart-benchmark
python -m pip install -r requirements.txt
bash reproduce.sh            # about 10 min on 2 CPU cores, plus a one-off 520 MB download of CTRPv2 from Zenodo
```

`reproduce.sh` does eight things, in order:

1. checks the SHA-256 hash of every archived input file (`MANIFEST_SHA256.txt`);
2. installs `dcboot` and runs its tests, one of which reproduces the published strict-mean interval
   (PPG-DRN minus global mean, −0.234 [−0.627, 0.179]);
3. runs the main statistical analysis (`analysis/e11_main`): bootstrap intervals for all 35 model × run combinations and the
   Holm-corrected paired comparisons; four gates confirm the input hashes, completeness, label agreement and the recorded RMSEs;
4. runs the Review 1 analyses (`analysis/review1`): per-replicate and joint strict-mean comparisons, variance decomposition,
   minimum detectable differences, drugs needed, the bootstrap calibration simulation and the 288-cell sensitivity check,
   then compares every regenerated table with the archived copy in `expected/` (relative tolerance 1e-9);
5. downloads the public CTRPv2 responses (DrEval release, Zenodo 10.5281/zenodo.23159774), checks their SHA-256 against the
   value recorded before the replication, re-evaluates the five locked CTRPv2 prediction files (`analysis/ctrp`) and compares
   the result tables with the archived ones;
6. re-runs the remaining post hoc analyses (`analysis/posthoc`): within-assay-range sensitivity, ranking granularity and the
   selected-epoch analysis, plus the pathway consensus and drug case studies when `E10_DIR` points to the unzipped
   integrated-gradients archive (`NAFIZ_E10_EXPLAINABILITY.zip`, attached to the GitHub release), and compares every table
   with the archived copy;
7. redraws Figures 1, 4 and the CTRPv2 replication figure;
8. stops with a non-zero exit code if any check fails.

Faithfulness and stability of the explanations (Tables S22-S23) and the ChEMBL 33 external audit (Tables S17-S21) were
computed in the Kaggle cells `E10` and `E09_*`; their outputs are archived and are not recomputed.

Model training and test-set evaluation ran once on Kaggle and are not repeated: GPU training is not bitwise reproducible, and
re-reading the test labels would break the single-read design. All analyses start from the archived, hash-checked predictions.

## Layout

```
dcboot/            Python package: two-way cluster bootstrap, Holm correction, power and variance decomposition (MIT)
analysis/
  e11_main/        main bootstrap and paired comparisons (protocol.json: B = 2000, seed 20261101)
  review1/         power, variance decomposition, calibration (percentile, BCa, t), t-interval verdicts, seed variance
                   (five seeds), crossed random-effects decomposition, ablation table; expected/ holds archived outputs
  ctrp/            CTRPv2 replication: re-evaluation of the locked predictions (same code as the Kaggle cell C3)
  posthoc/         within-range, ranking granularity, selected epochs, pathway consensus, drug case studies and
                   decomposition of the external error
  figures/         figure scripts and shared style
kaggle_cells/      the cells that produced the frozen data, locked models and predictions (see kaggle_cells/README.md)
data/              archived predictions and audit tables (see data/README.md)
tools/             output comparison and the CTRPv2 download used by reproduce.sh
```

## dcboot

```bash
pip install ./dcboot
dcboot compare predictions.csv --a modelA --b modelB --y y --drug drug --cell cell --ci t
```

See `dcboot/README.md`. With about 21 test drugs the percentile interval covered 90–93% in simulation and the `t` interval 92–95%,
so minimum detectable differences from either are slight underestimates.

## Software used for the archived re-run

Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, Matplotlib 3.11, PyArrow. Older versions listed in `requirements.txt` should
give the same numbers; the bootstrap uses `numpy.random.default_rng` with fixed seeds.

## Licence and citation

Code: MIT (`LICENSE`). Please cite the article and the Zenodo archive (`CITATION.cff`). The data files are not covered by the
MIT licence: each data folder, its source and the source's terms are listed in `DATA_LICENSES.md` (files derived from
ChEMBL are shared under CC BY-SA 3.0; GDSC-derived files are for non-commercial research under the GDSC terms).

Contact: Md Nafiz Akondo (ORCID 0009-0007-7956-4173).
