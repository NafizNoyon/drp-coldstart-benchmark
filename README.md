# drp-coldstart-benchmark

Code, locked predictions and the `dcboot` package for the article

> Akondo MN *et al.* Drug sampling limits model comparison in cold-start cancer drug response prediction. *In preparation* (2026).

The study evaluates seven models (global mean, Ridge, XGBoost, GCNPath, DeepFusionCDR, HypergraphCDR and PPG-DRN) on GDSC2 under
strict drug- and cell-blind, scaffold drug-blind and cell-blind splits, with every checkpoint locked before a single test read.
A two-way (drug × cell) cluster bootstrap, power analysis and variance decomposition show how much of the test uncertainty comes
from the small number of unseen drugs. The findings are replicated on CTRPv2 and checked against an external ChEMBL 33 audit.

## Quick start

```bash
git clone https://github.com/NafizNoyon/drp-coldstart-benchmark.git
cd drp-coldstart-benchmark
python -m pip install -r requirements.txt
bash reproduce.sh            # about 10 min on 2 CPU cores
```

`reproduce.sh` does six things, in order:

1. checks the SHA-256 hash of every archived input file (`MANIFEST_SHA256.txt`);
2. installs `dcboot` and runs its tests, one of which reproduces the published strict-mean interval
   (PPG-DRN minus global mean, −0.234 [−0.627, 0.179]);
3. runs the main statistical analysis (`analysis/e11_main`): bootstrap intervals for all 35 model × run combinations and the
   Holm-corrected paired comparisons; four gates confirm the input hashes, completeness, label agreement and the recorded RMSEs;
4. runs the Review 1 analyses (`analysis/review1`): per-replicate and joint strict-mean comparisons, variance decomposition,
   minimum detectable differences, drugs needed, the bootstrap calibration simulation and the 288-cell sensitivity check,
   then compares every regenerated table with the archived copy in `expected/` (relative tolerance 1e-9);
5. redraws Figures 1, 4 and the CTRPv2 replication figure;
6. stops with a non-zero exit code if any check fails.

Model training and test-set evaluation ran once on Kaggle and are not repeated: GPU training is not bitwise reproducible, and
re-reading the test labels would break the single-read design. All analyses start from the archived, hash-checked predictions.

## Layout

```
dcboot/            Python package: two-way cluster bootstrap, Holm correction, power and variance decomposition (MIT)
analysis/
  e11_main/        main bootstrap and paired comparisons (protocol.json: B = 2000, seed 20261101)
  review1/         power, variance decomposition, calibration simulation; expected/ holds the archived outputs
  figures/         figure scripts and shared style
kaggle_cells/      the cells that produced the frozen data, locked models and predictions (see kaggle_cells/README.md)
data/              archived predictions and audit tables (see data/README.md)
tools/             output comparison used by reproduce.sh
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

Code: MIT (`LICENSE`). Please cite the article and the Zenodo archive (`CITATION.cff`). Data from GDSC2, DepMap, Reactome,
ChEMBL and CTRPv2 remain under their original licences.

Contact: Md Nafiz Akondo (ORCID 0009-0007-7956-4173).
