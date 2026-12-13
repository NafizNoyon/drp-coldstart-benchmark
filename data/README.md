# Archived data

Every file here is listed with its SHA-256 hash in `../MANIFEST_SHA256.txt`; `reproduce.sh` checks them first.

| Folder | Contents |
|---|---|
| `gdsc2/` | `E11_MATCHED_TEST_PREDICTIONS.parquet` (test predictions of the four deep models, 5 runs), `23B2_*` (classical baselines: predictions, metrics, audit, gates), `11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv`, `STEP12/` (response-quality policy freeze; the master table is gzip-compressed) |
| `gdsc2/R4`, `gdsc2/E10R` | Re-tuned classical models (per-split ridge penalty, tuned XGBoost; locked before their test read) and explanation controls |
| `ppg_drn/` | PPG-DRN run summaries, test predictions and training records (`full/`), ablation runs (`ablations/`), training seeds 52xx/53xx (`seeds/`, 6 Dec) and 54xx/55xx (`seeds2/`, 13 Dec), each locked before its single test read. Model weights are on Zenodo and in the GitHub release. |
| `deep_models/` | Training histories of GCNPath, DeepFusionCDR and HypergraphCDR (all 15 runs) |
| `external/` | ChEMBL 33 external audit: locked predictions (`E09_2`) and evaluation (`E09_3`) |
| `ctrp/` | CTRPv2 replication: drug, cell and pair tables without response values (`C0`), protocol and split assignments hashed before any label was read (`C1`), locked predictions and tuning records (`C2`), test evaluation (`C3`), and the training-only cell-feature sensitivity analysis (`P9A`, locked before a second reading of the CTRPv2 test labels) |

Larger files are attached to the GitHub release instead of the repository: the integrated-gradients arrays
(`NAFIZ_E10_EXPLAINABILITY.zip`, 79 MB) and the PPG-DRN checkpoints (`PPG_SEED2_CHECKPOINTS.zip` for seeds 54xx/55xx).
Raw inputs are public and are not redistributed: GDSC2, DepMap 26Q1, Reactome, ChEMBL 33 and 37, and CTRPv2 as released with DrEval
(Zenodo 10.5281/zenodo.23159774).
