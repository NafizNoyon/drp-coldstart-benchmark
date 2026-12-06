# Kaggle cells

These cells produced the frozen data, models and locked predictions. They ran on Kaggle (T4 GPU where noted in each header)
and read Kaggle datasets by name, so they are archived for transparency and are not part of `reproduce.sh`.
Each cell checks its inputs by SHA-256 and refuses to overwrite a locked output.

| Folder | Cells (run order) | What they do |
|---|---|---|
| `gdsc2/` | `PPG0`–`PPG2` | PPG-DRN data contract, smoke test, training/validation-only checks |
| | `PPG3`, `PPG3A` | five locked PPG-DRN runs and the missing-modality test (E08) |
| | `PPG4`, `PPG4A` | ablations (E07) |
| | `T5F1`, `T5F2` | HypergraphCDR five-run audit |
| | `E09_0`–`E09_3` | ChEMBL 33 external audit: protocol, mapping, locked predictions, single label read |
| | `E10` | integrated-gradients explanations |
| | `E11_0`, `E11_0B` | matched prediction file for all seven models and its inventory |
| `ctrp/` | `C0b`, `C1`, `C2`, `C3` | CTRPv2 replication: identifier mapping, protocol and splits (hashed before labels), training and prediction lock, single test read |

Note on `C3`: the archived file has one line, added after the run, that skips the global-mean pairs in the variance
decomposition for the two secondary labels. The archived outputs were produced without it, and `analysis/ctrp/c3_reproduce.py`
omits it so that the re-run matches them exactly.

Not included yet: the CTRPv2 cell `C0a` (download and first mapping) and the cells of the earlier GDSC2 steps (cohort, feature
freeze, splits, classical baselines, GCNPath and DeepFusionCDR). Their outputs are archived in `data/` and dated in Table S35.
