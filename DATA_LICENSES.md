# Data licences

The code in this repository is released under the MIT licence (`LICENSE`). The MIT licence does **not** apply to the data
files listed below. Each data folder contains values derived from public resources and remains subject to the terms of its
source. Use the files for non-commercial research, attribute the sources, and cite the original publications listed in the
article.

| Folder | Content | Derived from | Terms of the source |
|---|---|---|---|
| `data/gdsc2/STEP12/` | Frozen GDSC2 response table (released ln IC50 values, assay-range flags, quality policy) | GDSC2, Wellcome Sanger Institute | GDSC data-sharing and usage terms (https://www.cancerrxgene.org/legal); non-commercial research use; no resale or commercial services |
| `data/gdsc2/` (other files), `data/ppg_drn/`, `data/deep_models/` | Split assignments, model predictions, training histories and labels of test pairs | GDSC2 responses; DepMap 26Q1 omics; Reactome pathways | GDSC terms as above; DepMap public data (Broad Institute) CC BY 4.0; Reactome CC BY 4.0 |
| `data/gdsc2/P10/PPG1_DRUG_PATHWAY_PRIOR.npz` | Binary drug–pathway target prior | ChEMBL 37 (mechanisms and binding assays), UniProt, Reactome | ChEMBL: CC BY-SA 3.0; this file is shared under CC BY-SA 3.0 |
| `data/external/` | External cohort pairs, predictions and labels | ChEMBL release 33 (labels), ChEMBL 33 and 37 (target priors) | ChEMBL: CC BY-SA 3.0. Files in this folder are shared under CC BY-SA 3.0 |
| `data/ctrp/` | CTRPv2 splits, predictions and evaluation outputs | CTRPv2 as released with DrEval (Zenodo 10.5281/zenodo.23159774) | Terms of the Zenodo record and of the original CTRP release (Broad Institute) |

The raw source files themselves are not redistributed: `reproduce.sh` downloads the public CTRPv2 file and checks its hash,
and the Kaggle cells in `kaggle_cells/` document how every derived table was built from the public releases.

If you are a rights holder and believe a file should not be redistributed here, please open an issue; the file will be
replaced with a download-and-build script.
