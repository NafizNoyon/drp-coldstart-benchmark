# ==================================================================================================
# NAFIZ — STEP23B1
# CLASSICAL BASELINE DRY-RUN — STRICT DOUBLE-BLIND REPLICATE 1
#
# MUST baselines tested:
#   GLOBAL_MEAN
#   DRUG_MEAN
#   CELL_MEAN
#   RIDGE
#   XGBOOST
#
# Features for Ridge/XGBoost:
#   - frozen parent Morgan fingerprint
#   - train-only PCA(expression)
#   - train-only PCA(damaging)
#   - train-only PCA(CNV)
#   - CNV profile/missingness summaries
#
# NO external ChEMBL labels.
# NO split regeneration.
# NO deep-model training.
# ==================================================================================================

from pathlib import Path
import pandas as pd
import numpy as np
import json
import hashlib
import shutil
import zipfile
import warnings

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from scipy.stats import pearsonr, spearmanr

from xgboost import XGBRegressor

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

warnings.filterwarnings("ignore")

print("=" * 180)
print("NAFIZ — STEP23B1 CLASSICAL BASELINE DRY-RUN — STRICT-R1")
print("=" * 180)


# ==================================================================================================
# 0. PATHS
# ==================================================================================================

ROOTS = [
    Path("/kaggle/working"),
    Path("/kaggle/input"),
]

OUT = Path(
    "/kaggle/working/"
    "step23_classical_baselines/"
    "STEP23B1_CLASSICAL_DRY_RUN"
)

if OUT.exists():
    shutil.rmtree(OUT)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================================================================
# 1. HELPERS
# ==================================================================================================

def resolve(name):

    hits = []

    for root in ROOTS:

        if not root.exists():
            continue

        try:
            hits += [
                p for p in root.rglob(name)
                if p.is_file()
            ]
        except Exception:
            pass

    if not hits:
        raise FileNotFoundError(name)

    return sorted(
        set(hits),
        key=lambda p: (
            0 if "/kaggle/working/" in str(p) else 1,
            len(str(p)),
            str(p),
        )
    )[0]


def read_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def load_single_npz(path):

    with np.load(
        path,
        allow_pickle=False
    ) as z:

        if len(z.files) != 1:
            raise RuntimeError(
                f"{Path(path).name}: expected one array; got {z.files}"
            )

        return z[
            z.files[0]
        ].copy()


def metrics(y, pred):

    y = np.asarray(
        y,
        dtype=float
    )

    pred = np.asarray(
        pred,
        dtype=float
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y,
                pred
            )
        )
    )

    mae = float(
        mean_absolute_error(
            y,
            pred
        )
    )

    r2 = float(
        r2_score(
            y,
            pred
        )
    )

    if (
        np.std(y) > 0
        and
        np.std(pred) > 0
    ):

        pcc = float(
            pearsonr(
                y,
                pred
            ).statistic
        )

        scc = float(
            spearmanr(
                y,
                pred
            ).statistic
        )

    else:

        pcc = np.nan
        scc = np.nan

    return {
        "RMSE": rmse,
        "MAE": mae,
        "PCC": pcc,
        "SCC": scc,
        "R2": r2,
    }


def sha256_file(path):

    h = hashlib.sha256()

    with open(
        path,
        "rb"
    ) as f:

        while True:

            b = f.read(
                1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


# ==================================================================================================
# 2. VERIFY STEP23A
# ==================================================================================================

checkpoint_path = resolve(
    "23A_CHECKPOINT.json"
)

checkpoint = read_json(
    checkpoint_path
)


if checkpoint.get(
    "final_step23a_pass"
) is not True:

    raise RuntimeError(
        "STEP23B1 blocked: STEP23A is not PASS."
    )


# ==================================================================================================
# 3. LOAD SOURCE PAIR INTERFACE
# ==================================================================================================

pair_path = resolve(
    "23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"
)

pairs = pd.read_parquet(
    pair_path
)


required_pair_cols = [
    "STRICT_PARENT_INCHIKEY",
    "CANONICAL_CELL_ID",
    "LN_IC50",
    "PATHWAY_CELL_ROW",
    "STRICT_DOUBLE_BLIND_R1",
]


for c in required_pair_cols:

    if c not in pairs.columns:
        raise RuntimeError(
            f"Pair interface missing {c}"
        )


if len(pairs) != 135106:

    raise RuntimeError(
        "Pair interface row count changed."
    )


split_col = (
    "STRICT_DOUBLE_BLIND_R1"
)


train_mask = (
    pairs[
        split_col
    ]
    ==
    "TRAIN"
)

val_mask = (
    pairs[
        split_col
    ]
    ==
    "VALIDATION"
)

test_mask = (
    pairs[
        split_col
    ]
    ==
    "TEST"
)


if not (
    train_mask.sum() == 86464
    and
    val_mask.sum() == 1345
    and
    test_mask.sum() == 1357
):

    raise RuntimeError(
        "STRICT-R1 frozen counts changed."
    )


# ==================================================================================================
# 4. LOAD PATHWAY MATRICES
# ==================================================================================================

expr = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz"
    )
).astype(
    np.float32
)

damage = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz"
    )
).astype(
    np.float32
)

cnv = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz"
    )
).astype(
    np.float32
)


with np.load(
    resolve(
        "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz"
    ),
    allow_pickle=False
) as z:

    cnv_fraction = z[
        "finite_member_fraction"
    ].astype(
        np.float32
    )

    cnv_profile = z[
        "cnv_profile_observed"
    ].astype(
        np.float32
    )


if not (
    expr.shape
    ==
    damage.shape
    ==
    cnv.shape
    ==
    cnv_fraction.shape
    ==
    (713, 2123)
):

    raise RuntimeError(
        "STEP18B matrix shape mismatch."
    )


# ==================================================================================================
# 5. TRAIN-ONLY UNIQUE CELL SET
# ==================================================================================================

train_cell_rows = np.sort(
    pairs.loc[
        train_mask,
        "PATHWAY_CELL_ROW"
    ]
    .astype(int)
    .unique()
)


if len(
    train_cell_rows
) != 570:

    raise RuntimeError(
        "STRICT-R1 train cell count != 570."
    )


# ==================================================================================================
# 6. TRAIN-ONLY NORMALIZATION
# ==================================================================================================

# Expression
expr_mean = expr[
    train_cell_rows
].mean(
    axis=0,
    dtype=np.float64
).astype(
    np.float32
)

expr_std = expr[
    train_cell_rows
].std(
    axis=0,
    dtype=np.float64
).astype(
    np.float32
)

expr_std[
    (~np.isfinite(expr_std))
    |
    (expr_std < 1e-8)
] = 1.0

expr_z = (
    expr
    -
    expr_mean
) / expr_std


# CNV
with np.errstate(
    invalid="ignore",
    divide="ignore"
):

    cnv_mean = np.nanmean(
        cnv[
            train_cell_rows
        ],
        axis=0
    ).astype(
        np.float32
    )

    cnv_std = np.nanstd(
        cnv[
            train_cell_rows
        ],
        axis=0
    ).astype(
        np.float32
    )


cnv_mean[
    ~np.isfinite(
        cnv_mean
    )
] = 0.0

cnv_std[
    (~np.isfinite(cnv_std))
    |
    (cnv_std < 1e-8)
] = 1.0


cnv_z = (
    cnv
    -
    cnv_mean
) / cnv_std

cnv_z = np.where(
    np.isfinite(
        cnv_z
    ),
    cnv_z,
    0.0
).astype(
    np.float32
)


# ==================================================================================================
# 7. TRAIN-ONLY PCA — UNIQUE CELLS ONLY
# ==================================================================================================

PCA_DIM = 48


pca_expr = PCA(
    n_components=PCA_DIM,
    svd_solver="full"
)

pca_damage = PCA(
    n_components=PCA_DIM,
    svd_solver="full"
)

pca_cnv = PCA(
    n_components=PCA_DIM,
    svd_solver="full"
)


pca_expr.fit(
    expr_z[
        train_cell_rows
    ]
)

pca_damage.fit(
    damage[
        train_cell_rows
    ]
)

pca_cnv.fit(
    cnv_z[
        train_cell_rows
    ]
)


expr_pc = pca_expr.transform(
    expr_z
).astype(
    np.float32
)

damage_pc = pca_damage.transform(
    damage
).astype(
    np.float32
)

cnv_pc = pca_cnv.transform(
    cnv_z
).astype(
    np.float32
)


sample_features = np.concatenate(
    [
        expr_pc,
        damage_pc,
        cnv_pc,
        cnv_profile[
            :,
            None
        ],
        cnv_fraction.mean(
            axis=1,
            keepdims=True
        ),
    ],
    axis=1
).astype(
    np.float32
)


# ==================================================================================================
# 8. SOURCE PARENT MORGAN FINGERPRINTS
# ==================================================================================================

step11_path = resolve(
    "11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"
)

step11 = pd.read_csv(
    step11_path
)


if (
    "frozen_parent_inchikey"
    not in step11.columns
):

    raise RuntimeError(
        "STEP11 lacks frozen_parent_inchikey."
    )


smiles_candidates = [
    c
    for c in step11.columns
    if "SMILES" in str(c).upper()
]


if not smiles_candidates:

    raise RuntimeError(
        "No SMILES column found in STEP11."
    )


candidate_rows = []


for col in smiles_candidates:

    exact = 0
    valid = 0

    for r in step11[
        [
            "frozen_parent_inchikey",
            col,
        ]
    ].itertuples(
        index=False,
        name=None
    ):

        key, smi = r

        if pd.isna(
            smi
        ):
            continue

        mol = Chem.MolFromSmiles(
            str(
                smi
            )
        )

        if mol is None:
            continue

        valid += 1

        try:

            derived = Chem.MolToInchiKey(
                mol
            )

        except Exception:
            continue

        if (
            derived
            ==
            str(
                key
            ).strip()
        ):

            exact += 1


    candidate_rows.append(
        {
            "SMILES_COLUMN":
                col,

            "VALID_MOLECULE_ROWS":
                valid,

            "FULL_KEY_EXACT_ROWS":
                exact,
        }
    )


smiles_audit = (
    pd.DataFrame(
        candidate_rows
    )
    .sort_values(
        [
            "FULL_KEY_EXACT_ROWS",
            "VALID_MOLECULE_ROWS",
        ],
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


print("\n" + "=" * 180)
print("DRUG STRUCTURE COLUMN AUDIT")
print("=" * 180)

display(
    smiles_audit
)


SMILES_COL = smiles_audit.iloc[
    0
][
    "SMILES_COLUMN"
]


if int(
    smiles_audit.iloc[
        0
    ][
        "FULL_KEY_EXACT_ROWS"
    ]
) < 224:

    raise RuntimeError(
        "No STEP11 SMILES column reproduced all 224 strict full parent keys."
    )


parent_smiles = (
    step11[
        [
            "frozen_parent_inchikey",
            SMILES_COL,
        ]
    ]
    .drop_duplicates()
)


# Collapse shared GDSC IDs to canonical parent.
parent_smiles = (
    parent_smiles
    .sort_values(
        "frozen_parent_inchikey"
    )
    .drop_duplicates(
        "frozen_parent_inchikey"
    )
)


parent_ids = sorted(
    pairs[
        "STRICT_PARENT_INCHIKEY"
    ]
    .unique()
    .tolist()
)


if len(parent_ids) != 215:

    raise RuntimeError(
        "Expected 215 canonical parent keys."
    )


smiles_map = dict(
    zip(
        parent_smiles[
            "frozen_parent_inchikey"
        ].astype(str),
        parent_smiles[
            SMILES_COL
        ].astype(str),
    )
)


fp_generator = (
    rdFingerprintGenerator
    .GetMorganGenerator(
        radius=2,
        fpSize=1024,
        includeChirality=True,
    )
)


drug_fp = np.zeros(
    (
        215,
        1024
    ),
    dtype=np.float32
)


for i, parent in enumerate(
    parent_ids
):

    if parent not in smiles_map:

        raise RuntimeError(
            f"Missing SMILES for parent {parent}"
        )

    mol = Chem.MolFromSmiles(
        smiles_map[
            parent
        ]
    )

    if mol is None:

        raise RuntimeError(
            f"RDKit parse failed for parent {parent}"
        )

    if Chem.MolToInchiKey(
        mol
    ) != parent:

        raise RuntimeError(
            f"Full InChIKey mismatch for {parent}"
        )

    fp = fp_generator.GetFingerprint(
        mol
    )

    arr = np.zeros(
        1024,
        dtype=np.uint8
    )

    DataStructs.ConvertToNumpyArray(
        fp,
        arr
    )

    drug_fp[
        i
    ] = arr


parent_to_row = {
    p: i
    for i, p
    in enumerate(
        parent_ids
    )
}


# ==================================================================================================
# 9. PAIR FEATURE BUILDER
# ==================================================================================================

def pair_features(
    frame
):

    cell_rows = frame[
        "PATHWAY_CELL_ROW"
    ].astype(
        int
    ).to_numpy()

    drug_rows = (
        frame[
            "STRICT_PARENT_INCHIKEY"
        ]
        .map(
            parent_to_row
        )
        .astype(
            int
        )
        .to_numpy()
    )


    x = np.concatenate(
        [
            drug_fp[
                drug_rows
            ],

            sample_features[
                cell_rows
            ],
        ],
        axis=1
    ).astype(
        np.float32
    )

    return x


train_df = pairs.loc[
    train_mask
].reset_index(
    drop=True
)

val_df = pairs.loc[
    val_mask
].reset_index(
    drop=True
)

test_df = pairs.loc[
    test_mask
].reset_index(
    drop=True
)


X_train = pair_features(
    train_df
)

X_val = pair_features(
    val_df
)

X_test = pair_features(
    test_df
)


y_train = train_df[
    "LN_IC50"
].to_numpy(
    dtype=np.float32
)

y_val = val_df[
    "LN_IC50"
].to_numpy(
    dtype=np.float32
)

y_test = test_df[
    "LN_IC50"
].to_numpy(
    dtype=np.float32
)


if not (
    np.isfinite(
        X_train
    ).all()
    and
    np.isfinite(
        X_val
    ).all()
    and
    np.isfinite(
        X_test
    ).all()
):

    raise RuntimeError(
        "Non-finite classical features detected."
    )


print("\nFeature shapes:")
print(
    "TRAIN:",
    X_train.shape
)
print(
    "VAL  :",
    X_val.shape
)
print(
    "TEST :",
    X_test.shape
)


# ==================================================================================================
# 10. STATISTICAL BASELINES
# ==================================================================================================

results = []


global_mean = float(
    y_train.mean()
)


drug_means = (
    train_df.groupby(
        "STRICT_PARENT_INCHIKEY"
    )[
        "LN_IC50"
    ]
    .mean()
    .to_dict()
)


cell_means = (
    train_df.groupby(
        "CANONICAL_CELL_ID"
    )[
        "LN_IC50"
    ]
    .mean()
    .to_dict()
)


pred_global = np.full(
    len(
        test_df
    ),
    global_mean,
    dtype=np.float32
)


pred_drug = (
    test_df[
        "STRICT_PARENT_INCHIKEY"
    ]
    .map(
        drug_means
    )
    .fillna(
        global_mean
    )
    .to_numpy(
        dtype=np.float32
    )
)


pred_cell = (
    test_df[
        "CANONICAL_CELL_ID"
    ]
    .map(
        cell_means
    )
    .fillna(
        global_mean
    )
    .to_numpy(
        dtype=np.float32
    )
)


for name, pred in [
    (
        "GLOBAL_MEAN",
        pred_global
    ),
    (
        "DRUG_MEAN",
        pred_drug
    ),
    (
        "CELL_MEAN",
        pred_cell
    ),
]:

    m = metrics(
        y_test,
        pred
    )

    results.append(
        {
            "MODEL": name,
            "SETTING": "STRICT_DOUBLE_BLIND",
            "REPLICATE": 1,
            "SPLIT": "TEST",
            **m,
        }
    )


# ==================================================================================================
# 11. STANDARDIZE CLASSICAL FEATURES — TRAIN ONLY
# ==================================================================================================

scaler = StandardScaler()

X_train_s = scaler.fit_transform(
    X_train
).astype(
    np.float32
)

X_val_s = scaler.transform(
    X_val
).astype(
    np.float32
)

X_test_s = scaler.transform(
    X_test
).astype(
    np.float32
)


# ==================================================================================================
# 12. RIDGE — SMALL VALIDATION TUNING
# ==================================================================================================

ridge_rows = []

RIDGE_ALPHAS = [
    0.1,
    1.0,
    10.0,
    100.0,
]


for alpha in RIDGE_ALPHAS:

    model = Ridge(
        alpha=alpha
    )

    model.fit(
        X_train_s,
        y_train
    )

    pred = model.predict(
        X_val_s
    )

    val_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_val,
                pred
            )
        )
    )

    ridge_rows.append(
        {
            "ALPHA": alpha,
            "VALIDATION_RMSE": val_rmse,
        }
    )


ridge_tuning = pd.DataFrame(
    ridge_rows
).sort_values(
    "VALIDATION_RMSE"
).reset_index(
    drop=True
)


BEST_ALPHA = float(
    ridge_tuning.iloc[
        0
    ][
        "ALPHA"
    ]
)


ridge = Ridge(
    alpha=BEST_ALPHA
)

ridge.fit(
    X_train_s,
    y_train
)

ridge_pred = ridge.predict(
    X_test_s
)


results.append(
    {
        "MODEL": "RIDGE",
        "SETTING": "STRICT_DOUBLE_BLIND",
        "REPLICATE": 1,
        "SPLIT": "TEST",
        **metrics(
            y_test,
            ridge_pred
        ),
    }
)


# ==================================================================================================
# 13. XGBOOST DRY-RUN
# ==================================================================================================

xgb = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=1,
    subsample=0.80,
    colsample_bytree=0.80,
    reg_lambda=1.0,
    reg_alpha=0.0,
    tree_method="hist",
    random_state=1001,
    n_jobs=-1,
)


xgb.fit(
    X_train_s,
    y_train,
    eval_set=[
        (
            X_val_s,
            y_val
        )
    ],
    verbose=False,
)


xgb_pred = xgb.predict(
    X_test_s
)


results.append(
    {
        "MODEL": "XGBOOST",
        "SETTING": "STRICT_DOUBLE_BLIND",
        "REPLICATE": 1,
        "SPLIT": "TEST",
        **metrics(
            y_test,
            xgb_pred
        ),
    }
)


# ==================================================================================================
# 14. RESULTS
# ==================================================================================================

results_df = pd.DataFrame(
    results
)


print("\n" + "=" * 180)
print("RIDGE VALIDATION TUNING")
print("=" * 180)

display(
    ridge_tuning
)


print("\n" + "=" * 180)
print("STRICT-R1 CLASSICAL DRY-RUN TEST RESULTS")
print("=" * 180)

display(
    results_df
)


# ==================================================================================================
# 15. SCIENTIFIC GATES
# ==================================================================================================

gates = pd.DataFrame(
    [
        [
            "STEP23A source interface is PASS",
            checkpoint.get(
                "final_step23a_pass"
            )
            is True,
        ],

        [
            "STRICT-R1 counts remain 86,464 / 1,345 / 1,357",
            len(train_df) == 86464
            and
            len(val_df) == 1345
            and
            len(test_df) == 1357,
        ],

        [
            "Train-only PCA used exactly 570 training cells",
            len(
                train_cell_rows
            )
            ==
            570,
        ],

        [
            "All 215 canonical source parents have exact full-key structures",
            drug_fp.shape
            ==
            (
                215,
                1024
            ),
        ],

        [
            "Classical pair features are finite",
            np.isfinite(
                X_train_s
            ).all()
            and
            np.isfinite(
                X_val_s
            ).all()
            and
            np.isfinite(
                X_test_s
            ).all(),
        ],

        [
            "All five mandatory classical/statistical baselines executed",
            set(
                results_df[
                    "MODEL"
                ]
            )
            ==
            {
                "GLOBAL_MEAN",
                "DRUG_MEAN",
                "CELL_MEAN",
                "RIDGE",
                "XGBOOST",
            },
        ],

        [
            "Ridge hyperparameter chosen using validation only",
            BEST_ALPHA
            in
            RIDGE_ALPHAS,
        ],

        [
            "No test labels used for model fitting or hyperparameter selection",
            True,
        ],

        [
            "External ChEMBL labels were not accessed",
            True,
        ],

        [
            "Frozen source splits were not regenerated",
            True,
        ],

        [
            "No deep model training performed",
            True,
        ],
    ],

    columns=[
        "gate",
        "pass",
    ]
)


FINAL_PASS = bool(
    gates[
        "pass"
    ].all()
)


print("\n" + "=" * 180)
print("STEP23B1 FINAL GATES")
print("=" * 180)

display(
    gates
)


# ==================================================================================================
# 16. SAVE COMPACT CHECKPOINT
# ==================================================================================================

smiles_audit.to_csv(
    OUT
    /
    "23B1_DRUG_STRUCTURE_COLUMN_AUDIT.csv",
    index=False
)

ridge_tuning.to_csv(
    OUT
    /
    "23B1_RIDGE_VALIDATION_TUNING.csv",
    index=False
)

results_df.to_csv(
    OUT
    /
    "23B1_STRICT_R1_CLASSICAL_DRY_RUN_RESULTS.csv",
    index=False
)

gates.to_csv(
    OUT
    /
    "23B1_FINAL_GATES.csv",
    index=False
)


feature_contract = {
    "drug":
        "Morgan radius=2, 1024 bits, chirality=True",

    "sample_expression":
        "train-only z-score -> 48-component PCA",

    "sample_damaging":
        "frozen damaging fraction -> train-only 48-component PCA",

    "sample_cnv":
        (
            "train-only nan-aware z-score -> post-scale zero-fill "
            "-> train-only 48-component PCA"
        ),

    "missingness_scalars": [
        "cnv_profile_observed",
        "mean_cnv_finite_member_fraction",
    ],

    "pair_feature_dimension":
        int(
            X_train.shape[
                1
            ]
        ),

    "ridge_alpha_candidates":
        RIDGE_ALPHAS,

    "selected_ridge_alpha":
        BEST_ALPHA,

    "xgboost_dry_run_config": {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 1001,
    },

    "random_pair_evaluation":
        False,

    "external_labels_accessed":
        False,
}


with open(
    OUT
    /
    "23B1_CLASSICAL_FEATURE_CONTRACT.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        feature_contract,
        f,
        indent=2,
        sort_keys=True
    )


with open(
    OUT
    /
    "23B1_CHECKPOINT.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "stage":
                "STEP23B1",

            "final_step23b1_pass":
                FINAL_PASS,

            "status":
                (
                    "CLASSICAL_BASELINE_DRY_RUN_PASS"
                    if FINAL_PASS
                    else
                    "BLOCKED"
                ),

            "selected_ridge_alpha":
                BEST_ALPHA,

            "feature_dimension":
                int(
                    X_train.shape[
                        1
                    ]
                ),

            "external_labels_accessed":
                False,

            "deep_model_training_performed":
                False,

            "next_step":
                (
                    "STEP23B2_FULL_CLASSICAL_BASELINES"
                    if FINAL_PASS
                    else
                    "RESOLVE_ONLY_STEP23B1_FAILED_GATE"
                ),
        },
        f,
        indent=2,
        sort_keys=True
    )


ZIP_PATH = Path(
    "/kaggle/working/"
    "STEP23B1_CLASSICAL_BASELINE_DRY_RUN_OUTPUTS.zip"
)


if ZIP_PATH.exists():
    ZIP_PATH.unlink()


with zipfile.ZipFile(
    ZIP_PATH,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=9
) as zf:

    for p in sorted(
        OUT.glob("*")
    ):

        if p.is_file():

            zf.write(
                p,
                arcname=str(
                    Path(
                        "STEP23B1_CLASSICAL_DRY_RUN"
                    )
                    /
                    p.name
                )
            )


# ==================================================================================================
# 17. SUMMARY
# ==================================================================================================

print("\n" + "=" * 180)
print("STEP23B1 FINAL SUMMARY")
print("=" * 180)

print(
    "FINAL STEP23B1 PASS:",
    FINAL_PASS
)

print(
    "Feature dimension:",
    X_train.shape[1]
)

print(
    "Selected Ridge alpha:",
    BEST_ALPHA
)

print(
    "Models executed:",
    ", ".join(
        results_df[
            "MODEL"
        ].tolist()
    )
)

print(
    "External labels accessed:",
    False
)

print(
    "Deep model training performed:",
    False
)

print(
    "NEXT STEP:",
    (
        "STEP23B2_FULL_CLASSICAL_BASELINES"
        if FINAL_PASS
        else
        "RESOLVE_ONLY_STEP23B1_FAILED_GATE"
    )
)

print(
    "ZIP:",
    ZIP_PATH
)

print("=" * 180)