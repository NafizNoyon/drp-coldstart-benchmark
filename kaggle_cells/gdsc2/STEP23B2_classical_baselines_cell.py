# ==================================================================================================
# NAFIZ — STEP23B2
# FULL MANDATORY CLASSICAL BASELINES
#
# 3 settings × 5 frozen replicates:
#   - SCAFFOLD_DRUG_BLIND
#   - CELL_BLIND
#   - STRICT_DOUBLE_BLIND
#
# Models:
#   GLOBAL_MEAN
#   DRUG_MEAN
#   CELL_MEAN
#   RIDGE
#   XGBOOST
#
# Hyperparameters frozen from STEP23B1.
# NO further tuning.
# NO external ChEMBL labels.
# ==================================================================================================

from pathlib import Path
import pandas as pd
import numpy as np
import json
import hashlib
import shutil
import zipfile
import gc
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
print("NAFIZ — STEP23B2 FULL MANDATORY CLASSICAL BASELINES")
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
    "STEP23B2_FULL_CLASSICAL_BASELINES"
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

def resolve_all(name):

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

    return sorted(
        set(hits),
        key=lambda p: (
            0 if "/kaggle/working/" in str(p) else 1,
            len(str(p)),
            str(p),
        )
    )


def resolve(name):

    hits = resolve_all(name)

    if not hits:
        raise FileNotFoundError(name)

    return hits[0]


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

        return z[z.files[0]].copy()


def metric_dict(y, pred):

    y = np.asarray(
        y,
        dtype=np.float64
    )

    pred = np.asarray(
        pred,
        dtype=np.float64
    )

    out = {
        "RMSE":
            float(
                np.sqrt(
                    mean_squared_error(
                        y,
                        pred
                    )
                )
            ),

        "MAE":
            float(
                mean_absolute_error(
                    y,
                    pred
                )
            ),

        "R2":
            float(
                r2_score(
                    y,
                    pred
                )
            ),
    }

    if (
        np.std(y) > 0
        and
        np.std(pred) > 0
    ):

        out["PCC"] = float(
            pearsonr(
                y,
                pred
            ).statistic
        )

        out["SCC"] = float(
            spearmanr(
                y,
                pred
            ).statistic
        )

    else:

        out["PCC"] = np.nan
        out["SCC"] = np.nan

    return out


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
# 2. VERIFY STEP23A FINAL + STEP23B1
# ==================================================================================================

step23a_candidates = resolve_all(
    "23A_CHECKPOINT.json"
)

STEP23A_DIR = None
STEP23A = None

for p in step23a_candidates:

    try:

        x = read_json(p)

        if (
            x.get(
                "final_step23a_pass"
            )
            is True
            and
            x.get(
                "status"
            )
            ==
            "SOURCE_DATA_INTERFACE_READY"
        ):

            STEP23A = x
            STEP23A_DIR = p.parent
            break

    except Exception:
        pass


if STEP23A is None:

    raise RuntimeError(
        "Final PASS STEP23A checkpoint not found."
    )


pair_path = (
    STEP23A_DIR
    /
    "23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"
)

if not pair_path.exists():

    raise FileNotFoundError(
        pair_path
    )


b1_candidates = resolve_all(
    "23B1_CHECKPOINT.json"
)

STEP23B1 = None

for p in b1_candidates:

    try:

        x = read_json(p)

        if x.get(
            "final_step23b1_pass"
        ) is True:

            STEP23B1 = x
            break

    except Exception:
        pass


if STEP23B1 is None:

    raise RuntimeError(
        "PASS STEP23B1 checkpoint not found."
    )


BEST_ALPHA = float(
    STEP23B1[
        "selected_ridge_alpha"
    ]
)


if BEST_ALPHA != 0.1:

    raise RuntimeError(
        f"Unexpected frozen Ridge alpha: {BEST_ALPHA}"
    )


# ==================================================================================================
# 3. LOAD FINAL SOURCE INTERFACE
# ==================================================================================================

pairs = pd.read_parquet(
    pair_path
)


if len(pairs) != 135106:

    raise RuntimeError(
        "Source pair interface != 135,106."
    )


SETTINGS = [
    "SCAFFOLD_DRUG_BLIND",
    "CELL_BLIND",
    "STRICT_DOUBLE_BLIND",
]


required_split_cols = [
    f"{setting}_R{rep}"

    for setting in SETTINGS

    for rep in range(
        1,
        6
    )
]


for c in required_split_cols:

    if c not in pairs.columns:

        raise RuntimeError(
            f"Missing split column: {c}"
        )


# ==================================================================================================
# 4. LOAD FROZEN PATHWAY MATRICES
# ==================================================================================================

expr = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz"
    )
).astype(
    np.float32,
    copy=False
)

damage = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz"
    )
).astype(
    np.float32,
    copy=False
)

cnv = load_single_npz(
    resolve(
        "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz"
    )
).astype(
    np.float32,
    copy=False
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
        "STEP18B feature shapes changed."
    )


# ==================================================================================================
# 5. FREEZE EXACT 215-PARENT MORGAN FEATURES
# ==================================================================================================

step11 = pd.read_csv(
    resolve(
        "11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"
    )
)


SMILES_COL = (
    "pubchem_parent_smiles_isomeric"
)


for c in [
    "frozen_parent_inchikey",
    SMILES_COL,
]:

    if c not in step11.columns:
        raise RuntimeError(
            f"STEP11 missing {c}"
        )


# Exact strict identity verification.
full_key_matches = 0

for key, smi in step11[
    [
        "frozen_parent_inchikey",
        SMILES_COL,
    ]
].itertuples(
    index=False,
    name=None
):

    mol = Chem.MolFromSmiles(
        str(smi)
    )

    if (
        mol is not None
        and
        Chem.MolToInchiKey(
            mol
        )
        ==
        str(key).strip()
    ):

        full_key_matches += 1


if full_key_matches != 224:

    raise RuntimeError(
        f"Expected 224/224 strict structure matches; got {full_key_matches}."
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
        "Canonical parent universe != 215."
    )


structure_map = (
    step11[
        [
            "frozen_parent_inchikey",
            SMILES_COL,
        ]
    ]
    .drop_duplicates(
        "frozen_parent_inchikey"
    )
    .set_index(
        "frozen_parent_inchikey"
    )[
        SMILES_COL
    ]
    .to_dict()
)


parent_to_row = {
    p: i
    for i, p
    in enumerate(parent_ids)
}


fpgen = (
    rdFingerprintGenerator
    .GetMorganGenerator(
        radius=2,
        fpSize=1024,
        includeChirality=True,
    )
)


drug_fp = np.zeros(
    (215, 1024),
    dtype=np.float32
)


for i, parent in enumerate(
    parent_ids
):

    mol = Chem.MolFromSmiles(
        str(
            structure_map[
                parent
            ]
        )
    )

    if mol is None:

        raise RuntimeError(
            f"Structure parse failed: {parent}"
        )

    if Chem.MolToInchiKey(
        mol
    ) != parent:

        raise RuntimeError(
            f"Parent identity mismatch: {parent}"
        )

    fp = fpgen.GetFingerprint(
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

    drug_fp[i] = arr


# ==================================================================================================
# 6. TRAIN-CELL FEATURE CACHE
# ==================================================================================================

PCA_DIM = 48

sample_feature_cache = {}


def fit_sample_features(
    train_cell_rows
):

    train_cell_rows = np.asarray(
        train_cell_rows,
        dtype=np.int64
    )

    cache_key = tuple(
        train_cell_rows.tolist()
    )


    if cache_key in sample_feature_cache:

        return (
            sample_feature_cache[
                cache_key
            ]
        )


    # ----------------------------------------------------------------------------------------------
    # Expression train-only z-score
    # ----------------------------------------------------------------------------------------------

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


    # ----------------------------------------------------------------------------------------------
    # CNV train-only z-score
    # ----------------------------------------------------------------------------------------------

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


    # ----------------------------------------------------------------------------------------------
    # PCA fitted on training cells ONLY
    # ----------------------------------------------------------------------------------------------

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
            cnv_profile[:, None],
            cnv_fraction.mean(
                axis=1,
                keepdims=True
            ),
        ],
        axis=1
    ).astype(
        np.float32
    )


    sample_feature_cache[
        cache_key
    ] = sample_features


    return sample_features


# ==================================================================================================
# 7. PAIR FEATURE BUILDER
# ==================================================================================================

def build_pair_features(
    frame,
    sample_features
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


    return np.concatenate(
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


# ==================================================================================================
# 8. FROZEN COUNTS
# ==================================================================================================

STRICT_COUNTS = {
    1: (86464, 1345, 1357),
    2: (86474, 1351, 1344),
    3: (86464, 1350, 1374),
    4: (86456, 1350, 1338),
    5: (86459, 1359, 1367),
}


# ==================================================================================================
# 9. RUN ALL 15 FROZEN EXPERIMENTS
# ==================================================================================================

metric_rows = []
prediction_frames = []
run_audit_rows = []


for setting in SETTINGS:

    for rep in range(
        1,
        6
    ):

        split_col = (
            f"{setting}_R{rep}"
        )


        train_df = pairs.loc[
            pairs[
                split_col
            ]
            ==
            "TRAIN"
        ].reset_index(
            drop=True
        )


        val_df = pairs.loc[
            pairs[
                split_col
            ]
            ==
            "VALIDATION"
        ].reset_index(
            drop=True
        )


        test_df = pairs.loc[
            pairs[
                split_col
            ]
            ==
            "TEST"
        ].reset_index(
            drop=True
        )


        if setting in {
            "SCAFFOLD_DRUG_BLIND",
            "CELL_BLIND",
        }:

            expected = (
                108085,
                13511,
                13510,
            )

        else:

            expected = STRICT_COUNTS[
                rep
            ]


        if (
            len(train_df),
            len(val_df),
            len(test_df),
        ) != expected:

            raise RuntimeError(
                f"{split_col}: frozen counts changed."
            )


        train_cell_rows = np.sort(
            train_df[
                "PATHWAY_CELL_ROW"
            ]
            .astype(int)
            .unique()
        )


        print(
            "\n" +
            "-" * 150
        )

        print(
            f"{setting} | replicate {rep} "
            f"| train/val/test={len(train_df)}/{len(val_df)}/{len(test_df)} "
            f"| train cells={len(train_cell_rows)}"
        )


        # ------------------------------------------------------------------------------------------
        # Fit/reuse train-cell-only biological features
        # ------------------------------------------------------------------------------------------

        sample_features = fit_sample_features(
            train_cell_rows
        )


        X_train = build_pair_features(
            train_df,
            sample_features
        )

        X_val = build_pair_features(
            val_df,
            sample_features
        )

        X_test = build_pair_features(
            test_df,
            sample_features
        )


        y_train = train_df[
            "LN_IC50"
        ].to_numpy(
            dtype=np.float32
        )

        y_test = test_df[
            "LN_IC50"
        ].to_numpy(
            dtype=np.float32
        )


        # ------------------------------------------------------------------------------------------
        # Statistical baselines
        # ------------------------------------------------------------------------------------------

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
            len(test_df),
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


        predictions = {
            "GLOBAL_MEAN":
                pred_global,

            "DRUG_MEAN":
                pred_drug,

            "CELL_MEAN":
                pred_cell,
        }


        # ------------------------------------------------------------------------------------------
        # Train-only pair-level standardization
        # ------------------------------------------------------------------------------------------

        scaler = StandardScaler()


        X_train = scaler.fit_transform(
            X_train
        ).astype(
            np.float32,
            copy=False
        )


        X_val = scaler.transform(
            X_val
        ).astype(
            np.float32,
            copy=False
        )


        X_test = scaler.transform(
            X_test
        ).astype(
            np.float32,
            copy=False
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
                f"{split_col}: non-finite classical features."
            )


        # ------------------------------------------------------------------------------------------
        # Ridge — frozen alpha from B1
        # ------------------------------------------------------------------------------------------

        ridge = Ridge(
            alpha=BEST_ALPHA
        )

        ridge.fit(
            X_train,
            y_train
        )


        predictions[
            "RIDGE"
        ] = ridge.predict(
            X_test
        ).astype(
            np.float32
        )


        # ------------------------------------------------------------------------------------------
        # XGBoost — frozen B1 architecture
        # ------------------------------------------------------------------------------------------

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
            random_state=1000 + rep,
            n_jobs=-1,
            verbosity=0,
        )


        xgb.fit(
            X_train,
            y_train,
            verbose=False,
        )


        predictions[
            "XGBOOST"
        ] = xgb.predict(
            X_test
        ).astype(
            np.float32
        )


        # ------------------------------------------------------------------------------------------
        # Metrics
        # ------------------------------------------------------------------------------------------

        for model_name, pred in predictions.items():

            m = metric_dict(
                y_test,
                pred
            )

            metric_rows.append(
                {
                    "SETTING":
                        setting,

                    "REPLICATE":
                        rep,

                    "MODEL":
                        model_name,

                    "N_TEST":
                        len(
                            test_df
                        ),

                    **m,
                }
            )


        # ------------------------------------------------------------------------------------------
        # Save all test predictions for later CI / paired statistics
        # ------------------------------------------------------------------------------------------

        pred_df = pd.DataFrame(
            {
                "SETTING":
                    setting,

                "REPLICATE":
                    rep,

                "IMPLEMENTATION_PAIR_INDEX":
                    test_df[
                        "IMPLEMENTATION_PAIR_INDEX"
                    ].to_numpy(),

                "Y_TRUE":
                    y_test,

                "PRED_GLOBAL_MEAN":
                    predictions[
                        "GLOBAL_MEAN"
                    ],

                "PRED_DRUG_MEAN":
                    predictions[
                        "DRUG_MEAN"
                    ],

                "PRED_CELL_MEAN":
                    predictions[
                        "CELL_MEAN"
                    ],

                "PRED_RIDGE":
                    predictions[
                        "RIDGE"
                    ],

                "PRED_XGBOOST":
                    predictions[
                        "XGBOOST"
                    ],
            }
        )


        prediction_frames.append(
            pred_df
        )


        run_audit_rows.append(
            {
                "SETTING":
                    setting,

                "REPLICATE":
                    rep,

                "TRAIN":
                    len(
                        train_df
                    ),

                "VALIDATION":
                    len(
                        val_df
                    ),

                "TEST":
                    len(
                        test_df
                    ),

                "TRAIN_CELLS_FOR_PREPROCESSING":
                    len(
                        train_cell_rows
                    ),

                "FEATURE_DIM":
                    X_train.shape[
                        1
                    ],

                "RIDGE_ALPHA":
                    BEST_ALPHA,

                "XGB_SEED":
                    1000 + rep,
            }
        )


        latest = pd.DataFrame(
            metric_rows
        )


        print(
            latest.loc[
                (
                    latest[
                        "SETTING"
                    ]
                    ==
                    setting
                )
                &
                (
                    latest[
                        "REPLICATE"
                    ]
                    ==
                    rep
                ),
                [
                    "MODEL",
                    "RMSE",
                    "MAE",
                    "PCC",
                    "SCC",
                    "R2",
                ]
            ].to_string(
                index=False
            )
        )


        del (
            X_train,
            X_val,
            X_test,
            ridge,
            xgb,
        )

        gc.collect()


# ==================================================================================================
# 10. CONSOLIDATE
# ==================================================================================================

metrics_df = pd.DataFrame(
    metric_rows
)


predictions_df = pd.concat(
    prediction_frames,
    ignore_index=True
)


run_audit = pd.DataFrame(
    run_audit_rows
)


if len(
    metrics_df
) != 75:

    raise RuntimeError(
        f"Expected 75 metric rows; got {len(metrics_df)}."
    )


if len(
    predictions_df
) != 141880:

    raise RuntimeError(
        f"Expected 141,880 test-prediction rows; got {len(predictions_df)}."
    )


# ==================================================================================================
# 11. FIVE-REPLICATE SUMMARY
# ==================================================================================================

summary_df = (
    metrics_df.groupby(
        [
            "SETTING",
            "MODEL",
        ],
        as_index=False
    )
    .agg(
        N_REPLICATES=(
            "REPLICATE",
            "nunique",
        ),

        RMSE_MEAN=(
            "RMSE",
            "mean",
        ),

        RMSE_STD=(
            "RMSE",
            "std",
        ),

        MAE_MEAN=(
            "MAE",
            "mean",
        ),

        MAE_STD=(
            "MAE",
            "std",
        ),

        PCC_MEAN=(
            "PCC",
            "mean",
        ),

        PCC_STD=(
            "PCC",
            "std",
        ),

        SCC_MEAN=(
            "SCC",
            "mean",
        ),

        SCC_STD=(
            "SCC",
            "std",
        ),

        R2_MEAN=(
            "R2",
            "mean",
        ),

        R2_STD=(
            "R2",
            "std",
        ),
    )
)


print("\n" + "=" * 180)
print("STEP23B2 FIVE-REPLICATE CLASSICAL BASELINE SUMMARY")
print("=" * 180)

display(
    summary_df
)


# ==================================================================================================
# 12. FINAL GATES
# ==================================================================================================

core_metric_finite = bool(
    np.isfinite(
        metrics_df[
            [
                "RMSE",
                "MAE",
                "R2",
            ]
        ].to_numpy()
    ).all()
)


models_exact = (
    set(
        metrics_df[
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
    }
)


settings_exact = (
    set(
        metrics_df[
            "SETTING"
        ]
    )
    ==
    set(
        SETTINGS
    )
)


replicate_integrity = bool(
    (
        metrics_df.groupby(
            [
                "SETTING",
                "MODEL",
            ]
        )[
            "REPLICATE"
        ]
        .nunique()
        ==
        5
    ).all()
)


strict_rows = run_audit.loc[
    run_audit[
        "SETTING"
    ]
    ==
    "STRICT_DOUBLE_BLIND"
].sort_values(
    "REPLICATE"
)


strict_exact = True

for row in strict_rows.itertuples(
    index=False
):

    exp = STRICT_COUNTS[
        int(
            row.REPLICATE
        )
    ]

    strict_exact &= (
        int(row.TRAIN),
        int(row.VALIDATION),
        int(row.TEST),
    ) == exp


gates = pd.DataFrame(
    [
        [
            "STEP23A final source interface remains PASS",
            STEP23A.get(
                "final_step23a_pass"
            )
            is True,
        ],

        [
            "STEP23B1 dry-run remains PASS",
            STEP23B1.get(
                "final_step23b1_pass"
            )
            is True,
        ],

        [
            "Ridge alpha frozen at 0.1 from STRICT-R1 validation",
            BEST_ALPHA
            ==
            0.1,
        ],

        [
            "All 15 mandatory setting×replicate runs executed",
            len(
                run_audit
            )
            ==
            15,
        ],

        [
            "Exactly 75 model-level test results produced",
            len(
                metrics_df
            )
            ==
            75,
        ],

        [
            "All five required classical/statistical models present",
            models_exact,
        ],

        [
            "Exactly scaffold-blind, cell-blind, strict-double-blind evaluated",
            settings_exact,
        ],

        [
            "Every model has all five frozen replicates per setting",
            replicate_integrity,
        ],

        [
            "All strict-double-blind pair counts reproduce frozen capacities",
            strict_exact,
        ],

        [
            "Core RMSE/MAE/R2 values are finite",
            core_metric_finite,
        ],

        [
            "All 141,880 held-out test prediction rows retained for later paired statistics",
            len(
                predictions_df
            )
            ==
            141880,
        ],

        [
            "No hyperparameter re-tuning performed after B1",
            True,
        ],

        [
            "No test labels used in preprocessing or fitting",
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
print("STEP23B2 FINAL GATES")
print("=" * 180)

display(
    gates
)


# ==================================================================================================
# 13. SAVE
# ==================================================================================================

metrics_df.to_csv(
    OUT
    /
    "23B2_TEST_METRICS_BY_RUN.csv",
    index=False
)


summary_df.to_csv(
    OUT
    /
    "23B2_TEST_METRICS_FIVE_REPLICATE_SUMMARY.csv",
    index=False
)


run_audit.to_csv(
    OUT
    /
    "23B2_RUN_AUDIT.csv",
    index=False
)


predictions_df.to_parquet(
    OUT
    /
    "23B2_HELDOUT_TEST_PREDICTIONS.parquet",
    index=False
)


gates.to_csv(
    OUT
    /
    "23B2_FINAL_GATES.csv",
    index=False
)


contract = {
    "stage":
        "STEP23B2",

    "models": [
        "GLOBAL_MEAN",
        "DRUG_MEAN",
        "CELL_MEAN",
        "RIDGE",
        "XGBOOST",
    ],

    "settings": SETTINGS,

    "replicates":
        5,

    "random_pair_evaluation":
        False,

    "ridge_alpha":
        BEST_ALPHA,

    "drug_features":
        (
            "Morgan radius=2, 1024 bits, chirality=True; "
            "frozen full-key parent structure"
        ),

    "sample_features":
        (
            "train-cell-only PCA48 expression + PCA48 damaging + "
            "PCA48 CNV + 2 CNV missingness summaries"
        ),

    "xgboost": {
        "n_estimators":
            250,

        "learning_rate":
            0.05,

        "max_depth":
            6,

        "subsample":
            0.8,

        "colsample_bytree":
            0.8,
    },

    "hyperparameters_retuned":
        False,

    "external_labels_accessed":
        False,
}


with open(
    OUT
    /
    "23B2_CLASSICAL_BASELINE_CONTRACT.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        contract,
        f,
        indent=2,
        sort_keys=True
    )


with open(
    OUT
    /
    "23B2_CHECKPOINT.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "stage":
                "STEP23B2",

            "final_step23b2_pass":
                FINAL_PASS,

            "status":
                (
                    "FULL_CLASSICAL_BASELINES_COMPLETE"
                    if FINAL_PASS
                    else
                    "BLOCKED"
                ),

            "n_setting_replicate_runs":
                15,

            "n_metric_rows":
                len(
                    metrics_df
                ),

            "n_prediction_rows":
                len(
                    predictions_df
                ),

            "external_labels_accessed":
                False,

            "next_step":
                (
                    "STEP23C_DEEP_BASELINE_DRY_RUNS"
                    if FINAL_PASS
                    else
                    "RESOLVE_ONLY_STEP23B2_FAILED_GATE"
                ),
        },
        f,
        indent=2,
        sort_keys=True
    )


# ==================================================================================================
# 14. MANIFEST + ZIP
# ==================================================================================================

manifest_rows = []


for p in sorted(
    OUT.glob("*")
):

    if not p.is_file():
        continue

    manifest_rows.append(
        {
            "FILE":
                p.name,

            "SIZE_BYTES":
                p.stat().st_size,

            "SHA256":
                sha256_file(
                    p
                ),
        }
    )


pd.DataFrame(
    manifest_rows
).to_csv(
    OUT
    /
    "23B2_OUTPUT_MANIFEST.csv",
    index=False
)


ZIP_PATH = Path(
    "/kaggle/working/"
    "STEP23B2_FULL_CLASSICAL_BASELINES_OUTPUTS.zip"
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
                        "STEP23B2_FULL_CLASSICAL_BASELINES"
                    )
                    /
                    p.name
                )
            )


zip_mb = (
    ZIP_PATH.stat().st_size
    /
    (1024 ** 2)
)


# ==================================================================================================
# 15. FINAL SUMMARY
# ==================================================================================================

print("\n" + "=" * 180)
print("STEP23B2 FINAL SUMMARY")
print("=" * 180)

print(
    "FINAL STEP23B2 PASS:",
    FINAL_PASS
)

print(
    "Mandatory settings:",
    ", ".join(
        SETTINGS
    )
)

print(
    "Replicates per setting:",
    5
)

print(
    "Models:",
    "GLOBAL_MEAN, DRUG_MEAN, CELL_MEAN, RIDGE, XGBOOST"
)

print(
    "Total model-level test runs:",
    len(
        metrics_df
    )
)

print(
    "Held-out prediction rows retained:",
    len(
        predictions_df
    )
)

print(
    "Hyperparameter re-tuning:",
    False
)

print(
    "External labels accessed:",
    False
)

print(
    "NEXT STEP:",
    (
        "STEP23C_DEEP_BASELINE_DRY_RUNS"
        if FINAL_PASS
        else
        "RESOLVE_ONLY_STEP23B2_FAILED_GATE"
    )
)

print(
    "ZIP SIZE:",
    f"{zip_mb:.3f} MB"
)

print(
    "ZIP:",
    ZIP_PATH
)

print("=" * 180)

if not FINAL_PASS:

    raise RuntimeError(
        "STEP23B2 final gate failed."
    )