
"""PPG_DRN frozen data module (NAFIZ). TRAIN-only preprocessing. TEST labels only via load_test_labels()."""
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PAIR_INDEX = "IMPLEMENTATION_PAIR_INDEX"
SPLIT_COLS = ([f"SCAFFOLD_DRUG_BLIND_R{r}" for r in range(1, 6)]
              + [f"CELL_BLIND_R{r}" for r in range(1, 6)]
              + [f"STRICT_DOUBLE_BLIND_R{r}" for r in range(1, 6)])

def frozen_split_sha(pairs_path):
    df = pd.read_parquet(pairs_path, columns=[PAIR_INDEX, *SPLIT_COLS])
    df = df.sort_values(PAIR_INDEX, kind="mergesort").reset_index(drop=True)
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()

def load_run_frame(pairs_path, run):
    """Identities + split labels for one run. No response values."""
    df = pd.read_parquet(pairs_path, columns=[PAIR_INDEX, "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", run])
    return df.rename(columns={run: "SPLIT"}).sort_values(PAIR_INDEX, kind="mergesort").reset_index(drop=True)

def load_labels(pairs_path, run, parts=("TRAIN", "VALIDATION")):
    """Response values for the requested partitions only (parquet row filter). Never pass TEST here."""
    assert "TEST" not in parts, "TEST labels must be loaded with load_test_labels() after the lock"
    t = pq.read_table(pairs_path, columns=[PAIR_INDEX, "LN_IC50", run], filters=[(run, "in", list(parts))])
    return t.to_pandas().rename(columns={run: "SPLIT"})

def load_test_labels(pairs_path, run, lock_file):
    """Only callable once a durable lock file exists (written after the best checkpoint is frozen)."""
    import json, os
    assert os.path.exists(lock_file), "TEST lock file missing"
    lock = json.load(open(lock_file))
    assert lock.get("best_checkpoint_locked") is True and lock.get("run") == run
    t = pq.read_table(pairs_path, columns=[PAIR_INDEX, "LN_IC50", run], filters=[(run, "in", ["TEST"])])
    return t.to_pandas().rename(columns={run: "SPLIT"})

def _one(z):
    return z["values"] if "values" in z.files else z[z.files[0]]

def build_cell_tensor(expr_npz, dmg_npz, cnv_npz, cnv_masks_npz, train_cells):
    """[713, 2123, 6] float32. Scalers fitted on TRAIN cells only.
    0 expr z | 1 damaging fraction | 2 CNV z (missing->0) | 3 CNV finite-member fraction |
    4 CNV profile observed | 5 damaging observed"""
    expr = _one(np.load(expr_npz)).astype(np.float64)
    dmg = _one(np.load(dmg_npz)).astype(np.float32)
    cnv = _one(np.load(cnv_npz)).astype(np.float64)
    masks = np.load(cnv_masks_npz)
    frac = masks["finite_member_fraction"].astype(np.float32)
    obs = masks["cnv_profile_observed"].astype(np.float32)
    tc = np.asarray(sorted(set(int(c) for c in train_cells)))
    mu_e = expr[tc].mean(0); sd_e = expr[tc].std(0); sd_e[sd_e < 1e-6] = 1.0
    cnv_tr = cnv[tc]
    with np.errstate(all="ignore"):
        mu_c = np.nanmean(cnv_tr, 0); sd_c = np.nanstd(cnv_tr, 0)
    mu_c = np.where(np.isfinite(mu_c), mu_c, 0.0); sd_c = np.where(np.isfinite(sd_c) & (sd_c >= 1e-6), sd_c, 1.0)
    z_c = (cnv - mu_c) / sd_c
    z_c[~np.isfinite(z_c)] = 0.0
    X = np.zeros((expr.shape[0], expr.shape[1], 6), np.float32)
    X[..., 0] = ((expr - mu_e) / sd_e).astype(np.float32)
    X[..., 1] = dmg
    X[..., 2] = z_c.astype(np.float32)
    X[..., 3] = frac
    X[..., 4] = obs[:, None]
    X[..., 5] = 1.0
    scaler = dict(n_train_cells=int(len(tc)), expr_mean=mu_e.astype(np.float32), expr_std=sd_e.astype(np.float32),
                  cnv_mean=mu_c.astype(np.float32), cnv_std=sd_c.astype(np.float32),
                  n_train_cells_with_cnv=int(obs[tc].sum()))
    return X, scaler
