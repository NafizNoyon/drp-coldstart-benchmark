# ==================================================================================================
# NAFIZ — PPG_DRN-2
# FROZEN DATA MODULE (TRAIN-only preprocessing) + STRICT R1 REAL TRAIN-BATCH SMOKE TEST
#
# GPU      : ON (T4)
# INTERNET : OFF
# ATTACH   : nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint,
#            nafiz-step16-final-biological-prior-checkpoints
#            (+ PPG_DRN-1 outputs in /kaggle/working, or the uploaded NAFIZ_PPG_DRN_0_1_HANDOFF dataset)
#
# Labels: TRAIN + VALIDATION only, read with a parquet row filter. TEST response values are NEVER read.
# NO optimizer step. NO training. NO split change.
# ==================================================================================================

import json, time, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

print("=" * 100)
print("NAFIZ — PPG_DRN-2 | DATA MODULE + STRICT R1 TRAIN-ONLY PREPROCESSING + REAL TRAIN-BATCH SMOKE")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
OUT = ROOT / "PPG2_STRICT_R1"
OUT.mkdir(parents=True, exist_ok=True)
RUN, SEED = "STRICT_DOUBLE_BLIND_R1", 5101
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
gates, notes = {}, {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def locate(name, sha=None):
    """Prefer this session's /kaggle/working copy, else an attached dataset. Verify SHA when given."""
    hits = sorted(ROOT.rglob(name)) + sorted(INPUT.rglob(name))
    for h in hits:
        if sha is None or sha256_file(h) == sha:
            return h
    raise FileNotFoundError(f"{name} with SHA {sha} not found in /kaggle/working or /kaggle/input")

def find_one(name):
    hits = sorted(INPUT.rglob(name))
    shas = {sha256_file(h) for h in hits}
    if len(shas) != 1:
        raise FileNotFoundError(f"{name}: copies={len(hits)} distinct={len(shas)}")
    return hits[0]

# --------------------------------------------------------------------------------------------------
# 1. FROZEN PPG_DRN-1 ARTIFACTS
# --------------------------------------------------------------------------------------------------
print("\n[1] PPG_DRN-1 ARTIFACTS")
assert torch.cuda.is_available(), "Enable GPU (T4)."
DEV = torch.device("cuda:0")
model_path = locate("ppg_drn_model.py", MODEL_SHA)
rep1 = json.loads(locate("PPG1_REPORT.json").read_text())
assert rep1["model_source_sha256"] == MODEL_SHA and not rep1["failed"]
graph_path = locate("PPG1_DRUG_GRAPHS_MORGAN.npz", rep1["graph_npz_sha256"])
prior_path = locate("PPG1_DRUG_PATHWAY_PRIOR.npz", rep1["prior_npz_sha256"])
ns = {}
exec(compile(model_path.read_text(), str(model_path), "exec"), ns)
PPGDRN, modality_dropout = ns["PPGDRN"], ns["modality_dropout"]
print("    model:", model_path, "| SHA exact")
print("    graphs + prior: SHA exact vs PPG1_REPORT")

# --------------------------------------------------------------------------------------------------
# 2. DATA MODULE SOURCE (written with SHA256; all training cells import THIS exact file)
# --------------------------------------------------------------------------------------------------
DATA_SRC = r'''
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
'''
data_path = ROOT / "ppg_drn_data.py"
data_path.write_text(DATA_SRC, encoding="utf-8")
DATA_SHA = sha256_file(data_path)
dns = {}
exec(compile(DATA_SRC, str(data_path), "exec"), dns)
print("\n[2] DATA MODULE:", data_path.name, "| SHA256:", DATA_SHA)

# --------------------------------------------------------------------------------------------------
# 3. STRICT R1 IDENTITIES + FROZEN SPLIT
# --------------------------------------------------------------------------------------------------
print("\n[3] STRICT R1 IDENTITIES")
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
gates["FROZEN_SPLIT_SHA_EXACT"] = dns["frozen_split_sha"](PAIRS) == EXPECTED_SPLIT_SHA
fr = dns["load_run_frame"](PAIRS, RUN)
cnt = fr.SPLIT.value_counts().to_dict()
gates["R1_COUNTS"] = tuple(cnt.get(k, 0) for k in ("TRAIN", "VALIDATION", "TEST", "UNUSED")) == (86464, 1345, 1357, 45940)
tr, va, te = (fr.SPLIT == "TRAIN"), (fr.SPLIT == "VALIDATION"), (fr.SPLIT == "TEST")
train_cells = set(fr.loc[tr, "PATHWAY_CELL_ROW"]); held_cells = set(fr.loc[va | te, "PATHWAY_CELL_ROW"])
train_drugs = set(fr.loc[tr, "DRUG_PARENT_ROW"]); held_drugs = set(fr.loc[va | te, "DRUG_PARENT_ROW"])
gates["ZERO_CELL_OVERLAP"] = len(train_cells & held_cells) == 0
gates["ZERO_DRUG_OVERLAP"] = len(train_drugs & held_drugs) == 0
print(f"    counts {cnt} | TRAIN cells {len(train_cells)} drugs {len(train_drugs)} | held-out cells "
      f"{len(held_cells)} drugs {len(held_drugs)} | overlap cells {len(train_cells & held_cells)} drugs {len(train_drugs & held_drugs)}")

# --------------------------------------------------------------------------------------------------
# 4. TRAIN-ONLY CELL TENSOR
# --------------------------------------------------------------------------------------------------
print("\n[4] TRAIN-ONLY PREPROCESSING")
X, scaler = dns["build_cell_tensor"](find_one("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz"),
                                     find_one("18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz"),
                                     find_one("18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz"),
                                     find_one("18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz"), sorted(train_cells))
gates["X_SHAPE"] = X.shape == (713, 2123, 6)
gates["X_FINITE"] = bool(np.isfinite(X).all())
gates["SCALER_FIT_ON_570_TRAIN_CELLS"] = scaler["n_train_cells"] == 570
tc = np.asarray(sorted(train_cells))
gates["TRAIN_EXPR_Z_MEAN_0"] = abs(float(X[tc, :, 0].mean())) < 1e-4
cnv_raw = np.load(find_one("18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz"))
cnv_raw = cnv_raw["values"] if "values" in cnv_raw.files else cnv_raw[cnv_raw.files[0]]
gates["CNV_OBSERVED_FLAG_CONSISTENT"] = bool(np.array_equal(X[:, 0, 4] > 0, np.isfinite(cnv_raw).any(1)))
notes.update(train_cells_with_cnv=scaler["n_train_cells_with_cnv"],
             heldout_cells_with_cnv=int(X[sorted(held_cells), 0, 4].sum()))
X_SHA = hashlib.sha256(X.tobytes()).hexdigest()
np.savez_compressed(OUT / "PPG2_STRICT_R1_TRAIN_ONLY_SCALER.npz",
                    **{k: v for k, v in scaler.items() if isinstance(v, np.ndarray)}, train_cells=tc)
print(f"    X {X.shape} finite={gates['X_FINITE']} | scaler cells {scaler['n_train_cells']} "
      f"(with CNV {scaler['n_train_cells_with_cnv']}) | held-out cells with CNV {notes['heldout_cells_with_cnv']}")
print("    X SHA256:", X_SHA)

# --------------------------------------------------------------------------------------------------
# 5. TRAIN + VALIDATION LABELS ONLY
# --------------------------------------------------------------------------------------------------
print("\n[5] LABELS (TRAIN + VALIDATION only, parquet row filter)")
lab = dns["load_labels"](PAIRS, RUN)
gates["LABELS_NO_TEST_ROWS"] = set(lab.SPLIT.unique()) <= {"TRAIN", "VALIDATION"}
gates["LABELS_TRAIN_86464_VAL_1345"] = (int((lab.SPLIT == "TRAIN").sum()), int((lab.SPLIT == "VALIDATION").sum())) == (86464, 1345)
gates["LABELS_FINITE"] = bool(np.isfinite(lab.LN_IC50).all())
fr = fr.merge(lab[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]], on="IMPLEMENTATION_PAIR_INDEX", how="left")
gates["TEST_ROWS_HAVE_NO_LABEL_IN_MEMORY"] = bool(fr.loc[fr.SPLIT == "TEST", "LN_IC50"].isna().all())
ytr = fr.loc[fr.SPLIT == "TRAIN", "LN_IC50"].values
notes.update(train_y_mean=float(ytr.mean()), train_y_std=float(ytr.std()),
             val_y_mean=float(fr.loc[fr.SPLIT == "VALIDATION", "LN_IC50"].mean()))
print(f"    TRAIN y mean {ytr.mean():.4f} sd {ytr.std():.4f} | VALIDATION y mean {notes['val_y_mean']:.4f} | TEST labels in memory: NONE")

# --------------------------------------------------------------------------------------------------
# 6. REAL TRAIN-BATCH SMOKE TEST (forward/backward, no optimizer)
# --------------------------------------------------------------------------------------------------
print("\n[6] REAL TRAIN-BATCH SMOKE (no optimizer step)")
g = np.load(graph_path, allow_pickle=False); p = np.load(prior_path, allow_pickle=False)
G = {k: torch.as_tensor(g[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
torch.manual_seed(SEED); np.random.seed(SEED)
model = PPGDRN(G, torch.as_tensor(g["morgan_fp"]).to(DEV), torch.as_tensor(p["prior"]).to(DEV),
               torch.as_tensor(p["available"]).to(DEV), variant="FULL").to(DEV)
with torch.no_grad():
    model.head[-1].bias.fill_(float(ytr.mean()))      # TRAIN-mean output bias initialisation
Xg = torch.as_tensor(X).to(DEV)
tri = fr.index[fr.SPLIT == "TRAIN"].values
cell_t = torch.as_tensor(fr.PATHWAY_CELL_ROW.values).to(DEV)
drug_t = torch.as_tensor(fr.DRUG_PARENT_ROW.values).to(DEV)
y_t = torch.as_tensor(np.nan_to_num(fr.LN_IC50.values, nan=0.0), dtype=torch.float32).to(DEV)
rng = np.random.default_rng(SEED); gen = torch.Generator().manual_seed(SEED)
model.train()
losses, torch_peak = [], 0.0
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
for it in range(20):
    b = torch.as_tensor(rng.choice(tri, 256, replace=False)).to(DEV)
    xb = modality_dropout(Xg[cell_t[b]], generator=gen)
    loss = torch.nn.functional.mse_loss(model(xb, drug_t[b]), y_t[b])
    model.zero_grad(set_to_none=True)
    loss.backward()
    losses.append(float(loss))
torch.cuda.synchronize(); per_batch = (time.time() - t0) / 20
grads_ok = all(q.grad is None or torch.isfinite(q.grad).all().item() for q in model.parameters())
peak = torch.cuda.max_memory_allocated() / 2**30
gates["REAL_BATCH_LOSS_FINITE"] = bool(np.isfinite(losses).all())
gates["REAL_BATCH_GRADS_FINITE"] = bool(grads_ok)
gates["INITIAL_LOSS_NEAR_TRAIN_VARIANCE"] = 0.3 * ytr.var() < np.mean(losses) < 3.0 * ytr.var()
gates["SAMPLED_ONLY_TRAIN_ROWS"] = bool(np.isin(rng.choice(tri, 256, replace=False), tri).all())
notes.update(smoke_mean_loss=float(np.mean(losses)), train_y_var=float(ytr.var()), sec_per_batch=per_batch,
             est_min_per_epoch=per_batch * math.ceil(86464 / 256) / 60, peak_gpu_gib=peak,
             cuda_nondeterminism="index_add_/scatter_reduce on CUDA are non-deterministic; seeds fixed, bitwise reproducibility not guaranteed")
print(f"    20 real TRAIN batches | mean MSE {np.mean(losses):.3f} (TRAIN var {ytr.var():.3f}) | "
      f"{per_batch:.3f} s/batch -> ~{notes['est_min_per_epoch']:.1f} min/epoch | peak {peak:.2f} GiB | optimizer steps 0")

# --------------------------------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------------------------------
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
report = dict(stage="PPG_DRN-2", run=RUN, seed=SEED, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA, cell_tensor_sha256=X_SHA,
              output_bias_init="TRAIN mean of LN_IC50", gates=gates, failed=failed, notes=notes,
              test_labels_read=False, optimizer_step=False, training=False, split_modified=False)
(OUT / "PPG2_STRICT_R1_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print("\n" + "=" * 100)
print("DATA MODULE SHA256:", DATA_SHA)
print("TEST LABELS READ: FALSE | OPTIMIZER STEP: FALSE | TRAINING: FALSE | SPLITS MODIFIED: FALSE")
print("STATUS:", "PPG_DRN_2_PASS" if not failed else "PPG_DRN_2_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: PPG_DRN-3 (Strict R1 full training, validation-only checkpoint lock, single locked TEST)")
print("=" * 100)
