# ==================================================================================================
# NAFIZ — R4-CLASSICAL | Review 1, Phase 4 (Q1-010, Q1-012, Q1-024)
# Per-split ridge alpha + validation-tuned XGBoost for all 15 classical runs; pair -> drug/cell map.
# Added after unblinding. Selection uses VALIDATION only. Test predictions of the new models are written and
# hashed (TEST_LOCK) before any test label is compared with them. Archived 23B2 results are not changed.
# Needs: GPU T4 (XGBoost), Internet ON only if RDKit is missing. Resumable: finished runs are skipped.
# Inputs (attached datasets or /kaggle/working): 23A_CHECKPOINT.json + 23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet,
#   23B1_CHECKPOINT.json, 18B_PRIMARY_PATHWAY_{EXPRESSION_MEAN,DAMAGING_FRACTION,CNV_FINITE_MEAN}_FLOAT32.npz,
#   18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz, 11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv,
#   optional 23B2_HELDOUT_TEST_PREDICTIONS.parquet (reproduction gate).
# ==================================================================================================
import subprocess, sys, importlib.util
if importlib.util.find_spec("rdkit") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)

import json, hashlib, time, zipfile, gc, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr, spearmanr
import xgboost as xgb
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
warnings.filterwarnings("ignore")
t0 = time.time()
print("=" * 110); print("NAFIZ — R4-CLASSICAL | per-split ridge alpha + tuned XGBoost (validation-only selection)"); print("=" * 110)

import os
ROOTS = [Path("/kaggle/working"), Path("/kaggle/input")] if "NAFIZ_ROOT" not in os.environ else [Path(os.environ["NAFIZ_ROOT"])]
OUT = (ROOTS[0] if "NAFIZ_ROOT" in os.environ else Path("/kaggle/working")) / "NAFIZ_R4_CLASSICAL"; RUNDIR = OUT / "runs"; RUNDIR.mkdir(parents=True, exist_ok=True)

def resolve_all(name):
    hits = []
    for r in ROOTS:
        if r.exists():
            hits += [p for p in r.rglob(name) if p.is_file() and "NAFIZ_R4_CLASSICAL" not in str(p)]
    return sorted(set(hits), key=lambda p: (0 if "/kaggle/working/" in str(p) else 1, len(str(p)), str(p)))
def resolve(name):
    h = resolve_all(name)
    if not h: raise FileNotFoundError(name)
    return h[0]
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def npz1(p):
    with np.load(p, allow_pickle=False) as z:
        assert len(z.files) == 1, z.files
        return z[z.files[0]].copy()
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2)))

# ---- 0. input inventory ----------------------------------------------------------------------------
NEED = ["23A_CHECKPOINT.json", "23B1_CHECKPOINT.json", "18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz",
        "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz",
        "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz", "11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"]
missing = [n for n in NEED if not resolve_all(n)]
if missing:
    raise FileNotFoundError("Attach the dataset(s) that contain: " + ", ".join(missing))
for n in NEED: print(f"[in] {n:<55} {resolve(n)}")

# ---- 1. frozen inputs (same as STEP23B2) -------------------------------------------------------------
A_DIR = None
for p in resolve_all("23A_CHECKPOINT.json"):
    x = json.loads(p.read_text())
    if x.get("final_step23a_pass") is True and x.get("status") == "SOURCE_DATA_INTERFACE_READY": A_DIR = p.parent; break
assert A_DIR is not None, "PASS 23A checkpoint not found"
PAIR_PATH = A_DIR / "23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"
pairs = pd.read_parquet(PAIR_PATH); assert len(pairs) == 135106, len(pairs)
B1 = next((json.loads(p.read_text()) for p in resolve_all("23B1_CHECKPOINT.json") if json.loads(p.read_text()).get("final_step23b1_pass") is True), None)
assert B1 is not None and float(B1["selected_ridge_alpha"]) == 0.1, "23B1 alpha"
SETTINGS = ["SCAFFOLD_DRUG_BLIND", "CELL_BLIND", "STRICT_DOUBLE_BLIND"]
SPLITS = [f"{s}_R{r}" for s in SETTINGS for r in range(1, 6)]
assert all(c in pairs.columns for c in SPLITS)
STRICT_COUNTS = {1: (86464, 1345, 1357), 2: (86474, 1351, 1344), 3: (86464, 1350, 1374), 4: (86456, 1350, 1338), 5: (86459, 1359, 1367)}

expr = npz1(resolve("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz")).astype(np.float32)
damage = npz1(resolve("18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz")).astype(np.float32)
cnv = npz1(resolve("18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz")).astype(np.float32)
with np.load(resolve("18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz"), allow_pickle=False) as z:
    cnv_fraction = z["finite_member_fraction"].astype(np.float32); cnv_profile = z["cnv_profile_observed"].astype(np.float32)
assert expr.shape == damage.shape == cnv.shape == cnv_fraction.shape == (713, 2123)

step11 = pd.read_csv(resolve("11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"))
SMI = "pubchem_parent_smiles_isomeric"
parent_ids = sorted(pairs["STRICT_PARENT_INCHIKEY"].unique().tolist()); assert len(parent_ids) == 215
smap = step11[["frozen_parent_inchikey", SMI]].drop_duplicates("frozen_parent_inchikey").set_index("frozen_parent_inchikey")[SMI].to_dict()
parent_to_row = {p: i for i, p in enumerate(parent_ids)}
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
drug_fp = np.zeros((215, 1024), np.float32)
for i, p in enumerate(parent_ids):
    mol = Chem.MolFromSmiles(str(smap[p])); assert mol is not None and Chem.MolToInchiKey(mol) == p, p
    arr = np.zeros(1024, np.uint8); DataStructs.ConvertToNumpyArray(fpgen.GetFingerprint(mol), arr); drug_fp[i] = arr

_cache = {}
def sample_features(train_cells):
    key = tuple(train_cells.tolist())
    if key in _cache: return _cache[key]
    em, es = expr[train_cells].mean(0, dtype=np.float64).astype(np.float32), expr[train_cells].std(0, dtype=np.float64).astype(np.float32)
    es[(~np.isfinite(es)) | (es < 1e-8)] = 1.0; ez = (expr - em) / es
    with np.errstate(invalid="ignore", divide="ignore"):
        cm, cs = np.nanmean(cnv[train_cells], 0).astype(np.float32), np.nanstd(cnv[train_cells], 0).astype(np.float32)
    cm[~np.isfinite(cm)] = 0.0; cs[(~np.isfinite(cs)) | (cs < 1e-8)] = 1.0
    cz = (cnv - cm) / cs; cz = np.where(np.isfinite(cz), cz, 0.0).astype(np.float32)
    parts = []
    for M in (ez, damage, cz):   # PCA fitted on training cell lines only
        parts.append(PCA(n_components=48, svd_solver="full").fit(M[train_cells]).transform(M).astype(np.float32))
    f = np.concatenate(parts + [cnv_profile[:, None], cnv_fraction.mean(1, keepdims=True)], 1).astype(np.float32)
    _cache.clear(); _cache[key] = f
    return f
def pair_X(df, sf):
    return np.concatenate([drug_fp[df["STRICT_PARENT_INCHIKEY"].map(parent_to_row).astype(int).to_numpy()],
                           sf[df["PATHWAY_CELL_ROW"].astype(int).to_numpy()]], 1).astype(np.float32)

# ---- 2. grids (fixed before any run) --------------------------------------------------------------------
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
XGB_GRID = [dict(max_depth=d, min_child_weight=w, learning_rate=lr) for d, w, lr in itertools.product([4, 6, 8], [1, 10], [0.03, 0.1])]
XGB_FIXED = dict(objective="reg:squarederror", n_estimators=3000, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0,
                 tree_method="hist", early_stopping_rounds=50, eval_metric="rmse", verbosity=0)
if os.environ.get("NAFIZ_SMOKE"):  # local smoke test only
    XGB_GRID, XGB_FIXED["n_estimators"] = XGB_GRID[:2], 20
try:
    xgb.XGBRegressor(n_estimators=2, device="cuda", tree_method="hist").fit(np.random.rand(64, 4), np.random.rand(64)); DEVICE = "cuda"
except Exception:
    DEVICE = "cpu"
print(f"[cfg] ridge alphas {ALPHAS} | XGBoost {len(XGB_GRID)} configs, early stopping on validation (50 rounds) | device {DEVICE}")
(OUT / "R4_PROTOCOL.json").write_text(json.dumps(dict(stage="R4-CLASSICAL", added_after_unblinding=True, selection="validation RMSE only",
    ridge_alphas=ALPHAS, xgb_grid=XGB_GRID, xgb_fixed={k: v for k, v in XGB_FIXED.items()}, pca="48 components per omics, fitted on training cell lines only",
    pair_interface_sha256=sha_file(PAIR_PATH)), indent=2))

# ---- 3. the 15 runs (train/validation only until the lock) -----------------------------------------------
for split in SPLITS:
    f_run = RUNDIR / f"{split}.parquet"
    if f_run.exists(): print(f"[skip] {split} already done"); continue
    setting, rep = split.rsplit("_R", 1); rep = int(rep); t1 = time.time()
    tr, va, te = (pairs.loc[pairs[split] == k].reset_index(drop=True) for k in ("TRAIN", "VALIDATION", "TEST"))
    exp = (108085, 13511, 13510) if setting != "STRICT_DOUBLE_BLIND" else STRICT_COUNTS[rep]
    assert (len(tr), len(va), len(te)) == exp, (split, len(tr), len(va), len(te))
    cells = np.sort(tr["PATHWAY_CELL_ROW"].astype(int).unique()); sf = sample_features(cells)
    sc = StandardScaler(); Xtr = sc.fit_transform(pair_X(tr, sf)).astype(np.float32)
    Xva, Xte = sc.transform(pair_X(va, sf)).astype(np.float32), sc.transform(pair_X(te, sf)).astype(np.float32)
    ytr, yva = tr["LN_IC50"].to_numpy(np.float32), va["LN_IC50"].to_numpy(np.float32)
    # ridge: alpha chosen on this split's validation set
    rv = {a: rmse(yva, Ridge(alpha=a).fit(Xtr, ytr).predict(Xva)) for a in ALPHAS}
    a_best = min(rv, key=rv.get); ridge_ref = Ridge(alpha=0.1).fit(Xtr, ytr); ridge_new = Ridge(alpha=a_best).fit(Xtr, ytr)
    # XGBoost: 12 configs, early stopping on validation
    rows, best = [], None
    for k, g in enumerate(XGB_GRID):
        m = xgb.XGBRegressor(**XGB_FIXED, **g, random_state=1000 + rep, device=DEVICE).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        it = int(m.best_iteration); v = rmse(yva, m.predict(Xva, iteration_range=(0, it + 1)))
        rows.append(dict(CONFIG=k, **g, BEST_ITERATION=it, VAL_RMSE=v))
        if best is None or v < best[0]: best = (v, k, m, it)
    pd.DataFrame(rows).assign(SPLIT=split).to_csv(RUNDIR / f"{split}_XGB_VALIDATION.csv", index=False)
    pd.DataFrame([dict(SPLIT=split, ALPHA=a, VAL_RMSE=v) for a, v in rv.items()]).to_csv(RUNDIR / f"{split}_RIDGE_VALIDATION.csv", index=False)
    pd.DataFrame({"SPLIT": split, "IMPLEMENTATION_PAIR_INDEX": te["IMPLEMENTATION_PAIR_INDEX"].to_numpy(),
                  "PRED_RIDGE_ALPHA0P1_REFIT": ridge_ref.predict(Xte).astype(np.float32),
                  "PRED_RIDGE_TUNED": ridge_new.predict(Xte).astype(np.float32),
                  "PRED_XGBOOST_TUNED": best[2].predict(Xte, iteration_range=(0, best[3] + 1)).astype(np.float32),
                  "RIDGE_ALPHA": a_best, "XGB_CONFIG": best[1], "XGB_BEST_ITERATION": best[3]}).to_parquet(f_run, index=False)
    print(f"[run] {split:<24} cells {len(cells)} | alpha {a_best:g} (val {rv[a_best]:.3f}; 0.1 -> {rv[0.1]:.3f}) | "
          f"XGB cfg {best[1]} {XGB_GRID[best[1]]} it {best[3]} val {best[0]:.3f} | {time.time() - t1:.0f} s")
    del Xtr, Xva, Xte; gc.collect()

# ---- 4. TEST LOCK: all predictions hashed before any test label is used ------------------------------------
P = pd.concat([pd.read_parquet(RUNDIR / f"{s}.parquet") for s in SPLITS], ignore_index=True)
P.to_parquet(OUT / "R4_TEST_PREDICTIONS.parquet", index=False)
lock = dict(locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_rows=len(P), predictions_sha256=sha_file(OUT / "R4_TEST_PREDICTIONS.parquet"),
            protocol_sha256=sha_file(OUT / "R4_PROTOCOL.json"))
(OUT / "R4_TEST_LOCK.json").write_text(json.dumps(lock, indent=2)); print(f"[lock] {lock}")

# ---- 5. reproduction gate: refitted ridge (alpha 0.1) vs archived 23B2 predictions (no labels) -------------
arch = resolve_all("23B2_HELDOUT_TEST_PREDICTIONS.parquet")
if arch:
    c = pd.read_parquet(arch[0]); c["SPLIT"] = c.SETTING + "_R" + c.REPLICATE.astype(str)
    g = P.merge(c[["SPLIT", "IMPLEMENTATION_PAIR_INDEX", "PRED_RIDGE"]], on=["SPLIT", "IMPLEMENTATION_PAIR_INDEX"], validate="one_to_one")
    d = float(np.abs(g.PRED_RIDGE_ALPHA0P1_REFIT - g.PRED_RIDGE).max()); print(f"[gate] ridge refit vs 23B2: {len(g)} rows, max |diff| {d:.2e}")
    assert len(g) == len(P) and d < 1e-2, "ridge refit does not reproduce 23B2"
else:
    print("[gate] 23B2_HELDOUT_TEST_PREDICTIONS.parquet not attached: reproduction gate skipped (checked later from labels)")

# ---- 6. single test read for the new models ---------------------------------------------------------------
lab = pairs[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]]
M = P.merge(lab, on="IMPLEMENTATION_PAIR_INDEX", validate="many_to_one"); out = []
for s, g in M.groupby("SPLIT", sort=False):
    for m in ["PRED_RIDGE_ALPHA0P1_REFIT", "PRED_RIDGE_TUNED", "PRED_XGBOOST_TUNED"]:
        y, p = g.LN_IC50.to_numpy(np.float64), g[m].to_numpy(np.float64)
        out.append(dict(SPLIT=s, MODEL=m.replace("PRED_", ""), N=len(g), RMSE=rmse(y, p), PCC=pearsonr(y, p)[0], SCC=spearmanr(y, p)[0],
                        RIDGE_ALPHA=g.RIDGE_ALPHA.iloc[0], XGB_CONFIG=g.XGB_CONFIG.iloc[0], XGB_BEST_ITERATION=g.XGB_BEST_ITERATION.iloc[0]))
R = pd.DataFrame(out); R.to_csv(OUT / "R4_TEST_METRICS.csv", index=False)
print(R.pivot(index="SPLIT", columns="MODEL", values="RMSE").round(3).to_string())

# ---- 7. pair -> drug / cell / split map (no response values) -----------------------------------------------
pairs[["IMPLEMENTATION_PAIR_INDEX", "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "PATHWAY_CELL_ROW", "DRUG_PARENT_ROW"] + SPLITS].to_parquet(
    OUT / "R4_PAIR_SPLIT_MAP.parquet", index=False)

z = OUT.parent / "NAFIZ_R4_CLASSICAL.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(OUT.rglob("*")):
        if p.is_file(): f.write(p, p.relative_to(OUT.parent))
print(f"\n[done] {z} ({z.stat().st_size / 1e6:.1f} MB) | {(time.time() - t0) / 60:.1f} min")
