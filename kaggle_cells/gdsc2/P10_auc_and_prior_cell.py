# ==================================================================================================
# NAFIZ | P10 | Integrity check (14 Dec 2026): IC-09 GDSC2 AUC label for the classical models + IC-07 prior export
# --------------------------------------------------------------------------------------------------
# Part A (IC-07, no labels): copies the frozen drug-pathway prior (PPG1_DRUG_PATHWAY_PRIOR.npz, SHA checked against
#   PPG1_REPORT.json) into the output, so that the per-run enrichment intervals can be computed from the archived
#   E10 integrated-gradient arrays.
# Part B (IC-09): the classical models of the main analysis are refitted on the 15 frozen splits with the GDSC2 AUC
#   label (released for every pair) instead of ln IC50. Same features (Morgan 1,024 bits + 3 x 48 PCA fitted on the
#   training cell lines of each split), same splits, no new model types:
#     global mean, drug mean, cell-line mean (training means), ridge (alpha 0.1 as in the main analysis),
#     ridge with alpha chosen on the validation set, XGBoost with the fixed settings of the main analysis.
#   Pair label = mean AUC of the GDSC2 records of that parent drug and cell line, the same records whose ln IC50
#   was averaged for the main label. Records are linked to pairs through the cell-line map recovered from
#   (parent, ln IC50) matches; the link is verified by recomputing every pair's ln IC50 before any model is fitted.
#   Order: protocol hash -> train + validation only -> predictions hashed and LOCKED -> TEST AUC read once.
#   This is a declared post hoc analysis and the first reading of the GDSC2 AUC test labels.
# Needs : CPU is enough (GPU used for XGBoost if present) | Internet ON only if RDKit 2026.03.6 is missing |
#         datasets already attached to the old notebook (23A pairs, 18B features, 11_STRICT drugs, STEP12 master,
#         PPG1 report + prior) | optional 23B2_HELDOUT_TEST_PREDICTIONS.parquet (reproduction gate)
# Output: /kaggle/working/NAFIZ_P10.zip
# ==================================================================================================
import json, time, hashlib, zipfile, warnings, gc, subprocess, sys, importlib, os, shutil
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import xgboost as xgb
RDKIT_VERSION = os.environ.get("NAFIZ_RDKIT_VERSION", "2026.03.6")
try:
    from rdkit import rdBase
    assert rdBase.rdkitVersion == RDKIT_VERSION
except Exception:
    _T = Path("/kaggle/working/nafiz_p10_rdkit")
    if not (_T / "rdkit").exists():
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--no-deps",
                             "--target", str(_T), "rdkit==2026.3.6"], capture_output=True, text=True)
        assert _r.returncode == 0, "RDKit install failed (turn Kaggle Internet ON): " + (_r.stdout + _r.stderr)[-1500:]
    for _n in [n for n in list(sys.modules) if n == "rdkit" or n.startswith("rdkit.")]: del sys.modules[_n]
    sys.path.insert(0, str(_T)); importlib.invalidate_caches()
    from rdkit import rdBase
assert rdBase.rdkitVersion == RDKIT_VERSION, f"RDKit {rdBase.rdkitVersion} != {RDKIT_VERSION}"
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")
t0 = time.time()
print("=" * 110); print("NAFIZ P10 | IC-09 GDSC2 AUC label (classical models) + IC-07 prior export"); print("=" * 110)

ROOTS = [Path(os.environ["NAFIZ_ROOT"])] if "NAFIZ_ROOT" in os.environ else [Path("/kaggle/working"), Path("/kaggle/input")]
WORK = ROOTS[0] if "NAFIZ_ROOT" in os.environ else Path("/kaggle/working")
OUT = WORK / "NAFIZ_P10"; RUNDIR = OUT / "runs"; RUNDIR.mkdir(parents=True, exist_ok=True)
STAGE = WORK / "NAFIZ_P10_inputs"; STAGE.mkdir(exist_ok=True)
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def resolve_all(name):
    hits = []
    for r in ROOTS:
        if r.exists(): hits += [p for p in r.rglob(name) if p.is_file() and "NAFIZ_P10" not in str(p)]
    return sorted(set(hits), key=lambda p: (0 if "/kaggle/working/" in str(p) else 1, len(str(p)), str(p)))
def resolve(name):
    h = resolve_all(name)
    if h: return h[0]
    for r in ROOTS:   # look inside zip files as a fallback
        for zp in sorted(r.rglob("*.zip")) if r.exists() else []:
            if "NAFIZ_P10" in str(zp): continue
            try:
                with zipfile.ZipFile(zp) as z:
                    m = [n for n in z.namelist() if n.endswith("/" + name) or n == name]
                    if m: z.extract(m[0], STAGE); return STAGE / m[0]
            except zipfile.BadZipFile:
                pass
    raise FileNotFoundError(f"{name}: attach the dataset that contains it")
def npz1(p):
    with np.load(p, allow_pickle=False) as z:
        assert len(z.files) == 1, z.files
        return z[z.files[0]].copy()
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y, np.float64) - np.asarray(p, np.float64)) ** 2)))

# ---- Part A: IC-07 prior export (no labels) ---------------------------------------------------------------
rep1 = json.loads(resolve("PPG1_REPORT.json").read_text())
prior_hits = [p for p in resolve_all("PPG1_DRUG_PATHWAY_PRIOR.npz") if sha_file(p) == rep1["prior_npz_sha256"]]
if not prior_hits: prior_hits = [resolve("PPG1_DRUG_PATHWAY_PRIOR.npz")]
assert sha_file(prior_hits[0]) == rep1["prior_npz_sha256"], "prior npz SHA does not match PPG1_REPORT.json"
shutil.copy2(prior_hits[0], OUT / "PPG1_DRUG_PATHWAY_PRIOR.npz")
with np.load(prior_hits[0], allow_pickle=True) as z:
    print(f"[A] prior exported: {prior_hits[0]} | arrays {[(k, z[k].shape) for k in z.files]}")

# ---- Part B: frozen inputs (same as STEP23B2 / R4) ---------------------------------------------------------
A_DIR = None
for p in resolve_all("23A_CHECKPOINT.json"):
    x = json.loads(p.read_text())
    if x.get("final_step23a_pass") is True and x.get("status") == "SOURCE_DATA_INTERFACE_READY": A_DIR = p.parent; break
assert A_DIR is not None, "PASS 23A checkpoint not found"
PAIR_PATH = A_DIR / "23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"
pairs = pd.read_parquet(PAIR_PATH); assert len(pairs) == 135106, len(pairs)
SETTINGS = ["SCAFFOLD_DRUG_BLIND", "CELL_BLIND", "STRICT_DOUBLE_BLIND"]
SPLITS = [f"{s}_R{r}" for s in SETTINGS for r in range(1, 6)]
assert all(c in pairs.columns for c in SPLITS)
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

# ---- B1. AUC label per pair, linked and verified BEFORE any model is fitted --------------------------------
MASTER_SHA = "ddfb527f47b004faf955178ee3e24f5c906f496bb6b88095c9e7e5f688cadcdc"   # repository MANIFEST_SHA256.txt
mh = [p for p in resolve_all("12_PRIMARY_STRICT_IDENTITY_RESPONSE_MASTER.csv.gz") if sha_file(p) == MASTER_SHA]
if not mh:   # not attached on Kaggle: download the frozen copy from the public repository (Internet ON) and check its hash
    import urllib.request
    url = ("https://raw.githubusercontent.com/NafizNoyon/drp-coldstart-benchmark/v1.0.3/data/gdsc2/STEP12/"
           "step12_gdsc_response_quality_policy_freeze/tables/12_PRIMARY_STRICT_IDENTITY_RESPONSE_MASTER.csv.gz")
    dst = STAGE / "12_PRIMARY_STRICT_IDENTITY_RESPONSE_MASTER.csv.gz"
    if not dst.exists(): urllib.request.urlretrieve(url, dst)
    mh = [dst]
MASTER = mh[0]; assert sha_file(MASTER) == MASTER_SHA, "STEP12 master SHA mismatch"
print(f"[B1] STEP12 master {MASTER} (SHA {MASTER_SHA[:16]})")
rec = pd.read_csv(MASTER)
rec = rec[rec["PRIMARY_RESPONSE_INCLUDED"].astype(bool)].copy()
rec["PARENT"] = rec["canonical_parent_group_id"].astype(str).str.replace("FULLKEY_", "", regex=False)
assert rec["AUC"].notna().all() and rec["LN_IC50"].notna().all()
# cell map: Sanger model -> Cellosaurus id, from records whose (parent, ln IC50) matches exactly one pair (ln IC50 only)
pk = pairs[["IMPLEMENTATION_PAIR_INDEX", "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "LN_IC50"]].copy(); pk["K"] = pk.LN_IC50.round(5)
rec["K"] = rec.LN_IC50.round(5)
uniq = pk[~pk.duplicated(["STRICT_PARENT_INCHIKEY", "K"], keep=False)]
j = rec.merge(uniq, left_on=["PARENT", "K"], right_on=["STRICT_PARENT_INCHIKEY", "K"])
votes = j.groupby(["SANGER_MODEL_ID", "CANONICAL_CELL_ID"]).size().rename("N").reset_index().sort_values("N", ascending=False)
# one Sanger model per cell line and vice versa (majority of matches); single coincidental value matches are discarded
cmap = votes.drop_duplicates("CANONICAL_CELL_ID").drop_duplicates("SANGER_MODEL_ID").set_index("SANGER_MODEL_ID").CANONICAL_CELL_ID
rec["CVCL"] = rec.SANGER_MODEL_ID.map(cmap)
agg = rec.dropna(subset=["CVCL"]).groupby(["PARENT", "CVCL"]).agg(LN_CHECK=("LN_IC50", "mean"), AUC=("AUC", "mean"), N_RECORDS=("AUC", "size")).reset_index()
lab = pairs[["IMPLEMENTATION_PAIR_INDEX", "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "LN_IC50"]].merge(
    agg, left_on=["STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID"], right_on=["PARENT", "CVCL"], how="left")
found = lab.AUC.notna(); ok = found & (np.abs(lab.LN_CHECK - lab.LN_IC50) < 1e-4)
print(f"[B1] records {len(rec):,} | Sanger models mapped {cmap.size} | pairs with AUC {found.sum():,}/{len(lab):,} | "
      f"ln IC50 recomputed exactly {ok.sum():,}/{found.sum():,} | pairs averaged from >1 record {(lab.N_RECORDS > 1).sum():,}")
assert ok.mean() >= 0.995, "AUC link failed verification: stop (no model fitted)"
lab["AUC_LABEL"] = np.where(ok, lab.AUC, np.nan)
pairs = pairs.merge(lab[["IMPLEMENTATION_PAIR_INDEX", "AUC_LABEL", "N_RECORDS"]], on="IMPLEMENTATION_PAIR_INDEX", validate="one_to_one")

# ---- B2. protocol (fixed before any fit) -----------------------------------------------------------------
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
XGB_MAIN = dict(objective="reg:squarederror", n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", verbosity=0)
if os.environ.get("NAFIZ_SMOKE"): XGB_MAIN["n_estimators"] = 5; SPLITS = SPLITS[:2]   # local smoke test only
try:
    xgb.XGBRegressor(n_estimators=2, device="cuda", tree_method="hist").fit(np.random.rand(64, 4), np.random.rand(64)); DEVICE = "cuda"
except Exception:
    DEVICE = "cpu"
PROTO = dict(stage="P10", added_after_unblinding=True, label="GDSC2 AUC (mean over the records averaged for the ln IC50 label)",
             first_read_of_gdsc2_auc_test_labels=True, models=["GLOBAL_MEAN", "DRUG_MEAN", "CELL_MEAN", "RIDGE_ALPHA0P1", "RIDGE_TUNED", "XGBOOST"],
             ridge_alphas=ALPHAS, xgboost=XGB_MAIN, selection="validation RMSE only", features="Morgan 1024 + 3x48 PCA on training cells + 2 CNV covariates",
             pairs_without_verified_auc="excluded from training, validation and test", pair_interface_sha256=sha_file(PAIR_PATH),
             master_sha256=sha_file(MASTER), auc_link=dict(pairs=int(len(lab)), verified=int(ok.sum())))
(OUT / "P10_PROTOCOL.json").write_text(json.dumps(PROTO, indent=2)); PROTO_SHA = sha_file(OUT / "P10_PROTOCOL.json")
print(f"[B2] protocol SHA {PROTO_SHA[:16]} | XGBoost device {DEVICE}")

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
    parts = [PCA(n_components=48, svd_solver="full").fit(M[train_cells]).transform(M).astype(np.float32) for M in (ez, damage, cz)]
    f = np.concatenate(parts + [cnv_profile[:, None], cnv_fraction.mean(1, keepdims=True)], 1).astype(np.float32)
    _cache.clear(); _cache[key] = f
    return f
def pair_X(df, sf):
    return np.concatenate([drug_fp[df["STRICT_PARENT_INCHIKEY"].map(parent_to_row).astype(int).to_numpy()],
                           sf[df["PATHWAY_CELL_ROW"].astype(int).to_numpy()]], 1).astype(np.float32)

# ---- B3. 15 runs: TRAIN and VALIDATION labels only -------------------------------------------------------
for split in SPLITS:
    f_run = RUNDIR / f"{split}.parquet"
    if f_run.exists(): print(f"[skip] {split} already done"); continue
    t1 = time.time()
    tr, va, te = (pairs.loc[pairs[split] == k].reset_index(drop=True) for k in ("TRAIN", "VALIDATION", "TEST"))
    cells = np.sort(tr["PATHWAY_CELL_ROW"].astype(int).unique()); sf = sample_features(cells)
    tr, va, te = (d[d.AUC_LABEL.notna()].reset_index(drop=True) for d in (tr, va, te))
    sc = StandardScaler(); Xtr = sc.fit_transform(pair_X(tr, sf)).astype(np.float32)
    Xva, Xte = sc.transform(pair_X(va, sf)).astype(np.float32), sc.transform(pair_X(te, sf)).astype(np.float32)
    ytr, yva = tr["AUC_LABEL"].to_numpy(np.float32), va["AUC_LABEL"].to_numpy(np.float32)
    gm = float(ytr.mean())
    dmean = tr.groupby("STRICT_PARENT_INCHIKEY").AUC_LABEL.mean(); cmean = tr.groupby("PATHWAY_CELL_ROW").AUC_LABEL.mean()
    rv = {a: rmse(yva, Ridge(alpha=a).fit(Xtr, ytr).predict(Xva)) for a in ALPHAS}; a_best = min(rv, key=rv.get)
    r01, rt = Ridge(alpha=0.1).fit(Xtr, ytr), Ridge(alpha=a_best).fit(Xtr, ytr)
    rep = int(split.rsplit("_R", 1)[1])
    xm = xgb.XGBRegressor(**XGB_MAIN, random_state=42 + rep, device=DEVICE).fit(Xtr, ytr)
    pd.DataFrame({"SPLIT": split, "IMPLEMENTATION_PAIR_INDEX": te["IMPLEMENTATION_PAIR_INDEX"].to_numpy(),
                  "DRUG_PARENT_ROW": te["DRUG_PARENT_ROW"].to_numpy(), "PATHWAY_CELL_ROW": te["PATHWAY_CELL_ROW"].to_numpy(),
                  "PRED_GLOBAL_MEAN": np.full(len(te), gm, np.float32),
                  "PRED_DRUG_MEAN": te["STRICT_PARENT_INCHIKEY"].map(dmean).fillna(gm).to_numpy(np.float32),
                  "PRED_CELL_MEAN": te["PATHWAY_CELL_ROW"].map(cmean).fillna(gm).to_numpy(np.float32),
                  "PRED_RIDGE_ALPHA0P1": r01.predict(Xte).astype(np.float32), "PRED_RIDGE_TUNED": rt.predict(Xte).astype(np.float32),
                  "PRED_XGBOOST": xm.predict(Xte).astype(np.float32), "RIDGE_ALPHA": a_best}).to_parquet(f_run, index=False)
    pd.DataFrame([dict(SPLIT=split, ALPHA=a, VAL_RMSE=v) for a, v in rv.items()]).to_csv(RUNDIR / f"{split}_RIDGE_VALIDATION.csv", index=False)
    print(f"[run] {split:<24} train/val/test {len(tr)}/{len(va)}/{len(te)} | alpha {a_best:g} | val RMSE ridge {rv[a_best]:.4f} "
          f"XGB {rmse(yva, xm.predict(Xva)):.4f} GM {rmse(yva, np.full(len(yva), gm)):.4f} | {time.time() - t1:.0f} s")
    del Xtr, Xva, Xte; gc.collect()

# ---- B4. LOCK: all test predictions hashed before any test AUC is used ----------------------------------------
P = pd.concat([pd.read_parquet(RUNDIR / f"{s}.parquet") for s in SPLITS], ignore_index=True)
P.to_parquet(OUT / "P10_TEST_PREDICTIONS.parquet", index=False)
lock = dict(locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_rows=len(P), protocol_sha256=PROTO_SHA,
            predictions_sha256=sha_file(OUT / "P10_TEST_PREDICTIONS.parquet"))
(OUT / "P10_TEST_LOCK.json").write_text(json.dumps(lock, indent=2)); print(f"[lock] {lock}")

# ---- B5. single read of the GDSC2 AUC test labels ------------------------------------------------------------
L = P.merge(pairs[["IMPLEMENTATION_PAIR_INDEX", "AUC_LABEL"]], on="IMPLEMENTATION_PAIR_INDEX", validate="many_to_one").rename(columns={"AUC_LABEL": "Y_TRUE_AUC"})
L.to_parquet(OUT / "P10_TEST_PREDICTIONS_WITH_AUC.parquet", index=False)
MODELS = ["GLOBAL_MEAN", "DRUG_MEAN", "CELL_MEAN", "RIDGE_ALPHA0P1", "RIDGE_TUNED", "XGBOOST"]
M = pd.DataFrame([dict(SPLIT=s, MODEL=m, N=len(g), RMSE=rmse(g.Y_TRUE_AUC, g["PRED_" + m])) for s, g in L.groupby("SPLIT", sort=False) for m in MODELS])
M.to_csv(OUT / "P10_TEST_METRICS.csv", index=False)
print(M.pivot(index="SPLIT", columns="MODEL", values="RMSE").reindex(SPLITS)[MODELS].round(4).to_string())
(OUT / "P10_TEST_OPENED.json").write_text(json.dumps(dict(opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), lock=lock), indent=2))

z = WORK / "NAFIZ_P10.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(OUT.rglob("*")):
        if p.is_file(): f.write(p, p.relative_to(OUT.parent))
print(f"\n[done] {z} ({z.stat().st_size / 1e6:.1f} MB) | {(time.time() - t0) / 60:.1f} min")
