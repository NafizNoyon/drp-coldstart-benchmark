# ==================================================================================================
# NAFIZ | CTRP-C2 | TRAIN + PREDICT + LOCK (TEST labels are NOT used here)
# Needs : GPU (T4) | same session as C0b/C1 (or their zips attached) | nafiz-* datasets (18B npz)
# Output: /kaggle/working/NAFIZ_CTRP/C2/ per-replicate TEST predictions, VALIDATION metrics,
#         tuning log, CTRP_C2_LOCK.json  -> NAFIZ_CTRP_C2.zip
# Labels used: TRAIN (fit) and VALIDATION (tuning / early stopping) only. Resumable per replicate.
# ==================================================================================================
import json, time, hashlib, zipfile, warnings, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import xgboost as xgb
from xgboost import XGBRegressor
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")

ROOT, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
BASE = ROOT / "NAFIZ_CTRP"; OUT = BASE / "C2"; OUT.mkdir(parents=True, exist_ok=True)
sha_b = lambda b: hashlib.sha256(b).hexdigest()
def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def find_one(name, base):
    hits = sorted(base.rglob(name)); assert hits, f"{name} not found"
    assert len({sha_f(h) for h in hits}) == 1, f"{name}: >1 distinct copy"; return hits[0]
def find_any(name):
    for b in (BASE, INPUT):
        h = sorted(b.rglob(name))
        if h: return h[0]
    raise FileNotFoundError(name)
gates = {}

# --------------------------------------------------------------------------------------------------
# 0. LOCKED INPUTS
# --------------------------------------------------------------------------------------------------
print("[0] LOCKED INPUTS")
P = json.loads(find_any("CTRP_C1_PROTOCOL.json").read_text())
PH = sha_b(json.dumps(P, sort_keys=True, separators=(",", ":")).encode())
rep1 = json.loads(find_any("CTRP_C1_REPORT.json").read_text())
assert PH == rep1["protocol_sha256"], "PROTOCOL HASH MISMATCH"
splits = pd.read_parquet(find_any("CTRP_C1_SPLITS.parquet"))
assert sha_b(splits.to_csv(index=False, lineterminator="\n").encode()) == rep1["split_sha256"], "SPLIT HASH MISMATCH"
pairs = pd.read_parquet(find_any("CTRP_C0_PAIRS.parquet"))
assert sha_f(find_any("CTRP_C0_PAIRS.parquet")) == P["data"]["c0_pairs_sha256"]
pairs = pairs.sort_values("CTRP_PAIR_INDEX").reset_index(drop=True)
assert np.array_equal(pairs.CTRP_PAIR_INDEX.to_numpy(), splits.CTRP_PAIR_INDEX.to_numpy())
drugs = pd.read_csv(find_any("CTRP_C0_DRUGS.csv"), dtype={"pubchem_id": str})
print(f"    protocol {PH[:12]} | split {rep1['split_sha256'][:12]} | pairs {len(pairs):,} | xgboost {xgb.__version__}")

# --------------------------------------------------------------------------------------------------
# 1. LABELS (aggregated per pair; access only through y_of(), which refuses TEST)
# --------------------------------------------------------------------------------------------------
print("\n[1] LABELS (held in memory, TEST partition never passed to any model)")
F_RESP = next(p for p in (BASE / "raw").rglob("CTRPv2.csv") if "DIPK" not in str(p))
r = pd.read_csv(F_RESP, usecols=["cellosaurus_id", "pubchem_id", "AUC_curvecurator", "IC50_curvecurator",
                                 "area_under_curve"], dtype={"pubchem_id": str}, low_memory=False)
r["pubchem_id"] = r.pubchem_id.str.strip().str.replace(r"\.0$", "", regex=True)
cells = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_CELL_INDEX.csv", INPUT))
r["PATHWAY_CELL_ROW"] = r.cellosaurus_id.astype(str).str.strip().map(
    dict(zip(cells.CANONICAL_CELL_ID.astype(str), cells.PATHWAY_CELL_INDEX.astype(int))))
r["PARENT_INCHIKEY"] = r.pubchem_id.map(dict(zip(drugs.pubchem_id, drugs.PARENT_INCHIKEY)))
r = r.dropna(subset=["PATHWAY_CELL_ROW", "PARENT_INCHIKEY"])
for c in ("AUC_curvecurator", "IC50_curvecurator", "area_under_curve"):
    r[c] = pd.to_numeric(r[c], errors="coerce")
r["LN_IC50"] = np.where(r.IC50_curvecurator > 0, np.log(r.IC50_curvecurator.where(r.IC50_curvecurator > 0)), np.nan)
r = r[np.isfinite(r.AUC_curvecurator)]
lab = (r.groupby(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"])
        .agg(AUC=("AUC_curvecurator", "mean"), LN_IC50=("LN_IC50", "mean"), AUC_CTRP=("area_under_curve", "mean"))
        .reset_index())
lab["PATHWAY_CELL_ROW"] = lab.PATHWAY_CELL_ROW.astype(int)
lab = pairs[["CTRP_PAIR_INDEX", "PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]].merge(lab, how="left",
                                                                            on=["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"])
gates["LABEL_ROWS_MATCH_PAIRS"] = len(lab) == len(pairs) and bool(lab.AUC.notna().all())
_Y = {k: lab[k].to_numpy(np.float64) for k in ("AUC", "LN_IC50", "AUC_CTRP")}
del r, lab; gc.collect()
def y_of(label, idx, part):
    assert part in ("TRAIN", "VALIDATION"), "TEST labels are not available in C2"
    return _Y[label][idx]
print(f"    pairs with AUC {np.isfinite(_Y['AUC']).sum():,} | LN_IC50 {np.isfinite(_Y['LN_IC50']).sum():,} "
      f"| AUC_CTRP {np.isfinite(_Y['AUC_CTRP']).sum():,}")

# --------------------------------------------------------------------------------------------------
# 2. FEATURES (identical recipe to GDSC2 E09-1)
# --------------------------------------------------------------------------------------------------
print("\n[2] FEATURES")
def _one(z): return z["values"] if "values" in z.files else z[z.files[0]]
O = [find_one(n, INPUT) for n in ("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz",
     "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz",
     "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz")]
expr = _one(np.load(O[0])).astype(np.float64); dmg = _one(np.load(O[1])).astype(np.float64)
cnv = _one(np.load(O[2])).astype(np.float64); mk = np.load(O[3])
frac, cprof = mk["finite_member_fraction"].astype(np.float32), mk["cnv_profile_observed"].astype(np.float32)
ez = (expr - expr.mean(0)) / np.where(expr.std(0) < 1e-8, 1.0, expr.std(0))
with np.errstate(all="ignore"):
    cm_, cs_ = np.nanmean(cnv, 0), np.nanstd(cnv, 0)
cm_ = np.where(np.isfinite(cm_), cm_, 0.0); cs_ = np.where(np.isfinite(cs_) & (cs_ >= 1e-8), cs_, 1.0)
cz = np.where(np.isfinite((cnv - cm_) / cs_), (cnv - cm_) / cs_, 0.0)
pcs = [PCA(n_components=48, svd_solver="full").fit(a).transform(a).astype(np.float32) for a in (ez, dmg, cz)]
CELLF = np.concatenate(pcs + [cprof[:, None], frac.mean(axis=1, keepdims=True)], axis=1).astype(np.float32)
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
dkeys = sorted(pairs.PARENT_INCHIKEY.unique()); drow = {k: i for i, k in enumerate(dkeys)}
psmi = drugs.drop_duplicates("PARENT_INCHIKEY").set_index("PARENT_INCHIKEY").PARENT_SMILES
DFP = np.stack([fpgen.GetFingerprintAsNumPy(Chem.MolFromSmiles(psmi[k])) for k in dkeys]).astype(np.float32)
DR = pairs.PARENT_INCHIKEY.map(drow).to_numpy(); CR = pairs.PATHWAY_CELL_ROW.to_numpy()
def X_of(idx): return np.concatenate([DFP[DR[idx]], CELLF[CR[idx]]], axis=1)
gates["CELL_FEATURES_713x146"] = CELLF.shape == (713, 146) and bool(np.isfinite(CELLF).all())
gates["DRUG_FP_ALL"] = DFP.shape == (len(dkeys), 1024)
gates["FEATURE_DIM_1170"] = X_of(np.arange(3)).shape[1] == 1170
print(f"    cell {CELLF.shape} | drug fp {DFP.shape} | dim {X_of(np.arange(3)).shape[1]}")

# --------------------------------------------------------------------------------------------------
# 3. MODELS
# --------------------------------------------------------------------------------------------------
FIXED = dict(objective="reg:squarederror", n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=1,
             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, tree_method="hist",
             random_state=1001, device="cuda")
GRID = [dict(max_depth=d, min_child_weight=w, colsample_bytree=c) for d in (4, 6, 8) for w in (1, 10) for c in (0.5, 0.8)]
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

def run_label(label, tr, va, te, tuned):
    tr = tr[np.isfinite(_Y[label][tr])]; va = va[np.isfinite(_Y[label][va])]
    ytr, yva = y_of(label, tr, "TRAIN"), y_of(label, va, "VALIDATION")
    sc = StandardScaler().fit(X_of(tr))
    Xtr = sc.transform(X_of(tr)).astype(np.float32); Xva = sc.transform(X_of(va)).astype(np.float32)
    Xte = sc.transform(X_of(te)).astype(np.float32)
    P_te, P_va, log = {}, {}, []
    P_te["GLOBAL_MEAN"] = np.full(len(te), ytr.mean(), np.float32); P_va["GLOBAL_MEAN"] = np.full(len(va), ytr.mean())
    m = Ridge(alpha=0.1).fit(Xtr, ytr); P_te["RIDGE"], P_va["RIDGE"] = m.predict(Xte), m.predict(Xva)
    m = XGBRegressor(**FIXED).fit(Xtr, ytr, verbose=False)
    P_te["XGB_FIXED"], P_va["XGB_FIXED"] = m.predict(Xte), m.predict(Xva)
    if tuned:
        best = None
        for g in GRID:
            prm = {**FIXED, **g, "n_estimators": 2000, "early_stopping_rounds": 50, "eval_metric": "rmse"}
            m = XGBRegressor(**prm).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            v = rmse(yva, m.predict(Xva)); log.append({**g, "best_iteration": int(m.best_iteration), "VAL_RMSE": v})
            if best is None or v < best[0]: best = (v, m, g)
        P_te["XGB_TUNED"], P_va["XGB_TUNED"] = best[1].predict(Xte), best[1].predict(Xva)
    val = {k: rmse(yva, v) for k, v in P_va.items()}
    return {k: np.asarray(v, np.float32) for k, v in P_te.items()}, val, log, dict(n_train=len(tr), n_val=len(va),
            train_mean=float(ytr.mean()), train_sd=float(ytr.std()))

# --------------------------------------------------------------------------------------------------
# 4. RUN (resumable)
# --------------------------------------------------------------------------------------------------
LABELS = [("AUC", True), ("LN_IC50", False), ("AUC_CTRP", False)]
for rr in range(1, 6):
    f_done = OUT / f"R{rr}_DONE.json"
    if f_done.exists(): print(f"\n[4] R{rr} already done, skipped"); continue
    t0 = time.time(); S = splits[f"STRICT_R{rr}"].to_numpy()
    tr, va, te = (np.flatnonzero(S == p) for p in ("TRAIN", "VALIDATION", "TEST"))
    out = pd.DataFrame({"CTRP_PAIR_INDEX": pairs.CTRP_PAIR_INDEX.to_numpy()[te], "NEST": splits[f"NEST_R{rr}"].to_numpy()[te]})
    info = dict(replicate=rr)
    for label, tuned in LABELS:
        pte, val, log, meta = run_label(label, tr, va, te, tuned)
        for k, v in pte.items(): out[f"{label}__{k}"] = v
        info[label] = dict(val_rmse=val, **meta)
        if log: pd.DataFrame(log).to_csv(OUT / f"R{rr}_{label}_TUNING.csv", index=False); \
                info[label]["tuned_best"] = min(log, key=lambda d: d["VAL_RMSE"])
        print(f"    R{rr} {label:<8} n_train {meta['n_train']:,} | VAL RMSE " +
              " ".join(f"{k} {v:.4f}" for k, v in val.items()))
    out.to_parquet(OUT / f"R{rr}_TEST_PREDICTIONS.parquet", index=False)
    info["pred_sha256"] = sha_f(OUT / f"R{rr}_TEST_PREDICTIONS.parquet"); info["seconds"] = round(time.time() - t0)
    f_done.write_text(json.dumps(info, indent=2, default=float))
    print(f"[4] R{rr} done in {info['seconds']} s"); gc.collect()

# --------------------------------------------------------------------------------------------------
# 5. LOCK
# --------------------------------------------------------------------------------------------------
preds = {rr: OUT / f"R{rr}_TEST_PREDICTIONS.parquet" for rr in range(1, 6)}
for rr, p in preds.items():
    d = pd.read_parquet(p); pc = [c for c in d.columns if "__" in c]
    gates[f"R{rr}_PREDS_FINITE"] = bool(np.isfinite(d[pc].to_numpy()).all())
    gates[f"R{rr}_PRED_SHA_MATCH"] = sha_f(p) == json.loads((OUT / f"R{rr}_DONE.json").read_text())["pred_sha256"]
lock = dict(stage="CTRP-C2", protocol_sha256=PH, split_sha256=rep1["split_sha256"], test_labels_used=False,
            xgboost_version=xgb.__version__, xgboost_device="cuda",
            predictions={f"R{rr}": sha_f(p) for rr, p in preds.items()}, gates={k: bool(v) for k, v in gates.items()},
            locked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
assert all(gates.values()), [k for k, v in gates.items() if not v]
(OUT / "CTRP_C2_LOCK.json").write_text(json.dumps(lock, indent=2))
with zipfile.ZipFile(ROOT / "NAFIZ_CTRP_C2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()): z.write(p, p.relative_to(ROOT))
print(f"\n[5] {sum(gates.values())}/{len(gates)} gates PASS | predictions LOCKED | saved {ROOT / 'NAFIZ_CTRP_C2.zip'}")
