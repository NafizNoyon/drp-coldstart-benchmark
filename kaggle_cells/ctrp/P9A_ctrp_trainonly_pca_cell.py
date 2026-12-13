# ==================================================================================================
# NAFIZ | P9A | CTRPv2 SENSITIVITY: TRAIN-ONLY PCA + PER-SPLIT RIDGE PENALTY  (Review 1, Q1-024)
# --------------------------------------------------------------------------------------------------
# What changes against the locked C2 run (everything else identical: splits, labels, drug fingerprints,
# XGBoost fixed and tuned grids, seeds):
#   * z-scoring and the three 48-component PCAs of the cell features are fitted on the TRAINING cell
#     lines of each replicate only (C2 fitted them on all 713 cell lines, including test cells);
#   * the ridge penalty is chosen per replicate and label on the VALIDATION set from
#     [0.01, 0.1, 1, 10, 100, 1e3, 1e4] (C2 used 0.1 throughout).
# Order: train + predict (TRAIN/VALIDATION labels only) -> hash + LOCK -> read TEST labels once ->
# metrics and paired comparisons in the C3 format. This is a declared post hoc sensitivity analysis and
# the second read of the CTRPv2 test labels; the primary C2/C3 results are not changed.
# Needs : Internet ON (installs RDKit 2026.03.6 if missing) | GPU (T4) or CPU | the 18B feature datasets already attached to the old notebook |
#         CTRP C0 + C1 outputs (NAFIZ_CTRP_C0.zip, NAFIZ_CTRP_C1.zip) attached as a dataset or in
#         /kaggle/working | internet ON only if CTRPv2.csv is not found (downloaded from Zenodo).
# Output: /kaggle/working/NAFIZ_P9A_CTRP_TRAINONLY.zip
# ==================================================================================================
import json, time, hashlib, zipfile, warnings, gc, subprocess, shutil, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import xgboost as xgb
from xgboost import XGBRegressor
import sys, importlib
# RDKit: same frozen version as all earlier steps (2026.03.6), installed in an isolated folder without touching other packages
try:
    from rdkit import rdBase
    assert rdBase.rdkitVersion == "2026.03.6"
except Exception:
    _T = Path("/kaggle/working/nafiz_p9a_rdkit")
    if not (_T / "rdkit").exists():
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--no-deps",
                             "--target", str(_T), "rdkit==2026.3.6"], capture_output=True, text=True)
        assert _r.returncode == 0, "RDKit install failed (turn Kaggle Internet ON): " + (_r.stdout + _r.stderr)[-1500:]
    for _n in [n for n in list(sys.modules) if n == "rdkit" or n.startswith("rdkit.")]: del sys.modules[_n]
    sys.path.insert(0, str(_T)); importlib.invalidate_caches()
    from rdkit import rdBase
assert rdBase.rdkitVersion == "2026.03.6", f"RDKit {rdBase.rdkitVersion} != 2026.03.6"
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")

ROOT, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
OUT = ROOT / "NAFIZ_P9A"; OUT.mkdir(parents=True, exist_ok=True)
STAGE = ROOT / "NAFIZ_P9A_inputs"; STAGE.mkdir(exist_ok=True)
sha_b = lambda b: hashlib.sha256(b).hexdigest()
def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def find_any(name):
    """Look in /kaggle/working and /kaggle/input, then inside any zip under them (extracted to STAGE)."""
    for b in (ROOT, INPUT):
        h = [p for p in sorted(b.rglob(name)) if "NAFIZ_P9A" not in str(p)]
        if h: return h[0]
    for b in (INPUT, ROOT):
        for zp in sorted(b.rglob("*.zip")):
            if "NAFIZ_P9A" in str(zp): continue
            try:
                with zipfile.ZipFile(zp) as z:
                    m = [n for n in z.namelist() if n.endswith("/" + name) or n == name]
                    if m:
                        z.extract(m[0], STAGE); return STAGE / m[0]
            except zipfile.BadZipFile:
                pass
    raise FileNotFoundError(f"{name} not found in /kaggle/working, /kaggle/input or their zip files")

print("=" * 100); print("NAFIZ P9A | CTRPv2 train-only PCA + per-split ridge penalty | post hoc sensitivity"); print("=" * 100)

# --------------------------------------------------------------------------------------------------
# 0. LOCKED INPUTS (same checks as C2)
# --------------------------------------------------------------------------------------------------
P = json.loads(find_any("CTRP_C1_PROTOCOL.json").read_text())
PH = sha_b(json.dumps(P, sort_keys=True, separators=(",", ":")).encode())
rep1 = json.loads(find_any("CTRP_C1_REPORT.json").read_text())
assert PH == rep1["protocol_sha256"] == "b95cd18fc847794b34cb8f6c016481c36d5525129f1c90f6644f69f29bf13aed", "PROTOCOL HASH MISMATCH"
splits = pd.read_parquet(find_any("CTRP_C1_SPLITS.parquet"))
assert sha_b(splits.to_csv(index=False, lineterminator="\n").encode()) == rep1["split_sha256"], "SPLIT HASH MISMATCH"
f_pairs = find_any("CTRP_C0_PAIRS.parquet"); assert sha_f(f_pairs) == P["data"]["c0_pairs_sha256"], "PAIRS HASH MISMATCH"
pairs = pd.read_parquet(f_pairs).sort_values("CTRP_PAIR_INDEX").reset_index(drop=True)
assert np.array_equal(pairs.CTRP_PAIR_INDEX.to_numpy(), splits.CTRP_PAIR_INDEX.to_numpy())
drugs = pd.read_csv(find_any("CTRP_C0_DRUGS.csv"), dtype={"pubchem_id": str})
print(f"[0] protocol {PH[:12]} | split {rep1['split_sha256'][:12]} | pairs {len(pairs):,} | xgboost {xgb.__version__}")

# CTRPv2 response file (same file and SHA as C0)
RESP_SHA = "14488de3ecff0a7499eddbc10d22cdec389549c8506a93516a547e619f90b412"
def get_resp():
    for b in (ROOT, INPUT):
        for p in sorted(b.rglob("CTRPv2.csv")):
            if "DIPK" not in str(p) and sha_f(p) == RESP_SHA: return p
    raw = ROOT / "NAFIZ_CTRP" / "raw"; raw.mkdir(parents=True, exist_ok=True); zp = raw / "CTRPv2.zip"
    for b in (INPUT,):
        loc = sorted(b.rglob("CTRPv2.zip"))
        if loc: shutil.copy(loc[0], zp)
    UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    urls = []
    for rid in ("23159774", "17600096"):          # DrEval CTRPv2 record (C0) and its concept record (C0a)
        try:
            req = urllib.request.Request(f"https://zenodo.org/api/records/{rid}", headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp: rec = json.load(resp)
            urls += [f["links"].get(k) for f in rec.get("files", []) if f.get("key") == "CTRPv2.zip" for k in ("self", "content")]
        except Exception as e:
            print(f"    [api] record {rid}: {e}")
        urls += [f"https://zenodo.org/api/records/{rid}/files/CTRPv2.zip/content", f"https://zenodo.org/records/{rid}/files/CTRPv2.zip?download=1"]
    urls = [u for i, u in enumerate(urls) if u and u not in urls[:i]]
    for url in urls:
        if zp.exists() and zipfile.is_zipfile(zp): break
        for tool in (["curl", "-L", "--fail", "-sS", "-A", UA, "-o", str(zp), url], ["wget", "-q", "-U", UA, "-O", str(zp), url]):
            r_ = subprocess.run(tool, capture_output=True, text=True)
            ok = zp.exists() and zipfile.is_zipfile(zp)
            print(f"    [try] {tool[0]} {url[:90]} -> {'OK' if ok else 'fail'} {r_.stderr.strip()[:100]}")
            if ok: break
            zp.unlink(missing_ok=True)
    assert zp.exists() and zipfile.is_zipfile(zp), ("CTRPv2.zip could not be downloaded. Download it in your browser from "
        "https://zenodo.org/records/23159774 , add it to a Kaggle dataset, attach it and rerun this cell.")
    with zipfile.ZipFile(zp) as z: z.extractall(raw / "CTRPv2")
    for p in sorted((raw / "CTRPv2").rglob("CTRPv2.csv")):
        if sha_f(p) == RESP_SHA: return p
    raise SystemExit("CTRPv2.csv SHA does not match the C0 record")
F_RESP = get_resp(); print(f"    response file {F_RESP} (SHA matches C0)")

# --------------------------------------------------------------------------------------------------
# 1. LABELS (TEST labels sealed until the lock is written)
# --------------------------------------------------------------------------------------------------
r = pd.read_csv(F_RESP, usecols=["cellosaurus_id", "pubchem_id", "AUC_curvecurator", "IC50_curvecurator", "area_under_curve"],
                dtype={"pubchem_id": str}, low_memory=False)
r["pubchem_id"] = r.pubchem_id.str.strip().str.replace(r"\.0$", "", regex=True)
cells = pd.read_csv(sorted(INPUT.rglob("18B_PRIMARY_PATHWAY_CELL_INDEX.csv"))[0])
r["PATHWAY_CELL_ROW"] = r.cellosaurus_id.astype(str).str.strip().map(dict(zip(cells.CANONICAL_CELL_ID.astype(str), cells.PATHWAY_CELL_INDEX.astype(int))))
r["PARENT_INCHIKEY"] = r.pubchem_id.map(dict(zip(drugs.pubchem_id, drugs.PARENT_INCHIKEY)))
r = r.dropna(subset=["PATHWAY_CELL_ROW", "PARENT_INCHIKEY"])
for c in ("AUC_curvecurator", "IC50_curvecurator", "area_under_curve"): r[c] = pd.to_numeric(r[c], errors="coerce")
r["LN_IC50"] = np.where(r.IC50_curvecurator > 0, np.log(r.IC50_curvecurator.where(r.IC50_curvecurator > 0)), np.nan)
r = r[np.isfinite(r.AUC_curvecurator)]
lab = (r.groupby(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]).agg(AUC=("AUC_curvecurator", "mean"), LN_IC50=("LN_IC50", "mean"),
       AUC_CTRP=("area_under_curve", "mean")).reset_index())
lab["PATHWAY_CELL_ROW"] = lab.PATHWAY_CELL_ROW.astype(int)
lab = pairs[["CTRP_PAIR_INDEX", "PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]].merge(lab, how="left", on=["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"])
assert len(lab) == len(pairs) and lab.AUC.notna().all()
_Y = {k: lab[k].to_numpy(np.float64) for k in ("AUC", "LN_IC50", "AUC_CTRP")}
_SEALED = {"open": False}
def y_of(label, idx, part):
    assert part in ("TRAIN", "VALIDATION") or (part == "TEST" and _SEALED["open"]), "TEST labels are sealed until the lock"
    return _Y[label][idx]
del r, lab; gc.collect()

# --------------------------------------------------------------------------------------------------
# 2. FEATURES: raw matrices; z-scoring and PCA are fitted per replicate on TRAINING cells only
# --------------------------------------------------------------------------------------------------
def _one(z): return z["values"] if "values" in z.files else z[z.files[0]]
def f18(n): return sorted(INPUT.rglob(n))[0]
expr = _one(np.load(f18("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz"))).astype(np.float64)
dmg = _one(np.load(f18("18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz"))).astype(np.float64)
cnv = _one(np.load(f18("18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz"))).astype(np.float64)
mk = np.load(f18("18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz"))
frac, cprof = mk["finite_member_fraction"].astype(np.float32), mk["cnv_profile_observed"].astype(np.float32)

def cell_features(train_cells):
    tc = np.asarray(sorted(set(int(c) for c in train_cells)))
    em, es = expr[tc].mean(0), expr[tc].std(0); es = np.where(es < 1e-8, 1.0, es); ez = (expr - em) / es
    with np.errstate(all="ignore"):
        cm_, cs_ = np.nanmean(cnv[tc], 0), np.nanstd(cnv[tc], 0)
    cm_ = np.where(np.isfinite(cm_), cm_, 0.0); cs_ = np.where(np.isfinite(cs_) & (cs_ >= 1e-8), cs_, 1.0)
    cz = (cnv - cm_) / cs_; cz = np.where(np.isfinite(cz), cz, 0.0)
    pcs = [PCA(n_components=48, svd_solver="full").fit(a[tc]).transform(a).astype(np.float32) for a in (ez, dmg, cz)]
    F = np.concatenate(pcs + [cprof[:, None], frac.mean(axis=1, keepdims=True)], axis=1).astype(np.float32)
    assert F.shape == (713, 146) and np.isfinite(F).all(); return F, len(tc)

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
dkeys = sorted(pairs.PARENT_INCHIKEY.unique()); drow = {k: i for i, k in enumerate(dkeys)}
psmi = drugs.drop_duplicates("PARENT_INCHIKEY").set_index("PARENT_INCHIKEY").PARENT_SMILES
DFP = np.stack([fpgen.GetFingerprintAsNumPy(Chem.MolFromSmiles(psmi[k])) for k in dkeys]).astype(np.float32)
DR = pairs.PARENT_INCHIKEY.map(drow).to_numpy(); CR = pairs.PATHWAY_CELL_ROW.to_numpy()

# --------------------------------------------------------------------------------------------------
# 3. MODELS (as C2, plus ridge penalty selection)
# --------------------------------------------------------------------------------------------------
try:
    XGBRegressor(n_estimators=2, device="cuda", tree_method="hist").fit(np.zeros((4, 2)), np.zeros(4)); DEV = "cuda"
except Exception:
    DEV = "cpu"
FIXED = dict(objective="reg:squarederror", n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=1, subsample=0.8,
             colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", random_state=1001, device=DEV)
GRID = [dict(max_depth=d, min_child_weight=w, colsample_bytree=c) for d in (4, 6, 8) for w in (1, 10) for c in (0.5, 0.8)]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

def run_label(label, tr, va, te, tuned, CELLF):
    X_of = lambda idx: np.concatenate([DFP[DR[idx]], CELLF[CR[idx]]], axis=1)
    tr = tr[np.isfinite(_Y[label][tr])]; va = va[np.isfinite(_Y[label][va])]
    ytr, yva = y_of(label, tr, "TRAIN"), y_of(label, va, "VALIDATION")
    sc = StandardScaler().fit(X_of(tr))
    Xtr, Xva, Xte = (sc.transform(X_of(i)).astype(np.float32) for i in (tr, va, te))
    P_te, P_va, log = {}, {}, []
    P_te["GLOBAL_MEAN"] = np.full(len(te), ytr.mean(), np.float32); P_va["GLOBAL_MEAN"] = np.full(len(va), ytr.mean())
    av = [(a, rmse(yva, Ridge(alpha=a).fit(Xtr, ytr).predict(Xva))) for a in ALPHAS]
    a_best = min(av, key=lambda t: t[1])[0]
    m = Ridge(alpha=a_best).fit(Xtr, ytr); P_te["RIDGE"], P_va["RIDGE"] = m.predict(Xte), m.predict(Xva)
    m = XGBRegressor(**FIXED).fit(Xtr, ytr, verbose=False); P_te["XGB_FIXED"], P_va["XGB_FIXED"] = m.predict(Xte), m.predict(Xva)
    if tuned:
        best = None
        for g in GRID:
            prm = {**FIXED, **g, "n_estimators": 2000, "early_stopping_rounds": 50, "eval_metric": "rmse"}
            m = XGBRegressor(**prm).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            v = rmse(yva, m.predict(Xva)); log.append({**g, "best_iteration": int(m.best_iteration), "VAL_RMSE": v})
            if best is None or v < best[0]: best = (v, m)
        P_te["XGB_TUNED"], P_va["XGB_TUNED"] = best[1].predict(Xte), best[1].predict(Xva)
    val = {k: rmse(yva, v) for k, v in P_va.items()}
    return ({k: np.asarray(v, np.float32) for k, v in P_te.items()}, val, log,
            dict(n_train=len(tr), n_val=len(va), train_sd=float(ytr.std()), ridge_alpha=a_best, ridge_val_curve=av))

# --------------------------------------------------------------------------------------------------
# 4. TRAIN + PREDICT (resumable per replicate)
# --------------------------------------------------------------------------------------------------
LABELS = [("AUC", True), ("LN_IC50", False), ("AUC_CTRP", False)]
for rr in range(1, 6):
    f_done = OUT / f"R{rr}_DONE.json"
    if f_done.exists(): print(f"[4] R{rr} already done, skipped"); continue
    t0 = time.time(); S = splits[f"STRICT_R{rr}"].to_numpy()
    tr, va, te = (np.flatnonzero(S == p) for p in ("TRAIN", "VALIDATION", "TEST"))
    CELLF, n_tc = cell_features(CR[tr])
    assert not (set(CR[tr]) & set(CR[te])), "training and test cell lines overlap"
    out = pd.DataFrame({"CTRP_PAIR_INDEX": pairs.CTRP_PAIR_INDEX.to_numpy()[te], "NEST": splits[f"NEST_R{rr}"].to_numpy()[te]})
    info = dict(replicate=rr, n_training_cells_for_pca=n_tc, xgb_device=DEV)
    for label, tuned in LABELS:
        pte, val, log, meta = run_label(label, tr, va, te, tuned, CELLF)
        for k, v in pte.items(): out[f"{label}__{k}"] = v
        info[label] = dict(val_rmse=val, **meta)
        if log: pd.DataFrame(log).to_csv(OUT / f"R{rr}_{label}_TUNING.csv", index=False)
        print(f"    R{rr} {label:<8} PCA cells {n_tc} | ridge alpha {meta['ridge_alpha']:g} | VAL " + " ".join(f"{k} {v:.4f}" for k, v in val.items()))
    out.to_parquet(OUT / f"R{rr}_TEST_PREDICTIONS.parquet", index=False)
    info["pred_sha256"] = sha_f(OUT / f"R{rr}_TEST_PREDICTIONS.parquet"); info["seconds"] = round(time.time() - t0)
    f_done.write_text(json.dumps(info, indent=2, default=float)); print(f"[4] R{rr} done in {info['seconds']} s"); gc.collect()

# --------------------------------------------------------------------------------------------------
# 5. LOCK (before any TEST label is read)
# --------------------------------------------------------------------------------------------------
preds = {rr: OUT / f"R{rr}_TEST_PREDICTIONS.parquet" for rr in range(1, 6)}
for rr, p in preds.items():
    assert sha_f(p) == json.loads((OUT / f"R{rr}_DONE.json").read_text())["pred_sha256"], f"R{rr} predictions changed"
f_lock = OUT / "P9A_LOCK.json"
if not f_lock.exists():
    f_lock.write_text(json.dumps(dict(stage="P9A", protocol_sha256=PH, split_sha256=rep1["split_sha256"], test_labels_used=False,
        predictions={f"R{rr}": sha_f(p) for rr, p in preds.items()}, locked_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=2))
lock = json.loads(f_lock.read_text()); lock_sha = sha_f(f_lock)
assert lock["predictions"] == {f"R{rr}": sha_f(p) for rr, p in preds.items()}, "predictions differ from the lock"
print(f"[5] LOCKED {lock['locked_at']} | lock SHA {lock_sha[:12]}")

# --------------------------------------------------------------------------------------------------
# 6. TEST READ (once) + METRICS + PAIRED COMPARISONS (C3 format, same B and seed)
# --------------------------------------------------------------------------------------------------
f_open = OUT / "TEST_OPENED.json"
assert not f_open.exists() or json.loads(f_open.read_text())["lock_sha256"] == lock_sha, "TEST already opened for other predictions"
f_open.write_text(json.dumps(dict(opened_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), lock_sha256=lock_sha), indent=2))
_SEALED["open"] = True
B, SEED = P["inference"]["B"], P["inference"]["seed"]
def two_way_weights(drug, cell, B, seed):
    rng = np.random.default_rng(seed)
    du, di = np.unique(drug, return_inverse=True); cu, ci = np.unique(cell, return_inverse=True)
    return (rng.multinomial(len(du), np.ones(len(du)) / len(du), size=B)[:, di] * rng.multinomial(len(cu), np.ones(len(cu)) / len(cu), size=B)[:, ci]).astype(float)
def _wrmse(w, y, p): return np.sqrt((w * (p - y) ** 2).sum(1) / w.sum(1))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj
INF = {rr: json.loads((OUT / f"R{rr}_DONE.json").read_text()) for rr in range(1, 6)}
M_ROWS, C_ROWS = [], []
idx_of = dict(zip(pairs.CTRP_PAIR_INDEX.to_numpy(), np.arange(len(pairs))))
for rr in range(1, 6):
    pr = pd.read_parquet(preds[rr]); ix = pr.CTRP_PAIR_INDEX.map(idx_of).to_numpy()
    for L in ("AUC", "LN_IC50", "AUC_CTRP"):
        pr[L] = y_of(L, ix, "TEST"); models = [c.split("__")[1] for c in pr.columns if c.startswith(L + "__")]
        for k, keep in ((21, [21]), (48, [21, 48]), (96, [21, 48, 96])):
            d = pr[pr.NEST.isin(keep) & np.isfinite(pr[L])]
            y, dg, cl = d[L].to_numpy(float), DR[d.CTRP_PAIR_INDEX.map(idx_of).to_numpy()], d.CTRP_PAIR_INDEX.map(idx_of).map(lambda i: CR[i]).to_numpy()
            pm = {m: d[f"{L}__{m}"].to_numpy(float) for m in models}
            w = two_way_weights(dg, cl, B, SEED); rb = {m: _wrmse(w, y, p) for m, p in pm.items()}
            for m, p in pm.items():
                M_ROWS.append(dict(REPLICATE=rr, LABEL=L, N_DRUGS=k, MODEL=m, N_PAIRS=len(y), RMSE=rmse(p, y),
                                   RMSE_LO=np.percentile(rb[m], 2.5), RMSE_HI=np.percentile(rb[m], 97.5),
                                   RMSE_OVER_TRAIN_SD=rmse(p, y) / INF[rr][L]["train_sd"]))
            rows = []
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    dd = rb[a] - rb[b]; pv = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / B)
                    rows.append(dict(REPLICATE=rr, LABEL=L, N_DRUGS=k, MODEL_A=a, MODEL_B=b, DELTA_RMSE=rmse(pm[a], y) - rmse(pm[b], y),
                                     CI_LO=np.percentile(dd, 2.5), CI_HI=np.percentile(dd, 97.5), P=min(pv, 1.0), SE=float(np.std(dd, ddof=1))))
            t = pd.DataFrame(rows); t["P_HOLM"] = holm(t.P)
            sig = (t.P_HOLM < 0.05) & ((t.CI_HI < 0) | (t.CI_LO > 0))
            t["VERDICT"] = np.where(sig & (t.DELTA_RMSE < 0), "A better", np.where(sig & (t.DELTA_RMSE > 0), "A worse", "not distinguishable"))
            C_ROWS += t.to_dict("records")
pd.DataFrame(M_ROWS).to_csv(OUT / "P9A_METRICS.csv", index=False)
C = pd.DataFrame(C_ROWS); C.to_csv(OUT / "P9A_COMPARE.csv", index=False)
pd.DataFrame([dict(REPLICATE=rr, LABEL=L, RIDGE_ALPHA=INF[rr][L]["ridge_alpha"], PCA_TRAINING_CELLS=INF[rr]["n_training_cells_for_pca"])
              for rr in range(1, 6) for L in ("AUC", "LN_IC50", "AUC_CTRP")]).to_csv(OUT / "P9A_RIDGE_ALPHA.csv", index=False)

M = pd.DataFrame(M_ROWS); m96 = M[(M.LABEL == "AUC") & (M.N_DRUGS == 96)].groupby("MODEL").RMSE.mean()
print("\n[6] mean test RMSE, AUC, 96 drugs (train-only PCA):", " | ".join(f"{k} {v:.4f}" for k, v in m96.items()))
res = C[C.LABEL == "AUC"].groupby("N_DRUGS").apply(lambda g: int((g.VERDICT != "not distinguishable").sum()), include_groups=False)
print("    resolved AUC comparisons (of 30) by test size:", res.to_dict())
with zipfile.ZipFile(ROOT / "NAFIZ_P9A_CTRP_TRAINONLY.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()): z.write(p, p.relative_to(ROOT))
print(f"\nSaved {ROOT / 'NAFIZ_P9A_CTRP_TRAINONLY.zip'}  -> download and send this zip.")
