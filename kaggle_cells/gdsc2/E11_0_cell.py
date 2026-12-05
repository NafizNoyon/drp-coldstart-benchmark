# ==================================================================================================
# NAFIZ — E11-0
# RESTORE + VERIFY ALL MATCHED-RUN TEST PREDICTIONS (7 models x 5 runs) FOR E11 STATISTICS
# (+ post-hoc E10 robust pathway consensus by median rank, descriptive)
#
# GPU      : not needed
# INTERNET : not needed
# ATTACH   : nafiz-step23d1-gcnpath-full-resume (23A pairs), nafiz-ppg-drn-artifacts (PPG_DRN runs),
#            NEW dataset "nafiz-baseline-predictions" with these 4 ZIPs from E:\Drug Response Prediction:
#              STEP23D1_GCNPATH_CONTINUATION.zip
#              NAFIZ_STEP23D2_DEEPFUSION_5OF5_HANDOFF.zip
#              NAFIZ_STEP23D3_T5F_HYPERGRAPHCDR_CONSOLIDATED_AUDIT.zip
#              STEP23B2_FULL_CLASSICAL_BASELINES_OUTPUTS.zip
#
# No model is run. Every candidate prediction column found in any CSV/parquet is matched to a (model, run)
# ONLY if (a) its pair set equals that run's frozen TEST set exactly and (b) its recomputed RMSE equals the
# RMSE already recorded for that model and run (|diff| < 5e-4). All TEST evaluations are already complete;
# TEST labels are read here only to verify archived predictions and to build the E11 input table.
# ==================================================================================================

import json, re, time, hashlib, zipfile, warnings, io
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

print("=" * 100)
print("NAFIZ — E11-0 | RESTORE AND VERIFY MATCHED-RUN TEST PREDICTIONS")
print("=" * 100)
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E11"; ROOT.mkdir(parents=True, exist_ok=True)
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
# recorded TEST RMSE (project knowledge base / PPG_DRN-3 REF); used ONLY to identify archived files
REF = {"GLOBAL_MEAN":   [3.679987, 2.755819, 1.875940, 3.710278, 2.768120],
       "RIDGE":         [3.5074, 2.5789, 2.2909, 3.4975, 1.3381],
       "XGBOOST":       [3.213307, 2.517210, 2.263865, 3.178053, 1.310434],
       "GCNPath":       [3.040983, 2.390912, 2.065059, 2.894065, 1.370437],
       "DeepFusionCDR": [3.205895, 2.997942, 2.350789, 3.487012, 1.473669],
       "HypergraphCDR": [3.371859, 2.531503, 2.813453, 3.287447, 1.262023],
       "PPG_DRN":       [2.9526, 2.3814, 2.2756, 2.9143, 1.4867]}
TOL = {m: (6e-5 if m in ("RIDGE", "PPG_DRN") else 5e-4) for m in REF}
TOL = {m: 6e-5 + (5e-5 if m in ("RIDGE", "PPG_DRN") else 0) for m in REF}   # 4-decimal refs need +-5e-5 rounding room
HINT = [("GCNPATH", "GCNPath"), ("DEEPFUSION", "DeepFusionCDR"), ("HYPERGRAPH", "HypergraphCDR"), ("XGB", "XGBOOST"),
        ("RIDGE", "RIDGE"), ("GLOBAL_MEAN", "GLOBAL_MEAN"), ("PPG", "PPG_DRN")]
T0 = time.time(); gates = {}

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()
def find_one(name):
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]

# --------------------------------------------------------------------------------------------------
# 0. FROZEN SPLITS + TEST LABELS (already evaluated runs)
# --------------------------------------------------------------------------------------------------
print("\n[0] FROZEN SPLITS AND TEST SETS")
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
split_cols = ([f"SCAFFOLD_DRUG_BLIND_R{r}" for r in range(1, 6)] + [f"CELL_BLIND_R{r}" for r in range(1, 6)]
              + [f"STRICT_DOUBLE_BLIND_R{r}" for r in range(1, 6)])
sp = pd.read_parquet(PAIRS, columns=["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW",
                                     "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "LN_IC50", *split_cols])
sp = sp.sort_values("IMPLEMENTATION_PAIR_INDEX", kind="mergesort").reset_index(drop=True)
gates["FROZEN_SPLIT_SHA"] = hashlib.sha256(sp[["IMPLEMENTATION_PAIR_INDEX", *split_cols]].to_csv(index=False, lineterminator="\n").encode()).hexdigest() == EXPECTED_SPLIT_SHA
assert gates["FROZEN_SPLIT_SHA"]
TEST = {r: sp[sp[r] == "TEST"][["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW",
                                  "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "LN_IC50"]].reset_index(drop=True) for r in RUNS}
for r in RUNS:
    print(f"    {r}: TEST pairs {len(TEST[r]):,}")
TEST_IDX = {r: set(TEST[r].IMPLEMENTATION_PAIR_INDEX) for r in RUNS}

# --------------------------------------------------------------------------------------------------
# 1. SCAN ALL TABLES (also inside nested ZIPs) FOR CANDIDATE PREDICTION COLUMNS
# --------------------------------------------------------------------------------------------------
print("\n[1] SCANNING ARCHIVES FOR PREDICTION TABLES")
RUN_RE = re.compile(r"(STRICT_DOUBLE_BLIND_R[1-5]|SCAFFOLD_DRUG_BLIND_R[1-5]|CELL_BLIND_R[1-5])", re.I)

def iter_tables():
    for f in sorted(INPUT.rglob("*")):
        if not f.is_file():
            continue
        suf = f.suffix.lower()
        if suf in (".csv", ".parquet") and f.stat().st_size < 2_000_000_000:
            yield str(f), (lambda f=f: f.read_bytes()), suf
        elif suf == ".zip":
            try:
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        s2 = Path(n).suffix.lower()
                        if s2 in (".csv", ".parquet"):
                            yield f"{f}::{n}", (lambda f=f, n=n: zipfile.ZipFile(f).read(n)), s2
                        elif s2 == ".zip":
                            inner = io.BytesIO(z.read(n))
                            with zipfile.ZipFile(inner) as z2:
                                for n2 in z2.namelist():
                                    s3 = Path(n2).suffix.lower()
                                    if s3 in (".csv", ".parquet"):
                                        yield f"{f}::{n}::{n2}", (lambda b=inner.getvalue(), n2=n2: zipfile.ZipFile(io.BytesIO(b)).read(n2)), s3
            except zipfile.BadZipFile:
                pass

def read(b, suf):
    return pd.read_parquet(io.BytesIO(b)) if suf == ".parquet" else pd.read_csv(io.BytesIO(b), low_memory=False)

def key_frame(df):
    """Return a frame with IMPLEMENTATION_PAIR_INDEX if any supported key exists, else None."""
    cols = {c.upper(): c for c in df.columns}
    for k in ("IMPLEMENTATION_PAIR_INDEX", "PAIR_INDEX", "PAIR_ID"):
        if k in cols:
            return df.rename(columns={cols[k]: "IMPLEMENTATION_PAIR_INDEX"})
    for dk, ck in (("DRUG_PARENT_ROW", "PATHWAY_CELL_ROW"), ("STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID")):
        if dk in cols and ck in cols:
            d2 = df.rename(columns={cols[dk]: dk, cols[ck]: ck})
            m = sp[["IMPLEMENTATION_PAIR_INDEX", dk, ck]]
            if dk == "STRICT_PARENT_INCHIKEY":
                d2[dk] = d2[dk].astype(str).str.upper(); d2[ck] = d2[ck].astype(str)
                m = m.assign(**{dk: m[dk].astype(str).str.upper(), ck: m[ck].astype(str)})
            return d2.merge(m, on=[dk, ck], how="left")
    return None

def hint_model(s):
    s = s.upper()
    for k, m in HINT:
        if k in s:
            return m
    return None

found = {}      # (model, run) -> dict
n_tables = n_cand = 0
for label, getb, suf in iter_tables():
    try:
        b = getb(); df = read(b, suf)
    except Exception:
        continue
    n_tables += 1
    pcols = [c for c in df.columns if "PRED" in str(c).upper() and "TRUE" not in str(c).upper()
             and pd.api.types.is_numeric_dtype(df[c]) and not any(x in str(c).upper() for x in ("NO_CNV", "NO_DAMAGING", "EXPRESSION_ONLY"))]
    if not pcols:
        continue
    kf = key_frame(df)
    if kf is None or kf.IMPLEMENTATION_PAIR_INDEX.isna().any():
        continue
    # split by run column if present, else by path/file run tag, else try all runs by pair-set equality
    run_col = next((c for c in kf.columns if kf[c].dtype == object and kf[c].astype(str).str.fullmatch(RUN_RE.pattern, case=False).mean() > 0.99), None)
    groups = ([(str(rv).upper(), g) for rv, g in kf.groupby(run_col)] if run_col is not None
              else [((RUN_RE.search(label).group(1).upper() if RUN_RE.search(label) else None), kf)])
    for run_tag, gdf in groups:
        idx = set(gdf.IMPLEMENTATION_PAIR_INDEX.astype(int))
        runs_try = [run_tag] if run_tag in RUNS else ([r for r in RUNS if TEST_IDX[r] == idx] if run_tag is None else [])
        for r in runs_try:
            if idx != TEST_IDX[r] or len(gdf) != len(TEST_IDX[r]):
                continue
            t = TEST[r].merge(gdf[["IMPLEMENTATION_PAIR_INDEX", *pcols]].assign(IMPLEMENTATION_PAIR_INDEX=gdf.IMPLEMENTATION_PAIR_INDEX.astype(int)),
                              on="IMPLEMENTATION_PAIR_INDEX", how="left")
            for c in pcols:
                n_cand += 1
                p = t[c].to_numpy(np.float64)
                if not np.isfinite(p).all():
                    continue
                rmse = float(np.sqrt(np.mean((p - t.LN_IC50.to_numpy()) ** 2)))
                hm = hint_model(str(c)) or hint_model(label)
                ri = RUNS.index(r)
                matches = [m for m in REF if abs(rmse - REF[m][ri]) <= TOL[m]]
                if hm in matches:
                    m = hm
                elif len(matches) == 1 and (hm is None or hm not in REF):
                    m = matches[0]
                else:
                    continue
                key = (m, r)
                if key not in found:
                    found[key] = dict(MODEL=m, RUN=r, SOURCE=label, COLUMN=str(c), RMSE_RECOMPUTED=rmse, RMSE_RECORDED=REF[m][ri],
                                      ABS_DIFF=abs(rmse - REF[m][ri]), PRED=p, PRED_SHA=sha256_bytes(np.round(p, 6).tobytes()))
                elif found[key]["PRED_SHA"] != sha256_bytes(np.round(p, 6).tobytes()):
                    found[key].setdefault("ALT_SOURCES_DIFFERENT_VALUES", []).append(label)
print(f"    tables read {n_tables:,} | candidate prediction columns on exact TEST sets {n_cand:,}")

# --------------------------------------------------------------------------------------------------
# 2. COVERAGE + UNIFIED TABLE
# --------------------------------------------------------------------------------------------------
print("\n[2] COVERAGE (model x run): recomputed RMSE vs recorded")
cov = pd.DataFrame(index=list(REF), columns=[r.replace("STRICT_DOUBLE_BLIND_", "S").replace("SCAFFOLD_DRUG_BLIND_", "SC").replace("CELL_BLIND_", "C") for r in RUNS])
for m in REF:
    for r in RUNS:
        cov.loc[m, r.replace("STRICT_DOUBLE_BLIND_", "S").replace("SCAFFOLD_DRUG_BLIND_", "SC").replace("CELL_BLIND_", "C")] = (
            f"{found[(m, r)]['RMSE_RECOMPUTED']:.4f}" if (m, r) in found else "MISSING")
print(cov.to_string())
missing = [f"{m}|{r}" for m in REF for r in RUNS if (m, r) not in found]
conflict = [f"{k[0]}|{k[1]}" for k, v in found.items() if v.get("ALT_SOURCES_DIFFERENT_VALUES")]
gates["ALL_35_MODEL_RUN_PREDICTIONS_FOUND"] = not missing
gates["NO_CONFLICTING_DUPLICATE_PREDICTIONS"] = not conflict
for k in conflict:
    print("    CONFLICT (same model/run, different values, both matching RMSE):", k)
rows = []
for (m, r), v in found.items():
    t = TEST[r]
    rows.append(pd.DataFrame(dict(RUN=r, MODEL=m, IMPLEMENTATION_PAIR_INDEX=t.IMPLEMENTATION_PAIR_INDEX, DRUG_PARENT_ROW=t.DRUG_PARENT_ROW,
                                  PATHWAY_CELL_ROW=t.PATHWAY_CELL_ROW, Y_TRUE=t.LN_IC50, Y_PRED=v["PRED"])))
U = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
upath = ROOT / "E11_MATCHED_TEST_PREDICTIONS.parquet"
if len(U):
    U.to_parquet(upath, index=False)
prov = pd.DataFrame([{k: v for k, v in d.items() if k != "PRED"} for d in found.values()]).sort_values(["MODEL", "RUN"])
prov.to_csv(ROOT / "E11_0_PREDICTION_PROVENANCE.csv", index=False)
with pd.option_context("display.width", 250, "display.max_colwidth", 90):
    print("\n    provenance (source file :: column):")
    for _, rw in prov.iterrows():
        print(f"    {rw.MODEL:<14} {rw.RUN:<24} diff {rw.ABS_DIFF:.1e} | {Path(rw.SOURCE.split('::')[0]).name}{'::' + rw.SOURCE.split('::', 1)[1] if '::' in rw.SOURCE else ''} :: {rw.COLUMN}")

# --------------------------------------------------------------------------------------------------
# 3. POST-HOC E10 ROBUST CONSENSUS (median rank across 5 runs; descriptive, supplement only)
# --------------------------------------------------------------------------------------------------
print("\n[3] E10 ROBUST PATHWAY CONSENSUS (post-hoc, descriptive): median rank across the 5 runs")
e10 = {}
for r in RUNS:
    hits = sorted(WORK.rglob(f"NAFIZ_E10/{r}/E10_PAIR_PATHWAY_IG.npz")) + sorted(INPUT.rglob(f"{r}/E10_PAIR_PATHWAY_IG.npz"))
    if hits:
        e10[r] = np.load(hits[0])["global_importance"]
if len(e10) == 5:
    ranks = np.vstack([(-e10[r]).argsort().argsort() + 1 for r in RUNS])
    med, worst = np.median(ranks, 0), ranks.max(0)
    pidx = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv")).sort_values("PATHWAY_MATRIX_INDEX").reset_index(drop=True)
    names = {}
    for f in sorted(INPUT.rglob("*.csv")):
        if "REACTOME" in f.name.upper() or "PATHWAY" in f.name.upper():
            try:
                c = pd.read_csv(f, nrows=0).columns
                if "REACTOME_PATHWAY_ID" in c and "PATHWAY_NAME" in c:
                    t = pd.read_csv(f, usecols=["REACTOME_PATHWAY_ID", "PATHWAY_NAME"]).dropna()
                    for k, v in zip(t.REACTOME_PATHWAY_ID.astype(str), t.PATHWAY_NAME.astype(str)):
                        names.setdefault(k, v)
            except Exception:
                pass
    order = np.lexsort((worst, med))[:25]
    RC = pd.DataFrame(dict(RANK=np.arange(1, 26), REACTOME_PATHWAY_ID=pidx.REACTOME_PATHWAY_ID.astype(str).to_numpy()[order],
                           PATHWAY_NAME=[names.get(k, "") for k in pidx.REACTOME_PATHWAY_ID.astype(str).to_numpy()[order]],
                           MEDIAN_RANK=med[order], WORST_RANK=worst[order],
                           **{f"RANK_{i+1}": ranks[i, order] for i in range(5)}))
    RC.to_csv(ROOT / "E10B_ROBUST_CONSENSUS_MEDIAN_RANK.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(RC.to_string(index=False))
    print("    (RANK_1..5 = SR1, SR2, SR3, Scaffold R1, Cell R1; 2,123 pathways; top 5% = rank <= 106)")
else:
    print(f"    E10 outputs found for {len(e10)}/5 runs -> skipped (attach NAFIZ_E10_EXPLAINABILITY or run in the E10 session)")

print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
if missing:
    print("    MISSING:", ", ".join(missing))
zp = WORK / "NAFIZ_E11_0_MATCHED_PREDICTIONS.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ROOT.glob("*")):
        z.write(f, arcname=f.name)
print("\n" + "=" * 100)
print("ZIP:", zp, f"| {zp.stat().st_size/2**20:.1f} MiB | unified rows {len(U):,} | runtime {(time.time()-T0)/60:.1f} min")
print("STATUS:", "E11_0_PREDICTIONS_RESTORED" if all(gates.values()) else "E11_0_REVIEW_REQUIRED (send this output)")
print("=" * 100)
