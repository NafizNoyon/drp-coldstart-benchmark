# ==================================================================================================
# NAFIZ — STEP23D3-T5F-1
# CONSOLIDATED HYPERGRAPHCDR FIVE-RUN AUDIT — PART 1: ARCHIVE VERIFICATION + METRIC RECALCULATION
#
# GPU      : OFF (not needed)
# INTERNET : OFF (not needed)
# INPUT    : NAFIZ_2026_10_12_MASTER_RESUME_HANDOFF.zip attached as a Kaggle dataset
#            (works whether Kaggle kept it as .zip or auto-extracted it into a folder)
#
# READ-ONLY WITH RESPECT TO SCIENCE:
#   - NO training, NO model inference, NO optimizer
#   - NO source-dataset TEST-label access (only archived saved predictions are read)
#   - NO split regeneration
# WRITES ONLY: /kaggle/working/NAFIZ_T5F/ (new, stage-specific files)
# ==================================================================================================

import io, os, re, json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr
except Exception:
    spearmanr = None

print("=" * 100)
print("NAFIZ — STEP23D3-T5F-1 | MASTER ARCHIVE VERIFICATION + METRIC RECALCULATION")
print("=" * 100)

EXPECTED_MASTER_SHA = "8e5a2a1b0bf37c813233ac2cac77c6109f74a5a60e1c2079417524ed9bd055f1"
EXPECTED_SPLIT_SHA  = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/NAFIZ_T5F")
OUT.mkdir(parents=True, exist_ok=True)
TOL = 1e-6

# Historical, previously audited values (from notebook outputs of T1C/T2C/T3C/T4C/T5C)
HIST = {
    "STRICT_R1":   dict(N=1357,  BEST_EPOCH=27, RMSE=3.371859, MAE=2.306971, R2=0.089611,  PCC=0.468467, SCC=0.426295),
    "STRICT_R2":   dict(N=1344,  BEST_EPOCH=1,  RMSE=2.531503, MAE=2.014397, R2=0.155852,  PCC=0.707299, SCC=0.649795),
    "STRICT_R3":   dict(N=1374,  BEST_EPOCH=10, RMSE=2.813453, MAE=2.184426, R2=-1.257325, PCC=0.193306, SCC=0.238163),
    "SCAFFOLD_R1": dict(N=13510, BEST_EPOCH=25, RMSE=3.287447, MAE=2.227129, R2=0.143258,  PCC=0.507243, SCC=0.458215),
    "CELL_R1":     dict(N=13510, BEST_EPOCH=19, RMSE=1.262023, MAE=0.949681, R2=0.791935,  PCC=0.891277, SCC=0.841123),
}
HIST_TOL = 5e-6   # historical table is rounded to 6 decimals

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# --------------------------------------------------------------------------------------------------
# 1. LOCATE MASTER ARCHIVE
# --------------------------------------------------------------------------------------------------
print("\n[1] LOCATING MASTER ARCHIVE UNDER /kaggle/input")
zip_hits = [p for p in INPUT_ROOT.rglob("*.zip") if "MASTER" in p.name.upper() and "RESUME" in p.name.upper()]
dir_hits = [p for p in INPUT_ROOT.rglob("*") if p.is_dir() and "MASTER" in p.name.upper() and "RESUME" in p.name.upper()]
print("    ZIP candidates:", [str(p) for p in zip_hits])
print("    Extracted-folder candidates:", [str(p) for p in dir_hits])

# Virtual file table: (container, member_path, bytes)
VFILES = []
archive_report = {"master_mode": None, "master_sha256": None, "master_sha_match": None,
                  "master_zip_testzip": None, "nested": []}

def add_nested_zip(container_name, data):
    rec = {"nested_zip": container_name, "sha256": sha256_bytes(data), "bytes": len(data)}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            bad = zf.testzip()
            rec["testzip"] = "PASS" if bad is None else f"CORRUPT:{bad}"
            names = [n for n in zf.namelist() if not n.endswith("/")]
            rec["n_members"] = len(names)
            for n in names:
                VFILES.append((container_name, n, zf.read(n)))
    except Exception as e:
        rec["testzip"] = f"ERROR:{type(e).__name__}:{e}"
    archive_report["nested"].append(rec)

if zip_hits:
    mz = zip_hits[0]
    archive_report["master_mode"] = "ZIP"
    archive_report["master_path"] = str(mz)
    archive_report["master_sha256"] = sha256_file(mz)
    archive_report["master_sha_match"] = archive_report["master_sha256"] == EXPECTED_MASTER_SHA
    with zipfile.ZipFile(mz) as zf:
        bad = zf.testzip()
        archive_report["master_zip_testzip"] = "PASS" if bad is None else f"CORRUPT:{bad}"
        for n in zf.namelist():
            if n.endswith("/"):
                continue
            b = zf.read(n)
            if n.lower().endswith(".zip"):
                add_nested_zip(n, b)
            else:
                VFILES.append(("MASTER", n, b))
elif dir_hits:
    md = dir_hits[0]
    archive_report["master_mode"] = "EXTRACTED_FOLDER"
    archive_report["master_path"] = str(md)
    archive_report["master_sha_match"] = "NOT_VERIFIABLE_KAGGLE_AUTO_EXTRACTED"
    for p in md.rglob("*"):
        if p.is_file():
            b = p.read_bytes()
            rel = str(p.relative_to(md))
            if p.suffix.lower() == ".zip":
                add_nested_zip(rel, b)
            else:
                VFILES.append(("MASTER", rel, b))
else:
    raise FileNotFoundError(
        "Master archive not found. Attach NAFIZ_2026_10_12_MASTER_RESUME_HANDOFF.zip "
        "as a Kaggle dataset (Add Input) and rerun this cell."
    )

print(f"    Mode: {archive_report['master_mode']}")
print(f"    Master SHA256: {archive_report['master_sha256']}")
print(f"    Master SHA256 match: {archive_report['master_sha_match']}")
print(f"    Master ZIP integrity: {archive_report['master_zip_testzip']}")
print(f"    Nested ZIPs: {len(archive_report['nested'])}")
for r in archive_report["nested"]:
    print(f"      - {r['nested_zip']} | {r.get('bytes',0)/1e6:.3f} MB | testzip={r['testzip']} | members={r.get('n_members')}")
print(f"    Total readable files: {len(VFILES)}")

# --------------------------------------------------------------------------------------------------
# 2. ASSIGN FILES TO RUNS (path-based; printed for human verification)
# --------------------------------------------------------------------------------------------------
print("\n[2] RUN ASSIGNMENT")
def run_of(container, member):
    # files inside a nested run ZIP belong to that ZIP's run; master-level files use their own path
    s = (container if container != "MASTER" else member).upper()
    if "SCAFFOLD" in s or "T4" in s:
        return "SCAFFOLD_R1"
    if "CELL" in s or re.search(r"(^|[^A-Z0-9])T5", s):
        return "CELL_R1"
    if re.search(r"STRICT[_\-]?(DOUBLE[_\-]?BLIND[_\-]?)?R3|T3[A-Z_]", s):
        return "STRICT_R3"
    if re.search(r"STRICT[_\-]?(DOUBLE[_\-]?BLIND[_\-]?)?R2|T2[A-Z_]", s):
        return "STRICT_R2"
    if re.search(r"STRICT[_\-]?(DOUBLE[_\-]?BLIND[_\-]?)?R1|T1[A-Z_]", s):
        return "STRICT_R1"
    return "UNASSIGNED"

files_df = pd.DataFrame(
    [{"container": c, "member": m, "bytes": len(b), "sha256": sha256_bytes(b), "run": run_of(c, m)}
     for c, m, b in VFILES]
)
files_df.to_csv(OUT / "T5F1_FILE_INVENTORY.csv", index=False)
print(files_df.groupby("run").size().to_string())
for c in sorted(files_df["container"].unique()):
    runs = sorted(files_df.loc[files_df.container == c, "run"].unique())
    print(f"    {c} -> {runs}")

# --------------------------------------------------------------------------------------------------
# 3. SHA256 MANIFEST VERIFICATION (schema-tolerant)
# --------------------------------------------------------------------------------------------------
print("\n[3] SHA256 MANIFEST VERIFICATION")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

def manifest_pairs(obj):
    pairs = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and HEX64.match(v.lower()) and ("/" in k or "." in k):
                pairs.append((k, v.lower()))
            elif isinstance(v, (dict, list)):
                if isinstance(v, dict):
                    shas = [x for kk, x in v.items() if "sha" in kk.lower() and isinstance(x, str) and HEX64.match(x.lower())]
                    if shas and ("/" in k or "." in k):
                        pairs.append((k, shas[0].lower()))
                        continue
                pairs.extend(manifest_pairs(v))
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                pk = [k for k in it if any(t in k.lower() for t in ("path", "file", "name", "member", "relpath"))]
                sk = [k for k in it if "sha" in k.lower()]
                if pk and sk and isinstance(it[sk[0]], str) and HEX64.match(str(it[sk[0]]).lower()):
                    pairs.append((str(it[pk[0]]), str(it[sk[0]]).lower()))
                else:
                    pairs.extend(manifest_pairs(it))
    return pairs

man_rows = []
for c, m, b in VFILES:
    if "MANIFEST" in Path(m).name.upper() and m.lower().endswith(".json"):
        try:
            obj = json.loads(b.decode("utf-8"))
        except Exception as e:
            man_rows.append(dict(container=c, manifest=m, listed="", status=f"UNREADABLE:{e}"))
            continue
        pool = {(cc, mm): sha256_bytes(bb) for cc, mm, bb in VFILES if cc == c}
        for listed, sha in manifest_pairs(obj):
            lp = listed.replace("\\", "/").lstrip("./")
            hits = [v for (cc, mm), v in pool.items() if mm.replace("\\", "/").endswith(lp) or lp.endswith(mm.replace("\\", "/"))]
            if not hits:
                # manifest may list the nested ZIP itself
                hits = [r["sha256"] for r in archive_report["nested"] if r["nested_zip"].endswith(Path(lp).name)]
            if not hits:
                st = "LISTED_FILE_NOT_IN_ARCHIVE"
            elif sha in hits:
                st = "MATCH"
            else:
                st = "MISMATCH"
            man_rows.append(dict(container=c, manifest=m, listed=listed, status=st))
man_df = pd.DataFrame(man_rows, columns=["container", "manifest", "listed", "status"])
man_df.to_csv(OUT / "T5F1_MANIFEST_CHECK.csv", index=False)
print(man_df["status"].value_counts().to_string() if len(man_df) else "    No SHA256 manifest entries found")
if (man_df["status"] == "MISMATCH").any():
    print(man_df[man_df.status == "MISMATCH"].to_string(index=False))

# --------------------------------------------------------------------------------------------------
# 4. RECALCULATE METRICS FROM SAVED TEST PREDICTIONS
# --------------------------------------------------------------------------------------------------
print("\n[4] METRICS RECALCULATED FROM SAVED TEST PREDICTIONS (no inference, no source TEST labels)")

def read_table(m, b):
    ml = m.lower()
    if ml.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(b))
    if ml.endswith(".csv"):
        return pd.read_csv(io.BytesIO(b))
    if ml.endswith(".csv.gz"):
        return pd.read_csv(io.BytesIO(b), compression="gzip")
    return None

def pick_cols(df):
    cols = list(df.columns)
    low = {c: c.lower() for c in cols}
    true_c = [c for c in cols if any(t in low[c] for t in ("true", "observed", "actual", "target", "label"))
              or low[c] in ("y", "ln_ic50", "y_test")]
    true_c = [c for c in true_c if "pred" not in low[c] and pd.api.types.is_numeric_dtype(df[c])]
    pred_c = [c for c in cols if "pred" in low[c] and pd.api.types.is_numeric_dtype(df[c])]
    return true_c, pred_c

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    e = p - y
    sst = float(np.sum((y - y.mean()) ** 2))
    out = dict(
        RMSE=float(np.sqrt(np.mean(e ** 2))),
        MAE=float(np.mean(np.abs(e))),
        R2=float(1.0 - np.sum(e ** 2) / sst) if sst > 0 else float("nan"),
        PCC=float(np.corrcoef(y, p)[0, 1]),
        SCC=float(spearmanr(y, p).correlation) if spearmanr else float(pd.Series(y).corr(pd.Series(p), method="spearman")),
        TEST_MEAN_BASELINE_RMSE=float(np.sqrt(np.mean((y - y.mean()) ** 2))),
    )
    return out

met_rows, schema_rows = [], []
for c, m, b in VFILES:
    if "PRED" not in Path(m).name.upper():
        continue
    try:
        df = read_table(m, b)
    except Exception as e:
        schema_rows.append(dict(container=c, member=m, status=f"UNREADABLE:{e}"))
        continue
    if df is None:
        continue
    run = run_of(c, m)
    tc, pc = pick_cols(df)
    schema_rows.append(dict(container=c, member=m, run=run, n_rows=len(df), columns="|".join(map(str, df.columns)),
                            true_cols="|".join(map(str, tc)), pred_cols="|".join(map(str, pc))))
    if len(tc) != 1 or len(pc) != 1:
        met_rows.append(dict(run=run, file=m, status="AMBIGUOUS_COLUMNS"))
        continue
    y, p = df[tc[0]].to_numpy(), df[pc[0]].to_numpy()
    finite = np.isfinite(y).all() and np.isfinite(p).all()
    idc = [col for col in df.columns if any(t in str(col).lower() for t in ("pair", "impl", "index"))]
    dup = int(df[idc[0]].duplicated().sum()) if idc else None
    r = dict(run=run, file=m, status="COMPUTED", N=len(df), all_finite=bool(finite),
             id_col=idc[0] if idc else None, duplicate_ids=dup, **metrics(y, p))
    met_rows.append(r)

schema_df = pd.DataFrame(schema_rows)
schema_df.to_csv(OUT / "T5F1_PREDICTION_SCHEMAS.csv", index=False)
met_df = pd.DataFrame(met_rows)
if len(met_df):
    met_df.to_csv(OUT / "T5F1_RECALCULATED_METRICS_ALL_FILES.csv", index=False)
    pd.set_option("display.width", 250)
    print(met_df.drop(columns=["file"], errors="ignore").to_string(index=False))
else:
    print("    NO prediction files found")

# --------------------------------------------------------------------------------------------------
# 5. RUN-LEVEL EVIDENCE: best epoch, history argmin, test-evaluation count, overlap
# --------------------------------------------------------------------------------------------------
print("\n[5] RUN RECORDS, HISTORIES AND TEST GATES")

def find_keys(obj, pred, path=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if pred(str(k).lower()) and not isinstance(v, (dict, list)):
                hits.append((p, v))
            hits.extend(find_keys(v, pred, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            hits.extend(find_keys(v, pred, f"{path}[{i}]"))
    return hits

rec_rows = []
for c, m, b in VFILES:
    if not m.lower().endswith(".json"):
        continue
    try:
        obj = json.loads(b.decode("utf-8"))
    except Exception:
        continue
    run = run_of(c, m)
    for key, val in find_keys(obj, lambda k: k in ("best_epoch",) or k.endswith("best_epoch")):
        rec_rows.append(dict(run=run, file=Path(m).name, field=key, value=val))
    for key, val in find_keys(obj, lambda k: ("test" in k and ("count" in k or "attempt" in k))):
        rec_rows.append(dict(run=run, file=Path(m).name, field=key, value=val))
    for key, val in find_keys(obj, lambda k: "overlap" in k and "negative" in k or k in ("actual_overlap", "actual_overlapping_edges")):
        rec_rows.append(dict(run=run, file=Path(m).name, field=key, value=val))
    for key, val in find_keys(obj, lambda k: "split" in k and "sha" in k):
        rec_rows.append(dict(run=run, file=Path(m).name, field=key, value=val))
    for key, val in find_keys(obj, lambda k: k == "epochs_completed"):
        rec_rows.append(dict(run=run, file=Path(m).name, field=key, value=val))
rec_df = pd.DataFrame(rec_rows, columns=["run", "file", "field", "value"])
rec_df.to_csv(OUT / "T5F1_RUN_RECORD_FIELDS.csv", index=False)

hist_rows = []
for c, m, b in VFILES:
    if "HISTORY" not in Path(m).name.upper():
        continue
    try:
        h = read_table(m, b)
    except Exception:
        h = None
    if h is None:
        continue
    run = run_of(c, m)
    ec = [x for x in h.columns if str(x).lower() in ("epoch", "epochs")]
    vc = [x for x in h.columns if "val" in str(x).lower() and "rmse" in str(x).lower() and "best" not in str(x).lower()]
    if ec and vc:
        i = int(h[vc[0]].astype(float).idxmin())
        hist_rows.append(dict(run=run, file=Path(m).name, n_epochs=len(h),
                              argmin_val_epoch=int(h.loc[i, ec[0]]), min_val_rmse=float(h.loc[i, vc[0]])))
    else:
        hist_rows.append(dict(run=run, file=Path(m).name, n_epochs=len(h), argmin_val_epoch=None,
                              min_val_rmse=None, note="columns:" + "|".join(map(str, h.columns))))
hist_df = pd.DataFrame(hist_rows)
hist_df.to_csv(OUT / "T5F1_HISTORY_CHECK.csv", index=False)
print(hist_df.to_string(index=False) if len(hist_df) else "    No training-history files found")

split_shas = sorted({str(v) for v in rec_df.loc[rec_df.field.str.contains("split", case=False), "value"]
                     if HEX64.match(str(v).lower())}) if len(rec_df) else []
print("    Split SHA256 values recorded in JSONs:", split_shas if split_shas else "NONE FOUND")

# --------------------------------------------------------------------------------------------------
# 6. CONSOLIDATED TABLE + GATES
# --------------------------------------------------------------------------------------------------
print("\n[6] CONSOLIDATED HYPERGRAPHCDR TABLE (recalculated vs historical)")
gates, cons = {}, []
for run, h in HIST.items():
    sub = met_df[(met_df.get("run") == run) & (met_df.get("status") == "COMPUTED")] if len(met_df) else pd.DataFrame()
    row = dict(RUN=run)
    if len(sub) == 0:
        row["STATUS"] = "NO_PREDICTIONS_FOUND"
        gates[f"{run}_PREDICTIONS_FOUND"] = False
        cons.append(row)
        continue
    # if several prediction files exist for one run, they must agree exactly
    agree = len(sub[["RMSE", "MAE", "R2", "PCC", "SCC"]].round(9).drop_duplicates()) == 1
    s = sub.iloc[0]
    row.update(N=int(s.N), RMSE=s.RMSE, MAE=s.MAE, R2=s.R2, PCC=s.PCC, SCC=s.SCC,
               TEST_MEAN_RMSE=s.TEST_MEAN_BASELINE_RMSE, N_PRED_FILES=len(sub))
    gates[f"{run}_PREDICTIONS_FOUND"] = True
    gates[f"{run}_PRED_FILES_AGREE"] = bool(agree)
    gates[f"{run}_N_TEST_{h['N']}"] = int(s.N) == h["N"]
    gates[f"{run}_ALL_FINITE"] = bool(s.all_finite)
    gates[f"{run}_NO_DUPLICATE_IDS"] = (s.duplicate_ids == 0) if s.duplicate_ids is not None else True
    for k in ("RMSE", "MAE", "R2", "PCC", "SCC"):
        gates[f"{run}_{k}_MATCHES_HISTORY"] = abs(float(s[k]) - h[k]) <= HIST_TOL
    hr = hist_df[hist_df.run == run] if len(hist_df) else pd.DataFrame()
    if len(hr) and hr.argmin_val_epoch.notna().any():
        row["HISTORY_ARGMIN_EPOCH"] = int(hr.argmin_val_epoch.dropna().iloc[0])
        row["EPOCHS_IN_HISTORY"] = int(hr.n_epochs.iloc[0])
        gates[f"{run}_BEST_EPOCH_{h['BEST_EPOCH']}_FROM_HISTORY"] = row["HISTORY_ARGMIN_EPOCH"] == h["BEST_EPOCH"]
    else:
        row["HISTORY_ARGMIN_EPOCH"] = "NOT_RECORDED"
    cons.append(row)

cons_df = pd.DataFrame(cons)
cons_df.to_csv(OUT / "T5F1_CONSOLIDATED_HYPERGRAPHCDR_TABLE.csv", index=False)
print(cons_df.to_string(index=False))

gates["MASTER_ZIP_INTEGRITY"] = archive_report["master_zip_testzip"] in ("PASS", None)
gates["NESTED_ZIPS_INTEGRITY"] = all(r.get("testzip") == "PASS" for r in archive_report["nested"])
gates["NESTED_ZIP_COUNT_5"] = len(archive_report["nested"]) == 5
gates["NO_MANIFEST_MISMATCH"] = not (man_df["status"] == "MISMATCH").any() if len(man_df) else True
gates["SPLIT_SHA_CONSISTENT"] = (split_shas == [EXPECTED_SPLIT_SHA]) if split_shas else False
if archive_report["master_sha_match"] is not True:
    gates["MASTER_SHA256"] = archive_report["master_sha_match"] is True

print("\n[7] GATES")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]

report = dict(
    stage="STEP23D3-T5F-1", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    evidence_type="ARCHIVED_EVIDENCE_ONLY",
    not_verifiable_here=["model weights", "original frozen dataset", "fresh inference", "pinned repository execution"],
    archive=archive_report, gates=gates, failed_gates=failed,
    consolidated=cons_df.to_dict(orient="records"),
    negative_findings=["STRICT_R3 negative TEST R2 is retained and reported",
                       "degree-preserving negative hypergraph has ~96% positive-negative overlap"],
    training=dict(model_weights_inference=False, source_test_label_access=False, split_regenerated=False),
)
(OUT / "T5F1_INTEGRITY_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

print("\n" + "=" * 100)
print("OUTPUT FOLDER:", OUT)
for p in sorted(OUT.iterdir()):
    print("   ", p.name, f"{p.stat().st_size/1e3:.1f} KB")
print("MODEL TRAINING / INFERENCE: FALSE | SOURCE TEST LABELS READ: FALSE | SPLITS MODIFIED: FALSE")
print("STATUS:", "STEP23D3_T5F1_PASS" if not failed else "STEP23D3_T5F1_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: send this full output -> T5F-2 (consolidated ZIP + scientific integrity report)")
print("=" * 100)
