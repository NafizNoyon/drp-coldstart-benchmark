# ==================================================================================================
# NAFIZ — STEP23D3-T5F-2
# CONSOLIDATED HYPERGRAPHCDR AUDIT — PART 2: INTEGRITY REPORT + COMPACT CONSOLIDATED ZIP
#
# GPU      : OFF
# INTERNET : OFF
# REQUIRES : T5F-1 outputs in /kaggle/working/NAFIZ_T5F (same session)
#            + attached dataset nafiz-master-resume-handoff-2026-10-12
#
# NO training, NO inference, NO source TEST-label access, NO split change.
# Reads archived saved predictions only. Writes a NEW stage-specific ZIP (never overwrites).
# ==================================================================================================

import io, re, json, time, hashlib, zipfile, gzip
from pathlib import Path
import numpy as np
import pandas as pd

print("=" * 100)
print("NAFIZ — STEP23D3-T5F-2 | INTEGRITY REPORT + CONSOLIDATED RESEARCH ZIP")
print("=" * 100)

EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
EXPECTED_MASTER_SHA = "8e5a2a1b0bf37c813233ac2cac77c6109f74a5a60e1c2079417524ed9bd055f1"
INPUT_ROOT = Path("/kaggle/input")
T5F1 = Path("/kaggle/working/NAFIZ_T5F")
STAGE = Path("/kaggle/working/NAFIZ_T5F2_STAGING")
ZIP_BASE = "NAFIZ_STEP23D3_T5F_HYPERGRAPHCDR_CONSOLIDATED_AUDIT"
RUN_ORDER = ["STRICT_R1", "STRICT_R2", "STRICT_R3", "SCAFFOLD_R1", "CELL_R1"]
SPLIT_LABEL = {"STRICT_R1": "STRICT_DOUBLE_BLIND_R1 (seed 5101)", "STRICT_R2": "STRICT_DOUBLE_BLIND_R2 (seed 5102)",
               "STRICT_R3": "STRICT_DOUBLE_BLIND_R3 (seed 5103)", "SCAFFOLD_R1": "SCAFFOLD_DRUG_BLIND_R1 (seed 5101)",
               "CELL_R1": "CELL_BLIND_R1 (seed 5101)"}

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

# --------------------------------------------------------------------------------------------------
# 1. T5F-1 PREREQUISITES
# --------------------------------------------------------------------------------------------------
print("\n[1] T5F-1 PREREQUISITES")
need = ["T5F1_INTEGRITY_REPORT.json", "T5F1_CONSOLIDATED_HYPERGRAPHCDR_TABLE.csv", "T5F1_FILE_INVENTORY.csv",
        "T5F1_MANIFEST_CHECK.csv", "T5F1_PREDICTION_SCHEMAS.csv", "T5F1_HISTORY_CHECK.csv", "T5F1_RUN_RECORD_FIELDS.csv"]
missing = [n for n in need if not (T5F1 / n).exists()]
if missing:
    raise FileNotFoundError("Run T5F-1 first in this session. Missing: " + ", ".join(missing))
t1 = json.loads((T5F1 / "T5F1_INTEGRITY_REPORT.json").read_text())
cons = pd.read_csv(T5F1 / "T5F1_CONSOLIDATED_HYPERGRAPHCDR_TABLE.csv")
inv = pd.read_csv(T5F1 / "T5F1_FILE_INVENTORY.csv")
man = pd.read_csv(T5F1 / "T5F1_MANIFEST_CHECK.csv")
schemas = pd.read_csv(T5F1 / "T5F1_PREDICTION_SCHEMAS.csv")
recs = pd.read_csv(T5F1 / "T5F1_RUN_RECORD_FIELDS.csv")
print("    T5F-1 failed gates:", t1["failed_gates"])

# Classify T5F-1 failures: only Kaggle auto-extraction artefacts are acceptable
EXTRACTION_ARTEFACTS = {"NESTED_ZIP_COUNT_5", "MASTER_SHA256"}
scientific_fail = [g for g in t1["failed_gates"] if g not in EXTRACTION_ARTEFACTS]
mode = t1["archive"]["master_mode"]
if scientific_fail:
    raise RuntimeError("Scientific T5F-1 gates failed; stop and review: " + ", ".join(scientific_fail))
if mode != "EXTRACTED_FOLDER" and set(t1["failed_gates"]) & EXTRACTION_ARTEFACTS:
    raise RuntimeError("Archive gates failed although the master ZIP was read directly; stop and review.")
print("    Scientific gates: ALL PASS")
print(f"    Archive mode: {mode} -> master SHA256 and nested-ZIP checks are NOT APPLICABLE on Kaggle")

# --------------------------------------------------------------------------------------------------
# 2. LOCATE EXTRACTED MASTER FOLDER + RUN FOLDERS (replaces nested-ZIP count)
# --------------------------------------------------------------------------------------------------
print("\n[2] EXTRACTED RUN FOLDERS")
MASTER_DIR = Path(t1["archive"]["master_path"])
assert MASTER_DIR.exists(), f"Master folder not found: {MASTER_DIR}"
inv["top"] = inv["member"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[0]
top_by_run = inv[inv.run != "UNASSIGNED"].groupby("run")["top"].agg(lambda s: sorted(set(s)))
for r in RUN_ORDER:
    print(f"    {r}: {top_by_run.get(r, [])}")
runs_with_files = [r for r in RUN_ORDER if r in top_by_run.index]
gate_run_folders_5 = len(runs_with_files) == 5
print("    Runs with archived evidence:", len(runs_with_files), "/ 5")

# --------------------------------------------------------------------------------------------------
# 3. MANIFEST ENTRIES NOT FOUND (expected: nested ZIP names after Kaggle extraction)
# --------------------------------------------------------------------------------------------------
print("\n[3] MANIFEST ENTRIES WITHOUT A FILE")
nf = man[man.status == "LISTED_FILE_NOT_IN_ARCHIVE"].copy()
nf["is_zip_entry"] = nf["listed"].astype(str).str.lower().str.endswith(".zip")
print(nf[["manifest", "listed", "is_zip_entry"]].to_string(index=False) if len(nf) else "    none")
nonzip_missing = nf[~nf.is_zip_entry]
gate_missing_explained = len(nonzip_missing) == 0
print("    Missing entries that are NOT nested ZIP names:", len(nonzip_missing))
print("    Manifest MATCH count:", int((man.status == "MATCH").sum()), "| MISMATCH:", int((man.status == "MISMATCH").sum()))

# --------------------------------------------------------------------------------------------------
# 4. COMBINED TEST PREDICTIONS (archived, read-only) + RECOMPUTE ONCE MORE
# --------------------------------------------------------------------------------------------------
print("\n[4] COMBINED ARCHIVED TEST PREDICTIONS")
def read_table(p):
    s = p.name.lower()
    if s.endswith(".parquet"):
        return pd.read_parquet(p)
    if s.endswith(".csv.gz"):
        return pd.read_csv(p, compression="gzip")
    if s.endswith(".csv"):
        return pd.read_csv(p)
    return None

frames = []
for _, s in schemas.dropna(subset=["true_cols", "pred_cols"]).iterrows():
    if s["run"] not in RUN_ORDER or "|" in str(s["true_cols"]) or "|" in str(s["pred_cols"]):
        continue
    p = MASTER_DIR / s["member"]
    df = read_table(p)
    keep_id = [c for c in df.columns if any(t in str(c).upper() for t in ("PAIR", "IMPL", "DRUG", "PARENT", "INCHI", "CELL", "CVCL", "MODEL"))
               and c not in (s["true_cols"], s["pred_cols"])]
    out = df[keep_id].copy()
    out.insert(0, "RUN", s["run"])
    out["Y_TRUE_LN_IC50"] = df[s["true_cols"]].astype(float).values
    out["Y_PRED_LN_IC50"] = df[s["pred_cols"]].astype(float).values
    frames.append(out)
    print(f"    {s['run']}: {len(out)} rows | id columns kept: {keep_id}")
allpred = pd.concat(frames, ignore_index=True)
allpred["RUN"] = pd.Categorical(allpred["RUN"], RUN_ORDER, ordered=True)
allpred = allpred.sort_values(["RUN"] + [c for c in allpred.columns if "IMPL" in c.upper() or "PAIR" in c.upper()][:1]).reset_index(drop=True)

def m(y, p):
    e = p - y
    return dict(RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)),
                R2=1 - np.sum(e**2) / np.sum((y - y.mean())**2), PCC=np.corrcoef(y, p)[0, 1],
                SCC=pd.Series(y).corr(pd.Series(p), method="spearman"))
chk = []
for r in RUN_ORDER:
    sub = allpred[allpred.RUN == r]
    mm = m(sub.Y_TRUE_LN_IC50.values, sub.Y_PRED_LN_IC50.values)
    ref = cons.set_index("RUN").loc[r]
    chk.append(all(abs(mm[k] - float(ref[k])) < 1e-9 for k in mm))
gate_combined_exact = all(chk) and len(allpred) == int(cons["N"].sum())
print("    Combined rows:", len(allpred), "| expected:", int(cons["N"].sum()))
print("    Metrics from combined file == T5F-1:", gate_combined_exact)

# --------------------------------------------------------------------------------------------------
# 5. TRAINING HISTORIES + NEGATIVE-HYPERGRAPH OVERLAP EVIDENCE
# --------------------------------------------------------------------------------------------------
print("\n[5] HISTORIES AND OVERLAP EVIDENCE")
hfr = []
for _, row in inv[inv.member.astype(str).str.upper().str.contains("HISTORY")].iterrows():
    if row.run not in RUN_ORDER:
        continue
    h = read_table(MASTER_DIR / row.member)
    if h is not None:
        h = h.copy(); h.insert(0, "RUN", row.run); hfr.append(h)
hist_all = pd.concat(hfr, ignore_index=True) if hfr else pd.DataFrame()
print("    History rows:", len(hist_all))

ov = []
for _, row in inv[inv.member.astype(str).str.lower().str.endswith(".json")].iterrows():
    try:
        obj = json.loads((MASTER_DIR / row.member).read_text(encoding="utf-8"))
    except Exception:
        continue
    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else k
                if "overlap" in str(k).lower() and isinstance(v, (int, float)) and not isinstance(v, bool):
                    ov.append(dict(run=row.run, file=Path(row.member).name, field=p, value=v))
                walk(v, p)
        elif isinstance(o, list):
            for i, v in enumerate(o[:50]):
                walk(v, f"{path}[{i}]")
    walk(obj)
ov_df = pd.DataFrame(ov, columns=["run", "file", "field", "value"]).drop_duplicates(subset=["run", "field", "value"])
print(ov_df.to_string(index=False) if len(ov_df) else "    No numeric overlap fields found in JSON records")

# --------------------------------------------------------------------------------------------------
# 6. SCIENTIFIC INTEGRITY REPORT (machine-readable)
# --------------------------------------------------------------------------------------------------
print("\n[6] SCIENTIFIC INTEGRITY REPORT")
cons_i = cons.set_index("RUN")
table = []
for r in RUN_ORDER:
    c = cons_i.loc[r]
    table.append(dict(MODEL="HypergraphCDR_ADAPTED", RUN=r, SPLIT=SPLIT_LABEL[r], N_TEST=int(c.N),
                      BEST_EPOCH=int(c.HISTORY_ARGMIN_EPOCH), EPOCHS_RUN=int(c.EPOCHS_IN_HISTORY),
                      HIT_30_EPOCH_CAP=int(c.EPOCHS_IN_HISTORY) == 30,
                      RMSE=round(float(c.RMSE), 6), MAE=round(float(c.MAE), 6), R2=round(float(c.R2), 6),
                      PCC=round(float(c.PCC), 6), SCC=round(float(c.SCC), 6),
                      DIAGNOSTIC_TEST_MEAN_RMSE=round(float(c.TEST_MEAN_RMSE), 6)))
final_table = pd.DataFrame(table)
print(final_table.to_string(index=False))

gates = {
    "SCIENTIFIC_T5F1_GATES_ALL_PASS": not scientific_fail,
    "FIVE_RUNS_WITH_ARCHIVED_EVIDENCE": gate_run_folders_5,
    "SPLIT_SHA_CONSISTENT": "SPLIT_SHA_CONSISTENT" not in t1["failed_gates"],
    "NO_MANIFEST_MISMATCH": int((man.status == "MISMATCH").sum()) == 0,
    "MISSING_MANIFEST_ENTRIES_ARE_NESTED_ZIP_NAMES_ONLY": gate_missing_explained,
    "COMBINED_PREDICTIONS_REPRODUCE_METRICS_EXACTLY": bool(gate_combined_exact),
}
not_applicable = {
    "MASTER_ZIP_SHA256": "Kaggle auto-extracted the upload. Verify on the PC: certutil -hashfile NAFIZ_2026_10_12_MASTER_RESUME_HANDOFF.zip SHA256 (Windows) or sha256sum (Linux/macOS). Expected " + EXPECTED_MASTER_SHA,
    "NESTED_ZIP_COUNT_AND_TESTZIP": "Nested ZIPs were extracted by Kaggle. Replaced by per-file SHA256 manifest verification and five-run folder check.",
}
limitations = [
    "STRICT_R3 TEST R2 = -1.257325 (negative). Retained, not excluded, not optimised against.",
    "STRICT_R3: model RMSE 2.813 exceeds the RMSE of predicting the test mean (1.873). The test-mean value is a retrospective diagnostic, not a valid baseline. The valid comparator is the TRAIN-fitted GLOBAL_MEAN from STEP23B2 (RMSE 1.876).",
    "STRICT_R1 (best epoch 27 of 30) and SCAFFOLD_R1 (best epoch 25 of 30) reached the frozen 30-epoch cap without early stopping. Possible under-training under the frozen budget.",
    "STRICT_R2 best validation epoch = 1. The model did not improve validation RMSE after the first epoch.",
    "Degree-preserving negative hypergraph overlaps the positive hypergraph by about 96% because the drug-cell matrix is dense. The contrastive term is therefore weakly informative.",
    "Only 5 runs (3 strict replicates, 1 scaffold, 1 cell) under the resource-constrained amendment. Limited replication, no broad statistical certainty.",
    "Model weights are not in this archive and have no verified persistent backup.",
    "Different split types are different generalisation problems and must not be pooled.",
]
report = dict(
    stage="STEP23D3-T5F", model="HypergraphCDR_ADAPTED", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    evidence_scope="ARCHIVED_EVIDENCE_ONLY (no weights, no inference, no source TEST labels)",
    frozen_split_sha256=EXPECTED_SPLIT_SHA, gates=gates, not_applicable_on_kaggle=not_applicable,
    manifest_summary=man.status.value_counts().to_dict(),
    manifest_entries_without_file=nf[["manifest", "listed"]].to_dict(orient="records"),
    negative_overlap_records=ov_df.to_dict(orient="records"),
    results=final_table.to_dict(orient="records"), limitations=limitations,
    deep_benchmark_status={"GCNPath_ADAPTED": "5/5", "DeepFusionCDR_ADAPTED": "5/5", "HypergraphCDR_ADAPTED": "5/5 audited (T5F)", "PPG_DRN": "0/5"},
)
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
for k in not_applicable:
    print(f"    N/A  | {k}")
failed = [k for k, v in gates.items() if not v]

# --------------------------------------------------------------------------------------------------
# 7. STAGE FILES + START_HERE + RESUME_STATE + MANIFEST
# --------------------------------------------------------------------------------------------------
print("\n[7] BUILDING COMPACT ZIP")
STAGE.mkdir(parents=True, exist_ok=True)
for p in STAGE.iterdir():
    if p.is_file():
        p.unlink()
final_table.to_csv(STAGE / "T5F_HYPERGRAPHCDR_RESULTS_TABLE.csv", index=False)
with gzip.open(STAGE / "T5F_HYPERGRAPHCDR_ALL_TEST_PREDICTIONS.csv.gz", "wt", encoding="utf-8") as f:
    allpred.to_csv(f, index=False)
if len(hist_all):
    hist_all.to_csv(STAGE / "T5F_HYPERGRAPHCDR_TRAINING_HISTORIES.csv", index=False)
ov_df.to_csv(STAGE / "T5F_NEGATIVE_HYPERGRAPH_OVERLAP_RECORDS.csv", index=False)
(STAGE / "T5F_SCIENTIFIC_INTEGRITY_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
for n in need:
    (STAGE / n).write_bytes((T5F1 / n).read_bytes())

resume = dict(
    project="NAFIZ cancer drug-response prediction", last_completed_stage="STEP23D3-T5F",
    deep_runs_completed="15/20", hypergraphcdr="5/5 audited and consolidated",
    next_stage="PPG_DRN-0: implementation-spec reconciliation (proposed model, STEP22A contract SHA 39bf503c...)",
    open_decision="PPG_DRN training budget: STEP22A spec (AdamW 1e-3, 200 epochs, patience 20, 4-config validation search) vs matched baseline budget (Adam 1e-4, 30 epochs, patience 6).",
    pending_experiments=["E06 PPG_DRN 5 runs", "E07 six ablations", "E08 missing-modality", "E09 ChEMBL33 external",
                         "E10 explanation faithfulness/stability", "E11 CI + paired statistics"],
    frozen_split_sha256=EXPECTED_SPLIT_SHA,
)
(STAGE / "RESUME_STATE.json").write_text(json.dumps(resume, indent=2), encoding="utf-8")
(STAGE / "START_HERE.md").write_text(
    "# STEP23D3-T5F — HypergraphCDR consolidated audit\n\n"
    "Status: " + ("PASS" if not failed else "REVIEW REQUIRED: " + ", ".join(failed)) + "\n\n"
    "Evidence: archived predictions only. No weights, no inference, no source TEST labels.\n\n"
    "Files:\n- T5F_HYPERGRAPHCDR_RESULTS_TABLE.csv: final five-run table\n"
    "- T5F_HYPERGRAPHCDR_ALL_TEST_PREDICTIONS.csv.gz: all saved TEST predictions (for paired statistics later)\n"
    "- T5F_HYPERGRAPHCDR_TRAINING_HISTORIES.csv\n- T5F_NEGATIVE_HYPERGRAPH_OVERLAP_RECORDS.csv\n"
    "- T5F_SCIENTIFIC_INTEGRITY_REPORT.json: gates, N/A items, limitations\n- T5F1_*: raw part-1 outputs\n\n"
    "Master ZIP SHA256 must be verified on the PC (see report, not_applicable_on_kaggle).\n\n"
    "Next: PPG_DRN-0 (proposed model, implement from STEP22A spec). See RESUME_STATE.json.\n", encoding="utf-8")

manifest = {p.name: dict(sha256=sha256_bytes(p.read_bytes()), bytes=p.stat().st_size)
            for p in sorted(STAGE.iterdir()) if p.is_file()}
(STAGE / "SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

zp = Path(f"/kaggle/working/{ZIP_BASE}.zip")
if zp.exists():
    zp = Path(f"/kaggle/working/{ZIP_BASE}_{time.strftime('%Y%m%dT%H%M%S')}.zip")   # never overwrite
with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(STAGE.iterdir()):
        z.write(p, arcname=p.name)

# --------------------------------------------------------------------------------------------------
# 8. VERIFY ZIP
# --------------------------------------------------------------------------------------------------
with zipfile.ZipFile(zp) as z:
    bad = z.testzip()
    man_in = json.loads(z.read("SHA256_MANIFEST.json"))
    re_ok = all(sha256_bytes(z.read(n)) == v["sha256"] for n, v in man_in.items())
    names = z.namelist()
size_mb = zp.stat().st_size / 2**20
zip_gates = {"ZIP_TESTZIP": bad is None, "ZIP_MANIFEST_REVERIFIED": re_ok, "ZIP_UNDER_5_MIB": size_mb < 5,
             "NO_MODEL_WEIGHTS_IN_ZIP": not any(n.lower().endswith((".pt", ".pth", ".ckpt", ".bin")) for n in names)}
for k, v in zip_gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed += [k for k, v in zip_gates.items() if not v]

print("\n" + "=" * 100)
print("ZIP:", zp)
print(f"ZIP SIZE: {size_mb:.3f} MiB")
print("ZIP SHA256:", hashlib.sha256(zp.read_bytes()).hexdigest())
print("FILES:", len(names))
print("MODEL TRAINING / INFERENCE: FALSE | SOURCE TEST LABELS READ: FALSE | SPLITS MODIFIED: FALSE")
print("STATUS:", "STEP23D3_T5F_PASS" if not failed else "STEP23D3_T5F_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: download the ZIP -> put in 03_BASELINES/HypergraphCDR_ADAPTED -> PPG_DRN-0")
print("=" * 100)
