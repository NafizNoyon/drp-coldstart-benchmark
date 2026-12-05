# ==================================================================================================
# NAFIZ — E09-0
# CHEMBL33 EXTERNAL TEST: (A) PRE-REGISTERED EVALUATION PROTOCOL (written BEFORE any external label
# value is read)  (B) LOCKED-ARTIFACT DISCOVERY + SCHEMA/IDENTITY READINESS AUDIT
#
# GPU      : OFF
# INTERNET : OFF
# ATTACH   : nafiz-step23d1-gcnpath-full-resume, nafiz-ppg-drn-artifacts,
#            + the Kaggle dataset(s) that contain the STEP20 external freeze outputs
#              (files named 20A5C2B_*, 20A5D2_*, 20A5D3_*, 20A5E2D_*, 20A5F1_*)
#
# External LN_IC50 values are NOT read. Only parquet schemas and identity columns are inspected.
# ==================================================================================================

import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

print("=" * 100)
print("NAFIZ — E09-0 | EXTERNAL PROTOCOL FREEZE + LOCKED ARTIFACT READINESS (no external labels read)")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_E09")
OUT = ROOT / "E09_0"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
gates, notes = {}, {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def find(name):
    hits = sorted(INPUT.rglob(name))
    shas = {}
    for h in hits:
        shas.setdefault(sha256_file(h), h)
    return hits, shas

print("\n[0] ATTACHED DATASETS")
for d in sorted({p.parts[:6] for p in INPUT.rglob("*") if len(p.parts) >= 6}):
    print("    ", "/".join(d))

# --------------------------------------------------------------------------------------------------
# A. FINAL EPOCH BUDGET FROM SOURCE RUNS (validation-only information) + PROTOCOL
# --------------------------------------------------------------------------------------------------
print("\n[A] PRE-REGISTERED E09 PROTOCOL")
best_epochs = {}
for c in sorted(INPUT.rglob("RUN_COMPLETE.json")) + sorted(Path("/kaggle/working").rglob("RUN_COMPLETE.json")):
    j = json.loads(c.read_text())
    if j.get("stage") == "PPG_DRN-3":
        best_epochs[j["run"]] = j["best_epoch"]
gates["PPG_DRN_5_SOURCE_RUNS_FOUND"] = len(best_epochs) == 5
FINAL_EPOCHS = int(np.median(list(best_epochs.values()))) if best_epochs else None
print("    PPG_DRN source best epochs:", best_epochs, "-> median =", FINAL_EPOCHS)

protocol = {
    "protocol_id": "E09_CHEMBL33_EXTERNAL_PROTOCOL_V1",
    "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "declared_before_external_label_access": True,
    "external_label_values_read_at_declaration": False,
    "cohort_primary": "20A5C2B_PRIMARY_EXTERNAL_LABELS_LOCKED (strongest-unseen: no source connectivity-block overlap)",
    "cohort_sensitivity": "20A5C2B_SECONDARY_EXACT_ONLY_LABELS_LOCKED (reported as sensitivity only)",
    "setting": "unseen drugs (110k ChEMBL33 parents) x seen cell lines (subset of the 713 source cells)",
    "drug_graph_policy": "STEP20A5D3 frozen policy; same 26-d atom + 12-d bond featuriser as PPG_DRN-1; disconnected multi-fragment graphs kept",
    "external_prior": "STEP20A5E2D frozen response-disjoint direct parent->gene->pathway prior; parents without prior get availability 0",
    "models": {
        "PPG_DRN_FULL": {
            "training_data": "all 135,106 source pairs (no validation hold-out)",
            "preprocessing": "per-pathway scalers fitted on all 713 source cells (source-only)",
            "budget": "Amendment 01 optimiser (Adam 1e-4, wd 1e-5, batch 256, clip 5, modality dropout 0.30)",
            "epochs": "fixed = median of the five PPG_DRN-3 source best epochs",
            "epochs_value": FINAL_EPOCHS,
            "seeds": [5101, 5102, 5103],
            "primary_prediction": "mean of the three seed models (pre-declared); single-seed results also reported",
            "model_source_sha256": MODEL_SHA, "data_module_sha256": DATA_SHA, "amendment_sha256": AMEND_SHA,
        },
        "GLOBAL_MEAN": "mean source LN_IC50",
        "CELL_MEAN": "per-cell mean over all source pairs (every external cell is a source cell)",
        "RIDGE": "STEP23B recipe: Morgan r=2 1024 bits with chirality + PCA48 of expression z, damaging, CNV z fitted on all 713 cells + CNV observed flag + mean CNV fraction (1,170 features); StandardScaler fitted on source; alpha 0.1 (frozen in STEP23B1)",
        "XGBOOST": "same features; frozen STEP23B parameters (n_estimators 250, lr 0.05, max_depth 6, min_child_weight 1, subsample 0.8, colsample_bytree 0.8, lambda 1, alpha 0, hist, random_state 1001)",
        "DEEP_BASELINES": "GCNPath, DeepFusionCDR, HypergraphCDR: optional, only if GPU allows, same all-source retraining with epochs = median of their own five source best epochs; reported separately and never used to change PPG_DRN",
    },
    "evaluation_order": [
        "1. train all final models on source data only",
        "2. predict every external pair, save predictions, write EXTERNAL_PREDICTION_LOCK.json with file SHA256",
        "3. only then read external LN_IC50 values (once) and compute metrics",
    ],
    "metrics_primary": ["pooled RMSE", "pooled Spearman (SCC)"],
    "metrics_secondary": ["MAE", "R2", "PCC", "per-drug SCC across cells (drugs with >=10 cells, median)",
                          "per-cell SCC across drugs (cells with >=10 drugs, median)",
                          "subgroups: drugs with vs without external prior; measurements per pair (1 vs >1)"],
    "calibration_note": "ChEMBL IC50s come from many laboratories and assay formats; absolute offsets vs GDSC are expected, so rank-based metrics are co-primary",
    "uncertainty": "two-way cluster bootstrap over drugs and cells in E11",
    "forbidden": ["any use of external labels for training, tuning, epoch choice, model choice or seed choice",
                  "repeating the external evaluation after seeing results"],
}
payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
protocol["protocol_sha256"] = hashlib.sha256(payload).hexdigest()
ppath = OUT / "E09_EXTERNAL_PROTOCOL_V1.json"
if ppath.exists():
    protocol = json.loads(ppath.read_text()); print("    Existing protocol kept (never overwritten)")
else:
    ppath.write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
print("    Protocol SHA256:", protocol["protocol_sha256"])
print(f"    PPG_DRN final: all source pairs | {FINAL_EPOCHS} epochs | seeds 5101/5102/5103 | 3-seed mean = primary")

# --------------------------------------------------------------------------------------------------
# B. LOCKED EXTERNAL ARTIFACT DISCOVERY
# --------------------------------------------------------------------------------------------------
print("\n[B] LOCKED EXTERNAL ARTIFACTS")
WANT = {
    "LABELS_PRIMARY": "20A5C2B_PRIMARY_EXTERNAL_LABELS_LOCKED.parquet",
    "LABELS_SECONDARY": "20A5C2B_SECONDARY_EXACT_ONLY_LABELS_LOCKED.parquet",
    "GRAPH_AUDIT": "20A5D2_PARENT_GRAPH_READINESS_AUDIT.parquet",
    "GRAPH_POLICY": "20A5D3_FROZEN_PARENT_GRAPH_POLICY.parquet",
    "PRIOR_TRIPLETS": "20A5E2D_FROZEN_EXTERNAL_DIRECT_PARENT_GENE_PATHWAY.parquet",
    "PRIOR_AVAIL": "20A5E2D_FROZEN_EXTERNAL_BIOLOGICAL_PRIOR_AVAILABILITY.parquet",
    "HASH_REGISTRY": "20A5F1_AUTHORITATIVE_HASH_REGISTRY.csv",
    "CONTRACT": "20A5F1_FINAL_EXTERNAL_ASSAY_CONTRACT.json",
}
P = {}
for k, n in WANT.items():
    hits, shas = find(n)
    ok = len(shas) == 1
    gates[f"FILE_{k}"] = ok
    if ok:
        P[k] = next(iter(shas.values()))
    print(f"    {'OK' if ok else ('MISSING' if not hits else 'CONFLICT')} {k:<16} {n} | copies {len(hits)} distinct {len(shas)}")
missing = [k for k in WANT if k not in P]
if missing:
    print("\n    -> attach the dataset(s) containing:", [WANT[k] for k in missing])

# hash registry check
if "HASH_REGISTRY" in P:
    reg = pd.read_csv(P["HASH_REGISTRY"])
    print("\n    Hash registry columns:", list(reg.columns))
    shacol = [c for c in reg.columns if "SHA" in c.upper()]
    namecol = [c for c in reg.columns if any(t in c.upper() for t in ("FILE", "NAME", "PATH", "ARTIFACT"))]
    chk = []
    if shacol and namecol:
        for _, r in reg.iterrows():
            nm = Path(str(r[namecol[0]])).name
            for k, pth in P.items():
                if pth.name == nm:
                    chk.append(dict(FILE=nm, MATCH=sha256_file(pth) == str(r[shacol[0]]).lower()))
    chk = pd.DataFrame(chk)
    print(chk.to_string(index=False) if len(chk) else "    (no registry row matched the discovered file names)")
    gates["REGISTRY_HASHES_MATCH"] = bool(len(chk) and chk.MATCH.all())

# schemas only for label tables; identity columns only
src_pairs = sorted(INPUT.rglob("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"))[0]
src = pd.read_parquet(src_pairs, columns=["STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID"])
src_parents = set(src.STRICT_PARENT_INCHIKEY.str.upper()); src_cells = set(src.CANONICAL_CELL_ID.astype(str))
src_conn = {k.split("-")[0] for k in src_parents}
for k in ("LABELS_PRIMARY", "LABELS_SECONDARY"):
    if k not in P:
        continue
    sch = pq.read_schema(P[k]); nrow = pq.ParquetFile(P[k]).metadata.num_rows
    print(f"\n    {k}: rows {nrow:,} | columns {sch.names}")
    idc = [c for c in sch.names if "INCHIKEY" in c.upper() or "CVCL" in c.upper() or c.upper() in ("CANONICAL_CELL_ID",)]
    ids = pd.read_parquet(P[k], columns=idc)
    pcol = next((c for c in idc if "INCHIKEY" in c.upper()), None)
    ccol = next((c for c in idc if "CVCL" in c.upper() or c.upper() == "CANONICAL_CELL_ID"), None)
    if pcol and ccol:
        ext_p = set(ids[pcol].astype(str).str.upper()); ext_c = set(ids[ccol].astype(str))
        notes[k] = dict(rows=nrow, parents=len(ext_p), cells=len(ext_c), parent_col=pcol, cell_col=ccol,
                        label_like_columns=[c for c in sch.names if any(t in c.upper() for t in ("IC50", "LN_", "LABEL", "RESPONSE", "VALUE"))])
        gates[f"{k}_CELLS_SUBSET_OF_713"] = ext_c <= src_cells
        gates[f"{k}_NO_EXACT_SOURCE_PARENT"] = len(ext_p & src_parents) == 0
        conn_ov = len({p.split("-")[0] for p in ext_p} & src_conn)
        if k == "LABELS_PRIMARY":
            gates["PRIMARY_NO_SOURCE_CONNECTIVITY_OVERLAP"] = conn_ov == 0
        print(f"    parents {len(ext_p):,} | cells {len(ext_c)} (all in 713: {ext_c <= src_cells}) | exact source overlap "
              f"{len(ext_p & src_parents)} | connectivity overlap {conn_ov}")
        print("    label-like columns (NOT read):", notes[k]["label_like_columns"])
        dup = int(ids.duplicated([pcol, ccol]).sum())
        gates[f"{k}_UNIQUE_PAIRS"] = dup == 0

for k in ("GRAPH_AUDIT", "GRAPH_POLICY", "PRIOR_TRIPLETS", "PRIOR_AVAIL"):
    if k in P:
        sch = pq.read_schema(P[k]); nrow = pq.ParquetFile(P[k]).metadata.num_rows
        print(f"\n    {k}: rows {nrow:,} | columns {sch.names}")
        notes[f"{k}_columns"] = sch.names; notes[f"{k}_rows"] = nrow
if "GRAPH_AUDIT" in P:
    sch = pq.read_schema(P["GRAPH_AUDIT"]).names
    gates["GRAPH_AUDIT_HAS_SMILES"] = any("SMILES" in c.upper() for c in sch)
if "PRIOR_TRIPLETS" in P:
    sch = pq.read_schema(P["PRIOR_TRIPLETS"]).names
    gates["PRIOR_HAS_PATHWAY_ID"] = any("REACTOME" in c.upper() or "PATHWAY" in c.upper() for c in sch)

# --------------------------------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------------------------------
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
(OUT / "E09_0_READINESS_REPORT.json").write_text(json.dumps(dict(
    stage="E09-0", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    protocol_sha256=protocol["protocol_sha256"], files={k: str(v) for k, v in P.items()},
    file_sha256={k: sha256_file(v) for k, v in P.items()}, gates=gates, failed=failed, notes=notes,
    external_label_values_read=False), indent=2, default=str), encoding="utf-8")
print("\n" + "=" * 100)
print("PROTOCOL:", ppath)
print("EXTERNAL LABEL VALUES READ: FALSE | TRAINING: FALSE")
print("STATUS:", "E09_0_PASS" if not failed else "E09_0_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: download /kaggle/working/NAFIZ_E09/E09_0 (protocol) -> E09-1 final source training")
print("=" * 100)
