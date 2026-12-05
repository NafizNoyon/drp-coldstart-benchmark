# ==================================================================================================
# NAFIZ — PPG_DRN-3A
# INDEPENDENT AUDIT OF THE FIVE PPG_DRN RUNS (saved evidence only)
#
# GPU      : OFF
# INTERNET : OFF
# INPUT    : /kaggle/working/NAFIZ_PPG_DRN/PPG3_RUNS (same session)  OR  the five downloaded
#            NAFIZ_PPG_DRN_<RUN>.zip files attached as a Kaggle dataset (auto-extracted is fine)
#            + nafiz-step23d1-gcnpath-full-resume (frozen pair interface, for TEST identity check)
#
# NO training, NO model inference, NO new TEST evaluation. TEST labels are NOT re-read:
# metrics are recomputed only from the saved TEST_PREDICTIONS.csv files.
# ==================================================================================================

import json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

print("=" * 100)
print("NAFIZ — PPG_DRN-3A | INDEPENDENT AUDIT (saved evidence only)")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
OUT = ROOT / "PPG3A_AUDIT"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
PLAN = {"STRICT_DOUBLE_BLIND_R1": (5101, (86464, 1345, 1357, 45940)),
        "STRICT_DOUBLE_BLIND_R2": (5102, (86474, 1351, 1344, 45937)),
        "STRICT_DOUBLE_BLIND_R3": (5103, (86464, 1350, 1374, 45918)),
        "SCAFFOLD_DRUG_BLIND_R1": (5101, (108085, 13511, 13510, 0)),
        "CELL_BLIND_R1":          (5101, (108085, 13511, 13510, 0))}
PATTERNS = ("FULL", "NO_CNV", "NO_DAMAGING", "EXPRESSION_ONLY")
BUDGET = dict(optimizer="Adam", lr=1e-4, weight_decay=1e-5, batch_size=256, max_epochs=30, patience=6,
              grad_clip=5.0, loss="MSE", modality_dropout_p=0.30, variant="FULL")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    return dict(RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                R2=float(1 - np.sum(e**2) / np.sum((y - y.mean())**2)), PCC=float(np.corrcoef(y, p)[0, 1]),
                SCC=float(pd.Series(y).corr(pd.Series(p), method="spearman")), N=int(len(y)))

def find_run_dir(run):
    for base in (ROOT / "PPG3_RUNS", INPUT):
        for c in sorted(base.rglob("RUN_COMPLETE.json")) if base.exists() else []:
            if c.parent.name == run:
                return c.parent
    return None

pairs_path = sorted(INPUT.rglob("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"))[0]
split_cols = ([f"SCAFFOLD_DRUG_BLIND_R{r}" for r in range(1, 6)] + [f"CELL_BLIND_R{r}" for r in range(1, 6)]
              + [f"STRICT_DOUBLE_BLIND_R{r}" for r in range(1, 6)])
sp = pd.read_parquet(pairs_path, columns=["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", *split_cols])
sp = sp.sort_values("IMPLEMENTATION_PAIR_INDEX", kind="mergesort").reset_index(drop=True)
split_sha = hashlib.sha256(sp[["IMPLEMENTATION_PAIR_INDEX", *split_cols]].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
print("\n[0] Frozen split SHA exact:", split_sha == EXPECTED_SPLIT_SHA, "(identities only; LN_IC50 not read)")

gates = {"FROZEN_SPLIT_SHA_EXACT": split_sha == EXPECTED_SPLIT_SHA}
rows, e08_rows, hist_all, pred_all = [], [], [], []
for run, (seed, exp) in PLAN.items():
    print("\n" + "-" * 100); print("AUDIT", run)
    rd = find_run_dir(run)
    if rd is None:
        print("    RUN FOLDER NOT FOUND"); gates[f"{run}_FOUND"] = False; continue
    gates[f"{run}_FOUND"] = True
    rc = json.loads((rd / "RUN_COMPLETE.json").read_text())
    lock = json.loads((rd / "TEST_LOCK.json").read_text())
    hist = pd.read_csv(rd / "TRAINING_HISTORY.csv")
    pred = pd.read_csv(rd / "TEST_PREDICTIONS.csv")
    ck = rd / "BEST_CHECKPOINT.pt"
    g = {}
    # code / protocol identity
    g["CODE_AND_PROTOCOL_SHAS"] = (rc["model_source_sha256"], rc["data_module_sha256"], rc["amendment_sha256"],
                                   rc["frozen_split_sha256"]) == (MODEL_SHA, DATA_SHA, AMEND_SHA, EXPECTED_SPLIT_SHA)
    g["BUDGET_EXACT"] = rc["budget"] == BUDGET
    g["SEED_EXACT"] = rc["seed"] == seed == lock["seed"]
    # file integrity vs SHA list written at completion
    g["FILE_SHAS_MATCH_COMPLETION_RECORD"] = all((rd / n).exists() and sha256_file(rd / n) == s for n, s in rc["files"].items())
    g["CHECKPOINT_SHA_MATCHES_LOCK"] = ck.exists() and sha256_file(ck) == lock["best_checkpoint_sha256"] == rc["best_checkpoint_sha256"]
    g["SINGLE_ATTEMPT"] = len(list(rd.glob("ATTEMPT_*.json"))) == 1
    # lock written before completion; validation-only selection
    g["LOCK_FLAG_TRUE"] = lock["best_checkpoint_locked"] is True and lock["selection"] == "validation RMSE only"
    g["LOCK_BEFORE_COMPLETION"] = (rd / "TEST_LOCK.json").stat().st_mtime <= (rd / "RUN_COMPLETE.json").stat().st_mtime
    am = int(hist.val_rmse.idxmin())
    g["BEST_EPOCH_IS_HISTORY_ARGMIN"] = int(hist.epoch.iloc[am]) == rc["best_epoch"] == lock["best_epoch"]
    g["BEST_VAL_MATCHES"] = abs(float(hist.val_rmse.min()) - rc["best_val_rmse"]) < 1e-9
    g["LOCKED_CHECKPOINT_REPRODUCED_VAL"] = abs(rc["val_rmse_recomputed_from_locked_checkpoint"] - rc["best_val_rmse"]) < 1e-4
    stopped_ok = (hist.patience.iloc[-1] >= BUDGET["patience"]) or (len(hist) == BUDGET["max_epochs"])
    g["EARLY_STOP_RULE_RESPECTED"] = bool(stopped_ok) and len(hist) <= BUDGET["max_epochs"]
    g["TEST_EVALUATION_COUNT_1"] = rc["test_evaluation_count"] == 1
    # TEST identity vs frozen split
    test_ids = set(sp.loc[sp[run] == "TEST", "IMPLEMENTATION_PAIR_INDEX"])
    g["TEST_IDS_EXACT_FROZEN_SET"] = set(pred.IMPLEMENTATION_PAIR_INDEX) == test_ids and len(pred) == exp[2]
    g["NO_DUPLICATE_TEST_IDS"] = not pred.IMPLEMENTATION_PAIR_INDEX.duplicated().any()
    m = pred.merge(sp[["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW"]], on="IMPLEMENTATION_PAIR_INDEX", suffixes=("", "_F"))
    g["TEST_DRUG_CELL_IDS_MATCH_FROZEN"] = bool((m.DRUG_PARENT_ROW == m.DRUG_PARENT_ROW_F).all() and (m.PATHWAY_CELL_ROW == m.PATHWAY_CELL_ROW_F).all())
    tr = sp[run] == "TRAIN"
    tr_d, tr_c = set(sp.loc[tr, "DRUG_PARENT_ROW"]), set(sp.loc[tr, "PATHWAY_CELL_ROW"])
    te_d, te_c = set(pred.DRUG_PARENT_ROW), set(pred.PATHWAY_CELL_ROW)
    if run.startswith("STRICT"):
        g["TEST_ENTITY_ISOLATION"] = not (tr_d & te_d) and not (tr_c & te_c)
    elif run.startswith("SCAFFOLD"):
        g["TEST_ENTITY_ISOLATION"] = not (tr_d & te_d)
    else:
        g["TEST_ENTITY_ISOLATION"] = not (tr_c & te_c)
    g["PREDICTIONS_FINITE"] = bool(np.isfinite(pred.filter(like="Y_").to_numpy()).all())
    # independent metric recomputation from saved predictions
    ok = True
    for pat in PATTERNS:
        mm = metrics(pred.Y_TRUE_LN_IC50, pred[f"Y_PRED_{pat}"])
        ok &= all(abs(mm[k] - rc["test_metrics"][pat][k]) < 1e-9 for k in ("RMSE", "MAE", "R2", "PCC", "SCC"))
    g["METRICS_RECOMPUTED_EXACT"] = bool(ok)
    for k, v in g.items():
        print(f"    {'PASS' if v else 'FAIL'} | {k}")
        gates[f"{run}_{k}"] = bool(v)
    f = rc["test_metrics"]["FULL"]
    rows.append(dict(MODEL="PPG_DRN", RUN=run, SEED=seed, N_TEST=exp[2], BEST_EPOCH=rc["best_epoch"], EPOCHS_RUN=rc["epochs_run"],
                     BEST_VAL_RMSE=round(rc["best_val_rmse"], 6), **{k: round(f[k], 6) for k in ("RMSE", "MAE", "R2", "PCC", "SCC")},
                     TEST_MEAN_DIAGNOSTIC_RMSE=round(float(pred.Y_TRUE_LN_IC50.std(ddof=0)), 6)))
    e08_rows.append({"RUN": run, **{p: round(rc["test_metrics"][p]["RMSE"], 6) for p in PATTERNS}})
    hist_all.append(hist.assign(RUN=run)); pred_all.append(pred.assign(RUN=run))

failed = [k for k, v in gates.items() if not v]
tab = pd.DataFrame(rows); e08 = pd.DataFrame(e08_rows)
print("\n" + "=" * 100); print("AUDITED PPG_DRN TABLE"); print("=" * 100)
pd.set_option("display.width", 250)
print(tab.to_string(index=False))
print("\nE08 (missing modality, same locked checkpoint):"); print(e08.to_string(index=False))
tab.to_csv(OUT / "PPG3A_PPG_DRN_RESULTS_TABLE.csv", index=False)
e08.to_csv(OUT / "PPG3A_E08_TABLE.csv", index=False)
pd.concat(hist_all).to_csv(OUT / "PPG3A_ALL_TRAINING_HISTORIES.csv", index=False)
pd.concat(pred_all).to_csv(OUT / "PPG3A_ALL_TEST_PREDICTIONS.csv.gz", index=False, compression="gzip")
limitations = [
    "Best validation epoch was 1 in Strict R1 and R3: validation RMSE rose after the first epoch (rapid over-fitting to TRAIN drugs/cells).",
    "Strict validation sets are small (about 1,350 pairs from few held-out drugs and cells), so checkpoint selection is noisy.",
    "Strict R3: TEST R2 negative (-0.4767); TRAIN-fitted GLOBAL_MEAN (1.876) beats every model on this split.",
    "E08 patterns were evaluated in the same single locked pass; they were NOT used for any model or checkpoint decision.",
    "Drug->pathway prior is 95% experimental-binding evidence (ChEMBL).",
    "CUDA scatter/index_add are non-deterministic; seeds fixed, bitwise reproducibility not guaranteed.",
]
report = dict(stage="PPG_DRN-3A", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              evidence="saved files only; no inference; TEST labels not re-read", gates=gates, failed=failed,
              results=rows, e08=e08_rows, limitations=limitations)
(OUT / "PPG3A_INDEPENDENT_AUDIT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
zp = ROOT / "NAFIZ_PPG_DRN_3A_AUDIT.zip"
if zp.exists():
    zp = ROOT / f"NAFIZ_PPG_DRN_3A_AUDIT_{time.strftime('%Y%m%dT%H%M%S')}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, arcname=p.name)
    z.writestr("SHA256_MANIFEST.json", json.dumps({p.name: sha256_file(p) for p in sorted(OUT.iterdir())}, indent=2))
print("\nAUDIT ZIP:", zp, f"| {zp.stat().st_size/2**20:.3f} MiB")
print("TRAINING: FALSE | INFERENCE: FALSE | TEST LABELS RE-READ: FALSE")
print("STATUS:", "PPG_DRN_3A_AUDIT_PASS" if not failed else "PPG_DRN_3A_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: PPG_DRN-4 (E07 ablations on Strict R1-R3)")
print("=" * 100)
