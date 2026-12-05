# ==================================================================================================
# NAFIZ — PPG_DRN-4A
# INDEPENDENT AUDIT OF THE 15 E07 ABLATION RUNS (saved evidence only)
#
# GPU      : OFF
# INTERNET : OFF
# INPUT    : /kaggle/working/NAFIZ_PPG_DRN/PPG4_ABLATIONS (same session) OR the uploaded
#            NAFIZ_PPG_DRN_4_E07_ABLATIONS_NO_WEIGHTS.zip (auto-extracted)  +  nafiz-step23d1-gcnpath-full-resume
#            + nafiz-ppg-drn-artifacts (FULL reference runs)
#
# NO training, NO inference, TEST labels NOT re-read. Checkpoint files are verified only when present
# (the no-weights ZIP does not contain them; their SHA is still checked against the lock in-session).
# ==================================================================================================

import json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

print("=" * 100)
print("NAFIZ — PPG_DRN-4A | E07 ABLATION AUDIT (saved evidence only)")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
OUT = ROOT / "PPG4A_AUDIT"
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
ABLATIONS = {"EXPRESSION_ONLY": ("FULL", "EXPRESSION_ONLY", 0.0), "EXPRESSION_PLUS_DAMAGING": ("FULL", "NO_CNV", 0.0),
             "NO_PATHWAY_MODULE": ("NO_PATHWAY_MODULE", "FULL", 0.30), "NO_DRUG_GRAPH": ("NO_DRUG_GRAPH", "FULL", 0.30),
             "NO_TARGET_PRIOR": ("NO_TARGET_PRIOR", "FULL", 0.30)}
RUNS = {"STRICT_DOUBLE_BLIND_R1": (5101, 1357), "STRICT_DOUBLE_BLIND_R2": (5102, 1344), "STRICT_DOUBLE_BLIND_R3": (5103, 1374)}
BASE = dict(optimizer="Adam", lr=1e-4, weight_decay=1e-5, batch_size=256, max_epochs=30, patience=6, grad_clip=5.0, loss="MSE")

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
                SCC=float(pd.Series(y).corr(pd.Series(p), method="spearman")))

def all_completes():
    out = []
    for base in (ROOT, INPUT):
        if base.exists():
            out += sorted(base.rglob("RUN_COMPLETE.json"))
    return out

pairs_path = sorted(INPUT.rglob("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"))[0]
split_cols = ([f"SCAFFOLD_DRUG_BLIND_R{r}" for r in range(1, 6)] + [f"CELL_BLIND_R{r}" for r in range(1, 6)]
              + [f"STRICT_DOUBLE_BLIND_R{r}" for r in range(1, 6)])
sp = pd.read_parquet(pairs_path, columns=["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", *split_cols])
sp = sp.sort_values("IMPLEMENTATION_PAIR_INDEX", kind="mergesort").reset_index(drop=True)
gates = {"FROZEN_SPLIT_SHA_EXACT": hashlib.sha256(sp[["IMPLEMENTATION_PAIR_INDEX", *split_cols]].to_csv(
    index=False, lineterminator="\n").encode()).hexdigest() == EXPECTED_SPLIT_SHA}
print("\n[0] Frozen split SHA exact:", gates["FROZEN_SPLIT_SHA_EXACT"])

comps = all_completes()
full_ref = {}
for c in comps:
    j = json.loads(c.read_text())
    if j.get("stage") == "PPG_DRN-3" and j.get("run") in RUNS and j["run"] not in full_ref:
        full_ref[j["run"]] = (j, pd.read_csv(c.parent / "TEST_PREDICTIONS.csv"))
gates["FULL_REFERENCE_R1_R3_FOUND"] = len(full_ref) == 3

rows = []
for abl, (variant, pattern, mdrop) in ABLATIONS.items():
    for run, (seed, n_test) in RUNS.items():
        tag = f"{abl}|{run}"
        cand = [c for c in comps if c.parent.name == run and c.parent.parent.name == abl]
        if not cand:
            print(f"    MISSING {tag}"); gates[f"{tag}_FOUND"] = False; continue
        rd = cand[0].parent
        rc = json.loads((rd / "RUN_COMPLETE.json").read_text())
        lock = json.loads((rd / "TEST_LOCK.json").read_text())
        hist = pd.read_csv(rd / "TRAINING_HISTORY.csv")
        pred = pd.read_csv(rd / "TEST_PREDICTIONS.csv")
        g = {}
        g["SHAS"] = (rc["model_source_sha256"], rc["data_module_sha256"], rc["amendment_sha256"], rc["frozen_split_sha256"]) == \
                    (MODEL_SHA, DATA_SHA, AMEND_SHA, EXPECTED_SPLIT_SHA)
        g["BUDGET"] = rc["budget"] == dict(BASE, variant=variant, input_pattern=pattern, modality_dropout_p=mdrop, ablation=abl)
        g["SEED"] = rc["seed"] == seed == lock["seed"]
        non_pt = {n: s for n, s in rc["files"].items() if not n.endswith(".pt")}
        g["FILE_SHAS"] = all((rd / n).exists() and sha256_file(rd / n) == s for n, s in non_pt.items())
        ck = rd / "BEST_CHECKPOINT.pt"
        g["CHECKPOINT_SHA"] = (sha256_file(ck) == lock["best_checkpoint_sha256"]) if ck.exists() else (lock["best_checkpoint_sha256"] == rc["best_checkpoint_sha256"])
        g["SINGLE_ATTEMPT"] = len(list(rd.glob("ATTEMPT_*.json"))) == 1
        g["LOCK_VALID"] = lock["best_checkpoint_locked"] is True and lock["selection"] == "validation RMSE only"
        g["BEST_EPOCH_ARGMIN"] = int(hist.epoch.iloc[int(hist.val_rmse.idxmin())]) == rc["best_epoch"] == lock["best_epoch"]
        g["VAL_REPRODUCED"] = abs(rc["val_rmse_recomputed_from_locked_checkpoint"] - rc["best_val_rmse"]) < 1e-4
        g["EARLY_STOP_RULE"] = bool(hist.patience.iloc[-1] >= 6 or len(hist) == 30) and len(hist) <= 30
        g["TEST_COUNT_1"] = rc["test_evaluation_count"] == 1
        g["TEST_IDS_FROZEN"] = set(pred.IMPLEMENTATION_PAIR_INDEX) == set(sp.loc[sp[run] == "TEST", "IMPLEMENTATION_PAIR_INDEX"]) and len(pred) == n_test
        tr = sp[run] == "TRAIN"
        g["ISOLATION"] = not (set(sp.loc[tr, "DRUG_PARENT_ROW"]) & set(pred.DRUG_PARENT_ROW)) and not (set(sp.loc[tr, "PATHWAY_CELL_ROW"]) & set(pred.PATHWAY_CELL_ROW))
        mm = metrics(pred.Y_TRUE_LN_IC50, pred.Y_PRED)
        g["METRICS_MATCH_1E-6"] = all(abs(mm[k] - rc["test_metrics"][k]) < 1e-6 for k in mm)
        if run in full_ref:
            fj, fp = full_ref[run]
            m = pred.merge(fp[["IMPLEMENTATION_PAIR_INDEX", "Y_TRUE_LN_IC50"]], on="IMPLEMENTATION_PAIR_INDEX", suffixes=("", "_F"))
            g["SAME_TEST_PAIRS_AND_LABELS_AS_FULL"] = len(m) == n_test and np.allclose(m.Y_TRUE_LN_IC50, m.Y_TRUE_LN_IC50_F, atol=1e-6)
            g["DELTA_VS_FULL_CORRECT"] = abs(rc["delta_rmse_vs_full"] - (mm["RMSE"] - fj["test_metrics"]["FULL"]["RMSE"])) < 1e-6
        bad = [k for k, v in g.items() if not v]
        print(f"    {'PASS' if not bad else 'FAIL'} | {tag:<48} | RMSE {mm['RMSE']:.4f} | best epoch {rc['best_epoch']:>2}/{rc['epochs_run']:>2}"
              + (f" | FAILED: {bad}" if bad else ""))
        for k, v in g.items():
            gates[f"{tag}_{k}"] = bool(v)
        rows.append(dict(ABLATION=abl, RUN=run, BEST_EPOCH=rc["best_epoch"], EPOCHS=rc["epochs_run"], N_PARAMS=rc["n_params"],
                         **{k: round(v, 6) for k, v in mm.items()}, DELTA_RMSE_VS_FULL=round(rc["delta_rmse_vs_full"], 6)))

failed = [k for k, v in gates.items() if not v]
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "PPG4A_E07_AUDITED_RUNS.csv", index=False)
piv = tab.pivot(index="ABLATION", columns="RUN", values="DELTA_RMSE_VS_FULL")
piv["MEAN_DELTA"] = piv.mean(axis=1).round(4)
piv["N_RUNS_WORSE_THAN_FULL"] = (piv[list(RUNS)] > 0).sum(axis=1)
pd.set_option("display.width", 250)
print("\nDELTA TEST RMSE vs FULL (positive = component removal hurt):")
print(piv.to_string())
piv.to_csv(OUT / "PPG4A_E07_DELTA_TABLE.csv")
report = dict(stage="PPG_DRN-4A", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              evidence="saved files only; no inference; TEST labels not re-read", n_runs_audited=len(rows),
              gates=gates, failed=failed, runs=rows,
              caution="Three strict replicates; component effects change sign across runs. Formal paired cluster-bootstrap CIs in E11.")
(OUT / "PPG4A_E07_INDEPENDENT_AUDIT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
zp = ROOT / "NAFIZ_PPG_DRN_4A_E07_AUDIT.zip"
if zp.exists():
    zp = ROOT / f"NAFIZ_PPG_DRN_4A_E07_AUDIT_{time.strftime('%Y%m%dT%H%M%S')}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, arcname=p.name)
print("\nAUDIT ZIP:", zp, f"| {zp.stat().st_size/2**20:.3f} MiB | runs audited {len(rows)}/15")
print("TRAINING: FALSE | INFERENCE: FALSE | TEST LABELS RE-READ: FALSE")
print("STATUS:", "PPG_DRN_4A_AUDIT_PASS" if not failed and len(rows) == 15 else "PPG_DRN_4A_REVIEW_REQUIRED -> " + ", ".join(failed[:20]))
print("NEXT: E09-0 ChEMBL33 external readiness")
print("=" * 100)
