# ==================================================================================================
# NAFIZ — E09-2
# SINGLE LOCKED EXTERNAL EVALUATION (first and only read of the external label values)
#
# GPU      : not needed (CPU is fine)
# INTERNET : not needed
# ATTACH   : nafiz-step20-external-freeze, nafiz-ppg-drn-artifacts (same session as E09-1 is easiest)
#
# Order of operations:
#   1. verify EXTERNAL_PREDICTION_LOCK.json, the prediction file SHA, the label file SHA, the protocol SHA
#   2. only then read the label column, join 1:1 on (drug, cell)
#   3. compute the pre-specified metrics once, save everything, never recompute
# Restart-safe: if E09_2_RESULTS.json exists, it is printed and nothing is recomputed.
# ==================================================================================================

import json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr, pearsonr

print("=" * 100)
print("NAFIZ — E09-2 | SINGLE LOCKED EXTERNAL EVALUATION")
print("=" * 100)

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E09"
OUT = ROOT / "E09_2"
OUT.mkdir(parents=True, exist_ok=True)
PROTOCOL_SHA = "5f3f50a6996451c7628dbb4fa3d4b37ae29ff75eb076d9f9fbd02fe050121068"
LABEL_FILE = "20A5C2B_PRIMARY_EXTERNAL_LABELS_LOCKED.parquet"
LABEL_COL = "EXTERNAL_LN_IC50_uM"
KEYS = ["DRUG_PARENT_INCHIKEY", "CANONICAL_CELL_ID"]
MIN_GROUP = 10
gates = {}
T0 = time.time()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def find(name):
    hits = sorted(WORK.rglob(name)) + sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found in /kaggle/working or /kaggle/input")
    return hits

RES = OUT / "E09_2_RESULTS.json"
if RES.exists():
    r = json.loads(RES.read_text())
    print("E09-2 already evaluated at", r["evaluated_utc"], "-> printing frozen results, nothing recomputed.\n")
    print(pd.read_csv(OUT / "E09_2_METRICS_POOLED.csv").to_string(index=False))
    raise SystemExit

# --------------------------------------------------------------------------------------------------
# 1. LOCK VERIFICATION (before any label value is read)
# --------------------------------------------------------------------------------------------------
print("\n[1] PREDICTION LOCK VERIFICATION")
lock_path = find("EXTERNAL_PREDICTION_LOCK.json")[0]
lock = json.loads(lock_path.read_text())
gates["LOCK_PROTOCOL_SHA"] = lock["protocol_sha256"] == PROTOCOL_SHA
gates["LOCK_LABELS_NOT_READ_AT_PREDICTION"] = lock["external_label_values_read"] is False
gates["LOCK_ALL_E09_1_GATES_PASSED"] = all(lock["gates"].values())
pred_path = next((p for p in find(lock["predictions_file"]) if sha256_file(p) == lock["predictions_sha256"]), None)
gates["PREDICTION_FILE_SHA_MATCHES_LOCK"] = pred_path is not None
lab_path = next((p for p in find(LABEL_FILE) if sha256_file(p) == lock["external_freeze_file_sha256"]["LABELS"]), None)
gates["LABEL_FILE_SHA_MATCHES_LOCK"] = lab_path is not None
for k in list(gates):
    print(f"    {'PASS' if gates[k] else 'FAIL'} | {k}")
if not all(gates.values()):
    raise RuntimeError("Lock verification failed. Labels NOT read. STOP and send this output.")
schema_cols = pq.read_schema(lab_path).names
if LABEL_COL not in schema_cols:
    raise RuntimeError(f"Label column {LABEL_COL} not in label file schema {schema_cols}. Labels NOT read.")
print(f"    lock {lock['locked_utc']} | predictions SHA {lock['predictions_sha256'][:16]}... | label column present in schema")

# --------------------------------------------------------------------------------------------------
# 2. FIRST AND ONLY READ OF EXTERNAL LABELS
# --------------------------------------------------------------------------------------------------
print("\n[2] READING EXTERNAL LABELS (single evaluation)")
eval_started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
(OUT / "E09_2_LABEL_READ_STARTED.txt").write_text(eval_started + "\n")
pred = pd.read_parquet(pred_path)
lab = pd.read_parquet(lab_path, columns=KEYS + [LABEL_COL])
for d in (pred, lab):
    d["DRUG_PARENT_INCHIKEY"] = d.DRUG_PARENT_INCHIKEY.astype(str).str.upper()
    d["CANONICAL_CELL_ID"] = d.CANONICAL_CELL_ID.astype(str)
gates["LABEL_KEYS_UNIQUE"] = not lab.duplicated(KEYS).any()
gates["PRED_KEYS_UNIQUE"] = not pred.duplicated(KEYS).any()
df = pred.merge(lab, on=KEYS, how="inner", validate="one_to_one")
gates["JOIN_ONE_TO_ONE_254141"] = len(df) == len(pred) == len(lab) == 254141
gates["LABELS_FINITE"] = bool(np.isfinite(df[LABEL_COL]).all())
y = df[LABEL_COL].to_numpy(np.float64)
PCOLS = lock["prediction_columns"]
MODELS = [c.replace("PRED_", "") for c in PCOLS]
print(f"    joined pairs {len(df):,} | label mean {y.mean():.4f} sd {y.std():.4f} min {y.min():.3f} max {y.max():.3f}")

# --------------------------------------------------------------------------------------------------
# 3. METRICS (pre-specified in E09 protocol)
# --------------------------------------------------------------------------------------------------
def pooled(yt, yp):
    yt, yp = np.asarray(yt, np.float64), np.asarray(yp, np.float64)
    err = yp - yt
    const = np.std(yp) < 1e-9
    return dict(N=len(yt), RMSE=float(np.sqrt(np.mean(err ** 2))), MAE=float(np.mean(np.abs(err))),
                R2=float(1 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2)),
                PCC=np.nan if const else float(pearsonr(yt, yp)[0]),
                SCC=np.nan if const else float(spearmanr(yt, yp)[0]),
                MEAN_BIAS=float(err.mean()))

def grouped_scc(d, key, pcol):
    """Spearman per group (groups with >= MIN_GROUP pairs). Constant prediction/label within a group -> NaN."""
    sz = d.groupby(key)[key].transform("size")
    s = d.loc[sz >= MIN_GROUP, [key, LABEL_COL, pcol]]
    ry = s.groupby(key)[LABEL_COL].rank().to_numpy(np.float64)
    rp = s.groupby(key)[pcol].rank().to_numpy(np.float64)
    t = pd.DataFrame({"k": s[key].to_numpy(), "y": ry, "p": rp, "yy": ry * ry, "pp": rp * rp, "yp": ry * rp})
    m = t.groupby("k").mean()
    vy, vp = m.yy - m.y ** 2, m.pp - m.p ** 2
    r = (m.yp - m.y * m.p) / np.sqrt(vy * vp)
    r[(vy < 1e-12) | (vp < 1e-12)] = np.nan
    v = r.dropna()
    return dict(groups_eligible=int(len(r)), groups_valid=int(len(v)),
                median=float(v.median()) if len(v) else np.nan,
                q25=float(v.quantile(0.25)) if len(v) else np.nan, q75=float(v.quantile(0.75)) if len(v) else np.nan,
                frac_positive=float((v > 0).mean()) if len(v) else np.nan), r

print("\n[3] POOLED METRICS (primary: RMSE, SCC; secondary: MAE, R2, PCC)")
rows, grp_rows, per_drug_tables = [], [], {}
for c, mname in zip(PCOLS, MODELS):
    row = dict(MODEL=mname, **pooled(y, df[c]))
    sd, rd = grouped_scc(df, "DRUG_PARENT_INCHIKEY", c)
    scl, _ = grouped_scc(df, "CANONICAL_CELL_ID", c)
    row.update(PER_DRUG_SCC_MEDIAN=sd["median"], PER_DRUG_VALID=sd["groups_valid"],
               PER_CELL_SCC_MEDIAN=scl["median"], PER_CELL_VALID=scl["groups_valid"])
    rows.append(row)
    grp_rows += [dict(MODEL=mname, LEVEL="PER_DRUG", **sd), dict(MODEL=mname, LEVEL="PER_CELL", **scl)]
    per_drug_tables[mname] = rd
pooled_df = pd.DataFrame(rows)
pooled_df.to_csv(OUT / "E09_2_METRICS_POOLED.csv", index=False)
pd.DataFrame(grp_rows).to_csv(OUT / "E09_2_PER_DRUG_PER_CELL_SCC.csv", index=False)
pd.DataFrame(per_drug_tables).rename_axis("DRUG_PARENT_INCHIKEY").to_csv(OUT / "E09_2_PER_DRUG_SCC_VALUES.csv")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(pooled_df.sort_values("RMSE").round(4).to_string(index=False))
n_drug_elig = grp_rows[0]["groups_eligible"]; n_cell_elig = grp_rows[1]["groups_eligible"]
print(f"    per-drug SCC: drugs with >= {MIN_GROUP} cells = {n_drug_elig:,} | per-cell SCC: cells with >= {MIN_GROUP} drugs = {n_cell_elig:,}")

print("\n[4] SUBGROUPS")
nm = df.N_MEASUREMENTS.astype(int)
SUB = {"PRIOR_YES": df.HAS_EXTERNAL_PRIOR == 1, "PRIOR_NO": df.HAS_EXTERNAL_PRIOR == 0,
       "N_MEAS_1": nm == 1, "N_MEAS_2PLUS": nm >= 2}
sub_rows = []
for sname, mask in SUB.items():
    mk = mask.to_numpy()
    for c, mname in zip(PCOLS, MODELS):
        sub_rows.append(dict(SUBGROUP=sname, MODEL=mname, **pooled(y[mk], df.loc[mk, c])))
sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv(OUT / "E09_2_METRICS_SUBGROUPS.csv", index=False)
piv = sub_df.pivot_table(index="MODEL", columns="SUBGROUP", values=["RMSE", "SCC"]).round(4)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(piv.to_string())
print("    subgroup N:", {k: int(v.sum()) for k, v in SUB.items()})

# --------------------------------------------------------------------------------------------------
# 4. DESCRIPTIVE HEAD-TO-HEAD (formal inference = E11 cluster bootstrap)
# --------------------------------------------------------------------------------------------------
print("\n[5] DESCRIPTIVE HEAD-TO-HEAD (primary = PPG_DRN_ENSEMBLE)")
P = pooled_df.set_index("MODEL")
prim = "PPG_DRN_ENSEMBLE"
base = [m for m in MODELS if not m.startswith("PPG_DRN")]
best_rmse = P.loc[base, "RMSE"].idxmin()
best_scc = P.loc[base, "SCC"].dropna().idxmax()
h2h = dict(primary=prim,
           best_baseline_rmse=best_rmse, delta_rmse_vs_best=float(P.loc[prim, "RMSE"] - P.loc[best_rmse, "RMSE"]),
           best_baseline_scc=best_scc, delta_scc_vs_best=float(P.loc[prim, "SCC"] - P.loc[best_scc, "SCC"]),
           primary_rank_by_rmse=int(P.RMSE.rank().loc[prim]),
           seed_rmse=[float(P.loc[f"PPG_DRN_SEED{s}", "RMSE"]) for s in (5101, 5102, 5103)],
           seed_scc=[float(P.loc[f"PPG_DRN_SEED{s}", "SCC"]) for s in (5101, 5102, 5103)])
for k, v in h2h.items():
    print(f"    {k}: {v}")
print("    NOTE: these are descriptive differences; significance comes from E11 (two-way cluster bootstrap, Holm).")

# --------------------------------------------------------------------------------------------------
# 5. SAVE (pair-level file for E11; results json; zip)
# --------------------------------------------------------------------------------------------------
eval_path = OUT / "E09_2_EVALUATED_PAIRS.parquet"
df.to_parquet(eval_path, index=False)
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
res = dict(stage="E09-2", evaluated_utc=eval_started, protocol_sha256=PROTOCOL_SHA,
           prediction_lock_sha256=sha256_file(lock_path), predictions_sha256=lock["predictions_sha256"],
           label_file_sha256=lock["external_freeze_file_sha256"]["LABELS"], label_column=LABEL_COL,
           n_pairs=int(len(df)), label_summary=dict(mean=float(y.mean()), sd=float(y.std()), min=float(y.min()), max=float(y.max())),
           pooled=pooled_df.to_dict(orient="records"), head_to_head=h2h, min_group_size=MIN_GROUP,
           evaluated_pairs_sha256=sha256_file(eval_path), gates=gates)
RES.write_text(json.dumps(res, indent=2, default=float))
zp = ROOT / "NAFIZ_E09_2_EXTERNAL_EVALUATION.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        z.write(f, arcname=f.name)
print("\n" + "=" * 100)
print("RESULTS ZIP:", zp, f"| {zp.stat().st_size/2**20:.1f} MiB | runtime {(time.time()-T0)/60:.1f} min")
print("STATUS:", "E09_2_EXTERNAL_EVALUATION_COMPLETE" if not failed else "E09_2_REVIEW_REQUIRED -> " + ", ".join(failed))
print("=" * 100)
