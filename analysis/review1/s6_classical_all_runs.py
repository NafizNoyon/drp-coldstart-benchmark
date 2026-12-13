"""Q1-010 and Q1-012 (post hoc, added after unblinding).

Q1-010: all 15 classical runs (5 replicates x 3 settings) of the archived 23B2 models (global, drug and cell-line mean,
ridge alpha 0.1, fixed XGBoost) and of the R4 re-tuned models (ridge with per-split alpha, validation-tuned XGBoost):
RMSE with two-way cluster-bootstrap 95% CIs (B = 2000, seed 20261207), plus the strict mean over replicates 1-3 and 1-5
(replicates resampled independently and averaged, as in the main analysis) and the number of distinct strict test drugs.
Q1-012: PPG-DRN minus re-tuned ridge and minus tuned XGBoost on the five matched runs and the strict mean (Holm over 12).
"""
import json, hashlib
import numpy as np, pandas as pd
from common import load, weights, wrmse, holm, pboot, OUT, DATA
R4 = DATA / "R4"
lock = json.loads((R4 / "R4_TEST_LOCK.json").read_text())
assert hashlib.sha256((R4 / "R4_TEST_PREDICTIONS.parquet").read_bytes()).hexdigest() == lock["predictions_sha256"], "R4 lock"
c = pd.read_parquet(DATA / "23B2_HELDOUT_TEST_PREDICTIONS.parquet"); c["SPLIT"] = c.SETTING + "_R" + c.REPLICATE.astype(str)
r4 = pd.read_parquet(R4 / "R4_TEST_PREDICTIONS.parquet"); mp = pd.read_parquet(R4 / "R4_PAIR_SPLIT_MAP.parquet")
D = (c.merge(r4, on=["SPLIT", "IMPLEMENTATION_PAIR_INDEX"], validate="one_to_one")
      .merge(mp[["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW"]], on="IMPLEMENTATION_PAIR_INDEX", validate="many_to_one"))
assert len(D) == len(c) == 141880
# gate: refitted ridge (alpha 0.1) reproduces the archived 23B2 ridge predictions
gate = float(np.abs(D.PRED_RIDGE_ALPHA0P1_REFIT - D.PRED_RIDGE).max()); assert gate < 1e-2, gate
MOD = {"GLOBAL_MEAN": "PRED_GLOBAL_MEAN", "DRUG_MEAN": "PRED_DRUG_MEAN", "CELL_MEAN": "PRED_CELL_MEAN", "RIDGE": "PRED_RIDGE",
       "XGBOOST": "PRED_XGBOOST", "RIDGE_TUNED": "PRED_RIDGE_TUNED", "XGBOOST_TUNED": "PRED_XGBOOST_TUNED"}
rng = np.random.default_rng(20261207); B = 2000; BOOT, rows = {}, []
for s, d in D.groupby("SPLIT", sort=False):
    y = d.Y_TRUE.to_numpy(np.float64); w = weights(d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B, rng)
    for m, col in MOD.items():
        p = d[col].to_numpy(np.float64); b = wrmse(w, y, p); BOOT[(s, m)] = b
        rows.append(dict(SPLIT=s, MODEL=m, PAIRS=len(d), DRUGS=d.DRUG_PARENT_ROW.nunique(), CELLS=d.PATHWAY_CELL_ROW.nunique(),
                         RMSE=float(np.sqrt(np.mean((p - y) ** 2))), CI_LO=np.percentile(b, 2.5), CI_HI=np.percentile(b, 97.5),
                         RIDGE_ALPHA=d.RIDGE_ALPHA.iloc[0], XGB_CONFIG=int(d.XGB_CONFIG.iloc[0]), XGB_TREES=int(d.XGB_BEST_ITERATION.iloc[0]) + 1))
T = pd.DataFrame(rows)
for reps in ([1, 2, 3], [1, 2, 3, 4, 5]):
    ss = [f"STRICT_DOUBLE_BLIND_R{r}" for r in reps]
    ndrug = D[D.SPLIT.isin(ss)].DRUG_PARENT_ROW.nunique(); ncell = D[D.SPLIT.isin(ss)].PATHWAY_CELL_ROW.nunique()
    for m in MOD:
        b = np.mean([BOOT[(s, m)] for s in ss], 0)
        rows.append(dict(SPLIT=f"STRICT_MEAN_R1-{reps[-1]}", MODEL=m, PAIRS=int(T[T.SPLIT.isin(ss) & (T.MODEL == m)].PAIRS.sum()), DRUGS=ndrug, CELLS=ncell,
                         RMSE=T[T.SPLIT.isin(ss) & (T.MODEL == m)].RMSE.mean(), CI_LO=np.percentile(b, 2.5), CI_HI=np.percentile(b, 97.5)))
T = pd.DataFrame(rows); T.to_csv(OUT + "P6_CLASSICAL_15_RUNS.csv", index=False)
# classical model minus global mean, strict mean over replicates 1-3 and 1-5 (paired: same weights within each split)
dd = []
for reps in ([1, 2, 3], [1, 2, 3, 4, 5]):
    ss = [f"STRICT_DOUBLE_BLIND_R{r}" for r in reps]
    for m in ["RIDGE", "XGBOOST", "RIDGE_TUNED", "XGBOOST_TUNED"]:
        db = np.mean([BOOT[(s, m)] - BOOT[(s, "GLOBAL_MEAN")] for s in ss], 0)
        pt = T[T.SPLIT.isin(ss) & (T.MODEL == m)].RMSE.mean() - T[T.SPLIT.isin(ss) & (T.MODEL == "GLOBAL_MEAN")].RMSE.mean()
        dd.append(dict(SCOPE=f"Strict mean R1-{reps[-1]}", MODEL=m, DELTA_VS_GLOBAL_MEAN=pt, CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db)))
DD = pd.DataFrame(dd); DD["P_HOLM"] = holm(DD.P); DD.to_csv(OUT + "P6_STRICT_MEAN_VS_GLOBAL.csv", index=False)

# Q1-012: PPG-DRN vs re-tuned classical models on the matched runs (same weights)
W, rm = load(); MAP = {"STRICT_DOUBLE_BLIND_R1": "STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2": "STRICT_DOUBLE_BLIND_R2",
                       "STRICT_DOUBLE_BLIND_R3": "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1": "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1": "CELL_BLIND_R1"}
W = W.merge(r4.rename(columns={"SPLIT": "RUN"})[["RUN", "IMPLEMENTATION_PAIR_INDEX", "PRED_RIDGE_TUNED", "PRED_XGBOOST_TUNED"]],
            on=["RUN", "IMPLEMENTATION_PAIR_INDEX"], how="left", validate="one_to_one")
assert W[["PRED_RIDGE_TUNED", "PRED_XGBOOST_TUNED"]].notna().all().all()
rng = np.random.default_rng(20261208); DB, PT = {}, {}
for r, d in W.groupby("RUN", sort=False):
    y = d.Y_TRUE.to_numpy(); w = weights(d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B, rng); bp = wrmse(w, y, d.PPG_DRN.to_numpy())
    for o in ["PRED_RIDGE_TUNED", "PRED_XGBOOST_TUNED"]:
        DB[(r, o)] = bp - wrmse(w, y, d[o].to_numpy()); PT[(r, o)] = rm[("PPG_DRN", r)] - float(np.sqrt(np.mean((d[o] - y) ** 2)))
out = []
for o, nm in [("PRED_RIDGE_TUNED", "Ridge (re-tuned)"), ("PRED_XGBOOST_TUNED", "XGBoost (tuned)")]:
    sr = [r for r in MAP if r.startswith("STRICT")]
    for scope, runs in [("Strict mean", sr)] + [(r, [r]) for r in MAP]:
        db = np.mean([DB[(r, o)] for r in runs], 0); pt = np.mean([PT[(r, o)] for r in runs])
        out.append(dict(SCOPE=scope, OTHER=nm, DELTA=pt, CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db)))
C = pd.DataFrame(out); C["P_HOLM"] = holm(C.P)
sig = (C.P_HOLM < 0.05) & ((C.CI_HI < 0) | (C.CI_LO > 0))
C["VERDICT"] = np.where(sig & (C.DELTA < 0), "PPG-DRN better", np.where(sig & (C.DELTA > 0), "PPG-DRN worse", "not distinguishable"))
C.to_csv(OUT + "P6_PPG_VS_TUNED.csv", index=False)
print("gate max |ridge refit - 23B2|", f"{gate:.2e}")
print(DD.round(3).to_string(index=False))
print(T.pivot(index="SPLIT", columns="MODEL", values="RMSE").round(3).to_string()); print(C.round(3).to_string(index=False))
