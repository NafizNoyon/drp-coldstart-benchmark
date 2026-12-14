"""Integrity check IC-09: classical models on the GDSC2 AUC label (P10 Kaggle cell; predictions locked before the single
read of the AUC test labels). Two-way cluster bootstrap over drugs and cell lines (B = 2000, seed 20261218), as in the
main analysis; strict means average the replicate-level bootstrap distributions (replicates resampled independently).
Outputs: per-run RMSE with CIs (15 runs), paired differences against the global mean and the natural baselines with
Holm correction, and the classical ranking under three response definitions (ln IC50, ln IC50 within range, AUC).
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from common import holm, pboot, weights, wrmse
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
D = REPO / "data" / "gdsc2" / "P10"
lock = json.loads((D / "P10_TEST_LOCK.json").read_text())
assert hashlib.sha256((D / "P10_TEST_PREDICTIONS.parquet").read_bytes()).hexdigest() == lock["predictions_sha256"]
L = pd.read_parquet(D / "P10_TEST_PREDICTIONS_WITH_AUC.parquet")
P = pd.read_parquet(D / "P10_TEST_PREDICTIONS.parquet")
chk = P.merge(L, on=["SPLIT", "IMPLEMENTATION_PAIR_INDEX"], suffixes=("", "_L"))
assert len(chk) == len(P) and np.allclose(chk.PRED_XGBOOST, chk.PRED_XGBOOST_L)   # labelled file = locked predictions
MODELS = ["GLOBAL_MEAN", "DRUG_MEAN", "CELL_MEAN", "RIDGE_ALPHA0P1", "RIDGE_TUNED", "XGBOOST"]
SET = ["STRICT_DOUBLE_BLIND", "SCAFFOLD_DRUG_BLIND", "CELL_BLIND"]
SPLITS = [f"{s}_R{r}" for s in SET for r in range(1, 6)]
B = 2000; rng = np.random.default_rng(20261218); BOOT, PT, ND, NC = {}, {}, {}, {}
for sp in SPLITS:
    d = L[L.SPLIT == sp]; y = d.Y_TRUE_AUC.to_numpy(float)
    w = weights(d.DRUG_PARENT_ROW.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy(), B, rng)
    ND[sp], NC[sp] = d.DRUG_PARENT_ROW.nunique(), d.PATHWAY_CELL_ROW.nunique()
    for m in MODELS:
        p = d["PRED_" + m].to_numpy(float)
        PT[(sp, m)] = float(np.sqrt(np.mean((p - y) ** 2))); BOOT[(sp, m)] = wrmse(w, y, p)
rows = []
for sp in SPLITS:
    for m in MODELS:
        b = BOOT[(sp, m)]; rows.append(dict(SCOPE=sp, DRUGS=ND[sp], CELLS=NC[sp], MODEL=m, RMSE=PT[(sp, m)], CI_LO=np.percentile(b, 2.5), CI_HI=np.percentile(b, 97.5)))
for tag, reps in (("STRICT_MEAN_R1-3", [1, 2, 3]), ("STRICT_MEAN_R1-5", [1, 2, 3, 4, 5])):
    sps = [f"STRICT_DOUBLE_BLIND_R{r}" for r in reps]
    for m in MODELS:
        b = np.mean([BOOT[(s, m)] for s in sps], 0)
        rows.append(dict(SCOPE=tag, DRUGS=np.nan, CELLS=np.nan, MODEL=m, RMSE=np.mean([PT[(s, m)] for s in sps]), CI_LO=np.percentile(b, 2.5), CI_HI=np.percentile(b, 97.5)))
R = pd.DataFrame(rows); R.to_csv(OUT / "S15_AUC_RMSE.csv", index=False)

def diff(a, b, sps):
    db = np.mean([BOOT[(s, a)] - BOOT[(s, b)] for s in sps], 0); pt = np.mean([PT[(s, a)] - PT[(s, b)] for s in sps])
    return dict(DELTA=pt, CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db))
LEARN = ["RIDGE_ALPHA0P1", "RIDGE_TUNED", "XGBOOST"]
fam = []
for tag, reps in (("Strict mean R1-3", [1, 2, 3]), ("Strict mean R1-5", [1, 2, 3, 4, 5])):
    sps = [f"STRICT_DOUBLE_BLIND_R{r}" for r in reps]
    for m in LEARN: fam.append(dict(SCOPE=tag, COMPARISON=f"{m} - GLOBAL_MEAN", **diff(m, "GLOBAL_MEAN", sps)))
for m in LEARN: fam.append(dict(SCOPE="Scaffold R1", COMPARISON=f"{m} - CELL_MEAN", **diff(m, "CELL_MEAN", ["SCAFFOLD_DRUG_BLIND_R1"])))
for m in LEARN: fam.append(dict(SCOPE="Cell-blind R1", COMPARISON=f"{m} - DRUG_MEAN", **diff(m, "DRUG_MEAN", ["CELL_BLIND_R1"])))
F = pd.DataFrame(fam); F["P_HOLM"] = holm(F.P)
sig = (F.P_HOLM < 0.05) & ((F.CI_HI < 0) | (F.CI_LO > 0))
F["VERDICT"] = np.where(sig & (F.DELTA < 0), "model better", np.where(sig & (F.DELTA > 0), "model worse", "not distinguishable"))
F.to_csv(OUT / "S15_AUC_PAIRED.csv", index=False)
print(R[R.SCOPE.str.startswith("STRICT_MEAN") | R.SCOPE.str.endswith("_R1")].round(4).to_string(index=False))
print(F.round(4).to_string(index=False))
