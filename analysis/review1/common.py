import json, hashlib
from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data" / "gdsc2"
OUT = str(Path(__file__).resolve().parent / "out") + "/"; Path(OUT).mkdir(exist_ok=True)
import numpy as np, pandas as pd
B, SEED = 2000, 20261101
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
SHORT = dict(zip(RUNS, ["SR1", "SR2", "SR3", "Scaffold", "Cell"]))
MODELS = ["GLOBAL_MEAN", "RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
NICE = dict(GLOBAL_MEAN="Global mean", RIDGE="Ridge", XGBOOST="XGBoost", GCNPath="GCNPath", DeepFusionCDR="DeepFusionCDR",
            HypergraphCDR="HypergraphCDR", PPG_DRN="PPG-DRN", DRUG_MEAN="Drug mean", CELL_MEAN="Cell-line mean")
REF = {"GLOBAL_MEAN": [3.679987, 2.755819, 1.875940, 3.710278, 2.768120], "RIDGE": [3.5074, 2.5789, 2.2909, 3.4975, 1.3381],
       "XGBOOST": [3.213307, 2.517210, 2.263865, 3.178053, 1.310434], "GCNPath": [3.040983, 2.390912, 2.065059, 2.894065, 1.370437],
       "DeepFusionCDR": [3.205895, 2.997942, 2.350789, 3.487012, 1.473669], "HypergraphCDR": [3.371859, 2.531503, 2.813453, 3.287447, 1.262023],
       "PPG_DRN": [2.9526, 2.3814, 2.2756, 2.9143, 1.4867]}
def load():
    u = pd.read_parquet(DATA / "E11_MATCHED_TEST_PREDICTIONS.parquet"); c = pd.read_parquet(DATA / "23B2_HELDOUT_TEST_PREDICTIONS.parquet")
    c["RUN"] = c.SETTING.str.upper() + "_R" + c.REPLICATE.astype(str); c = c[c.RUN.isin(RUNS)]
    W = u[u.MODEL == "PPG_DRN"][["RUN", "IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "Y_TRUE"]].copy()
    for m in ["GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]:
        W = W.merge(u[u.MODEL == m][["RUN", "IMPLEMENTATION_PAIR_INDEX", "Y_PRED"]].rename(columns={"Y_PRED": m}), on=["RUN", "IMPLEMENTATION_PAIR_INDEX"], validate="one_to_one")
    cc = c[["RUN", "IMPLEMENTATION_PAIR_INDEX", "Y_TRUE", "PRED_GLOBAL_MEAN", "PRED_RIDGE", "PRED_XGBOOST", "PRED_DRUG_MEAN", "PRED_CELL_MEAN"]].rename(
        columns={"Y_TRUE": "Y23", "PRED_GLOBAL_MEAN": "GLOBAL_MEAN", "PRED_RIDGE": "RIDGE", "PRED_XGBOOST": "XGBOOST", "PRED_DRUG_MEAN": "DRUG_MEAN", "PRED_CELL_MEAN": "CELL_MEAN"})
    W = W.merge(cc, on=["RUN", "IMPLEMENTATION_PAIR_INDEX"], how="left", validate="one_to_one")
    assert W[MODELS].notna().all().all() and np.abs(W.Y_TRUE - W.Y23).max() < 1e-5
    for m in MODELS + ["DRUG_MEAN", "CELL_MEAN"]: W[m] = W[m].astype(np.float64)
    rm = {(m, r): float(np.sqrt(np.mean((W.loc[W.RUN == r, m] - W.loc[W.RUN == r, "Y_TRUE"]) ** 2))) for m in MODELS for r in RUNS}
    assert max(abs(rm[(m, r)] - REF[m][i]) for m in MODELS for i, r in enumerate(RUNS)) < 1.5e-4, "RMSE mismatch"
    return W, rm
def weights(drug, cell, B, rng, mode="two", n_drugs=None, n_cells=None):
    du, di = np.unique(drug, return_inverse=True); cu, ci = np.unique(cell, return_inverse=True)
    nd = len(du) if n_drugs is None else n_drugs; nc = len(cu) if n_cells is None else n_cells
    dw = rng.multinomial(nd, np.ones(len(du)) / len(du), size=B) if mode in ("two", "drug") else np.ones((B, len(du)))
    cw = rng.multinomial(nc, np.ones(len(cu)) / len(cu), size=B) if mode in ("two", "cell") else np.ones((B, len(cu)))
    return (dw[:, di] * cw[:, ci]).astype(np.float64)
def wrmse(w, y, p): return np.sqrt((w * (p - y) ** 2).sum(1) / w.sum(1))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj
def pboot(d): return min(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)), 1.0)
