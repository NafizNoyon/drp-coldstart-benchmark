import json, hashlib, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata

T0 = time.time()
from pathlib import Path
HERE = Path(__file__).resolve().parent; (HERE / "out").mkdir(exist_ok=True)
P = json.load(open(HERE / "protocol.json")); B, SEED = P["B"], P["seed"]
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
SHORT = dict(zip(RUNS, ["SR1", "SR2", "SR3", "Scaffold", "Cell"]))
MODELS = ["GLOBAL_MEAN", "RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
REF = {"GLOBAL_MEAN": [3.679987, 2.755819, 1.875940, 3.710278, 2.768120], "RIDGE": [3.5074, 2.5789, 2.2909, 3.4975, 1.3381],
       "XGBOOST": [3.213307, 2.517210, 2.263865, 3.178053, 1.310434], "GCNPath": [3.040983, 2.390912, 2.065059, 2.894065, 1.370437],
       "DeepFusionCDR": [3.205895, 2.997942, 2.350789, 3.487012, 1.473669], "HypergraphCDR": [3.371859, 2.531503, 2.813453, 3.287447, 1.262023],
       "PPG_DRN": [2.9526, 2.3814, 2.2756, 2.9143, 1.4867]}
gates = {}

# ---------- data
from pathlib import Path
D = Path(__file__).resolve().parents[2] / "data" / "gdsc2"
u = pd.read_parquet(D / "E11_MATCHED_TEST_PREDICTIONS.parquet")
c = pd.read_parquet(D / "23B2_HELDOUT_TEST_PREDICTIONS.parquet")
gates["CLASSICAL_FILE_SHA"] = hashlib.sha256(open(D / "23B2_HELDOUT_TEST_PREDICTIONS.parquet", "rb").read()).hexdigest().startswith("1c58f167")
c["RUN"] = c.SETTING.str.upper() + "_R" + c.REPLICATE.astype(str)
c = c[c.RUN.isin(RUNS)]
base = u[u.MODEL == "PPG_DRN"][["RUN", "IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "Y_TRUE"]]
W = base.copy()
for m in ["GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]:
    W = W.merge(u[u.MODEL == m][["RUN", "IMPLEMENTATION_PAIR_INDEX", "Y_PRED"]].rename(columns={"Y_PRED": m}), on=["RUN", "IMPLEMENTATION_PAIR_INDEX"], how="left", validate="one_to_one")
cc = c[["RUN", "IMPLEMENTATION_PAIR_INDEX", "Y_TRUE", "PRED_GLOBAL_MEAN", "PRED_RIDGE", "PRED_XGBOOST"]].rename(
    columns={"Y_TRUE": "Y_TRUE_23B2", "PRED_GLOBAL_MEAN": "GLOBAL_MEAN", "PRED_RIDGE": "RIDGE", "PRED_XGBOOST": "XGBOOST"})
W = W.merge(cc, on=["RUN", "IMPLEMENTATION_PAIR_INDEX"], how="left", validate="one_to_one")
gates["ALL_35_PRESENT_NO_NAN"] = bool(W[MODELS].notna().all().all())
gates["LABELS_CONSISTENT_23B2_VS_23A"] = bool(np.abs(W.Y_TRUE - W.Y_TRUE_23B2).max() < 1e-5)
for m in MODELS:
    W[m] = W[m].astype(np.float64)
rm = {(m, r): float(np.sqrt(np.mean((W.loc[W.RUN == r, m] - W.loc[W.RUN == r, "Y_TRUE"]) ** 2))) for m in MODELS for r in RUNS}
gates["RMSE_MATCH_RECORDED"] = max(abs(rm[(m, r)] - REF[m][i]) for m in MODELS for i, r in enumerate(RUNS)) < 1.5e-4
assert all(gates.values()), gates

# ---------- bootstrap weights per run (shared across models -> paired)
rng = np.random.default_rng(SEED)
BOOT = {}
for r in RUNS:
    d = W[W.RUN == r].reset_index(drop=True)
    du, di = np.unique(d.DRUG_PARENT_ROW, return_inverse=True)
    cu, ci = np.unique(d.PATHWAY_CELL_ROW, return_inverse=True)
    dw = rng.multinomial(len(du), np.ones(len(du)) / len(du), size=B)      # B x nd
    cw = rng.multinomial(len(cu), np.ones(len(cu)) / len(cu), size=B)      # B x nc
    w = (dw[:, di] * cw[:, ci]).astype(np.float64)                        # B x n
    y = d.Y_TRUE.to_numpy()
    BOOT[r] = dict(w=w, y=y, n_drug=len(du), n_cell=len(cu), n=len(d),
                   rmse={m: np.sqrt((w * (d[m].to_numpy() - y) ** 2).sum(1) / w.sum(1)) for m in MODELS},
                   pred={m: d[m].to_numpy() for m in MODELS})

def wspear(y, p, w):
    """weighted Pearson on ranks of the observed data (approximate bootstrap Spearman)."""
    ry, rp = rankdata(y), rankdata(p)
    sw = w.sum(1, keepdims=True)
    my, mp = (w * ry).sum(1, keepdims=True) / sw, (w * rp).sum(1, keepdims=True) / sw
    cov = (w * (ry - my) * (rp - mp)).sum(1); vy = (w * (ry - my) ** 2).sum(1); vp = (w * (rp - mp) ** 2).sum(1)
    with np.errstate(all="ignore"):
        return cov / np.sqrt(vy * vp)

def summarise(delta, point):
    lo, hi = np.percentile(delta, [2.5, 97.5])
    p = max(2 * min((delta <= 0).mean(), (delta >= 0).mean()), 1 / B)
    return dict(DELTA=point, CI_LO=lo, CI_HI=hi, P_BOOT=min(p, 1.0))

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj

# ---------- per-run metric table with CIs
rows = []
for r in RUNS:
    bt = BOOT[r]
    for m in MODELS:
        p = bt["pred"][m]; y = bt["y"]
        const = np.std(p) < 1e-9
        scc_pt = np.nan if const else spearmanr(y, p)[0]
        scc_b = None if const else wspear(y, p, bt["w"])
        e = p - y
        rows.append(dict(RUN=SHORT[r], MODEL=m, N=bt["n"], N_DRUG=bt["n_drug"], N_CELL=bt["n_cell"], RMSE=rm[(m, r)],
                         RMSE_CI_LO=np.percentile(bt["rmse"][m], 2.5), RMSE_CI_HI=np.percentile(bt["rmse"][m], 97.5),
                         R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), SCC=scc_pt,
                         SCC_CI_LO=np.nan if const else np.nanpercentile(scc_b, 2.5), SCC_CI_HI=np.nan if const else np.nanpercentile(scc_b, 97.5)))
MET = pd.DataFrame(rows); MET.to_csv(str(HERE / "out") + "/" + "E11_METRICS_WITH_CI.csv", index=False)

# strict pooled RMSE per model (mean over 3 strict runs)
strict = RUNS[:3]
pool = []
for m in MODELS:
    bs = np.mean([BOOT[r]["rmse"][m] for r in strict], axis=0)
    pool.append(dict(MODEL=m, STRICT_MEAN_RMSE=np.mean([rm[(m, r)] for r in strict]), CI_LO=np.percentile(bs, 2.5), CI_HI=np.percentile(bs, 97.5)))
POOL = pd.DataFrame(pool).sort_values("STRICT_MEAN_RMSE"); POOL.to_csv(str(HERE / "out") + "/" + "E11_STRICT_POOLED_RMSE.csv", index=False)

# ---------- family 1: PPG_DRN vs others
def compare(a, b, runs):
    d_b = np.mean([BOOT[r]["rmse"][a] - BOOT[r]["rmse"][b] for r in runs], axis=0)
    pt = np.mean([rm[(a, r)] - rm[(b, r)] for r in runs])
    return summarise(d_b, pt)

F1 = []
for r in RUNS:
    for o in MODELS[:-1]:
        F1.append(dict(SCOPE=SHORT[r], A="PPG_DRN", B=o, **compare("PPG_DRN", o, [r])))
F1 = pd.DataFrame(F1); F1["P_HOLM"] = holm(F1.P_BOOT)
F1P = pd.DataFrame([dict(SCOPE="STRICT_POOLED", A="PPG_DRN", B=o, **compare("PPG_DRN", o, strict)) for o in MODELS[:-1]])
F1P["P_HOLM"] = holm(F1P.P_BOOT)
F2 = []
for a in ["GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]:
    F2.append(dict(SCOPE="STRICT_POOLED", A=a, B="XGBOOST", **compare(a, "XGBOOST", strict)))
    for r in RUNS:
        F2.append(dict(SCOPE=SHORT[r], A=a, B="XGBOOST", **compare(a, "XGBOOST", [r])))
F2 = pd.DataFrame(F2); F2["P_HOLM"] = holm(F2.P_BOOT)
def verdict(t):
    sig = (t.P_HOLM < 0.05) & ((t.CI_HI < 0) | (t.CI_LO > 0))
    return np.where(sig & (t.DELTA < 0), "A BETTER", np.where(sig & (t.DELTA > 0), "A WORSE", "not distinguishable"))
for t in (F1, F1P, F2):
    t["VERDICT"] = verdict(t)
F1.to_csv(str(HERE / "out") + "/" + "E11_FAMILY1_PPG_VS_ALL_PER_RUN.csv", index=False)
F1P.to_csv(str(HERE / "out") + "/" + "E11_FAMILY1_PPG_VS_ALL_STRICT_POOLED.csv", index=False)
F2.to_csv(str(HERE / "out") + "/" + "E11_FAMILY2_DEEP_VS_XGBOOST.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("GATES", gates)
print("\nRUN SIZES:", {SHORT[r]: (BOOT[r]["n"], BOOT[r]["n_drug"], BOOT[r]["n_cell"]) for r in RUNS})
print("\n[STRICT POOLED RMSE, mean of SR1-SR3, 95% CI]\n", POOL.round(3).to_string(index=False))
print("\n[PER RUN RMSE (95% CI) | SCC (95% CI)]")
MET["RMSE_CI"] = MET.apply(lambda x: f"{x.RMSE:.3f} ({x.RMSE_CI_LO:.3f}-{x.RMSE_CI_HI:.3f})", axis=1)
MET["SCC_CI"] = MET.apply(lambda x: "n/a" if np.isnan(x.SCC) else f"{x.SCC:.3f} ({x.SCC_CI_LO:.3f}-{x.SCC_CI_HI:.3f})", axis=1)
print(MET.pivot(index="MODEL", columns="RUN", values="RMSE_CI")[["SR1", "SR2", "SR3", "Scaffold", "Cell"]].loc[MODELS].to_string())
print(MET.pivot(index="MODEL", columns="RUN", values="SCC_CI")[["SR1", "SR2", "SR3", "Scaffold", "Cell"]].loc[MODELS].to_string())
for name, t in (("FAMILY 1 PER RUN: PPG_DRN minus other (negative = PPG_DRN better)", F1),
                ("FAMILY 1 STRICT POOLED", F1P), ("FAMILY 2: model minus XGBOOST", F2)):
    print(f"\n[{name}]\n", t.round(4).to_string(index=False))
json.dump(dict(protocol_sha256=hashlib.sha256(open(HERE / "protocol.json", "rb").read()).hexdigest(), gates=gates, B=B, seed=SEED, runtime_s=time.time() - T0),
          open(str(HERE / "out") + "/" + "E11_SUMMARY.json", "w"), indent=2)
print("\nruntime", round(time.time() - T0, 1), "s")
