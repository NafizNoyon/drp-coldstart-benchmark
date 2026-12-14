"""Integrity check (14 Dec 2026), CPU analyses on archived predictions; no retraining and no new test read.

IC-01  Five PPG-DRN seeds per strict replicate: per-seed strict-mean within-drug SCC, and a seed-averaged PPG-DRN
       (mean prediction of the five seeds per pair) compared with every other model on RMSE (two-way cluster bootstrap,
       replicates resampled independently as in the main analysis) and on within-drug SCC (drug bootstrap as in Table S15).
IC-12  Within-drug SCC differences of Table S15 recomputed with a two-way bootstrap (drugs and cell lines resampled
       together; each drug's Spearman correlation computed as the weighted Pearson correlation of the observed ranks with
       the cell-line multiplicities as weights, then averaged over drugs with the drug multiplicities as weights).
Holm families and the claim rule are those of the main analysis.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from common import load, holm, pboot, weights, wrmse, RUNS
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
B, MIN_N = 2000, 10
STRICT = RUNS[:3]
LM = ["RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
ALL = ["GLOBAL_MEAN"] + LM
NAME = dict(zip(RUNS, ["Strict R1", "Strict R2", "Strict R3", "Scaffold R1", "Cell-blind R1"]))
W, _ = load()

# ---------- seed predictions ----------
D = REPO / "data" / "ppg_drn"
for i, r in enumerate(STRICT):
    base = pd.read_csv(D / "full" / r / "TEST_PREDICTIONS.csv")[["IMPLEMENTATION_PAIR_INDEX", "Y_PRED_FULL"]]
    sub = W[W.RUN == r][["IMPLEMENTATION_PAIR_INDEX", "PPG_DRN"]].merge(base, on="IMPLEMENTATION_PAIR_INDEX", validate="one_to_one")
    assert np.abs(sub.PPG_DRN - sub.Y_PRED_FULL).max() < 1e-4
preds = {}
for k in (2, 3, 4, 5):
    for i, r in enumerate(STRICT):
        s = 5000 + 100 * k + i + 1
        t = pd.read_csv(D / ("seeds" if k <= 3 else "seeds2") / f"{r}_S{s}" / "TEST_PREDICTIONS.csv")
        preds[(r, k)] = t.set_index("IMPLEMENTATION_PAIR_INDEX").Y_PRED_FULL
for k in (2, 3, 4, 5):
    W[f"PPG_S{k}"] = np.nan
    for r in STRICT:
        m = W.RUN == r
        W.loc[m, f"PPG_S{k}"] = W.loc[m, "IMPLEMENTATION_PAIR_INDEX"].map(preds[(r, k)]).to_numpy()
S = W[W.RUN.isin(STRICT)].copy()
assert S[[f"PPG_S{k}" for k in (2, 3, 4, 5)]].notna().all().all()
S["PPG_AVG"] = S[["PPG_DRN"] + [f"PPG_S{k}" for k in (2, 3, 4, 5)]].mean(1)

def wd_vec(d, m):
    return np.array([spearmanr(g.Y_TRUE, g[m])[0] for _, g in d.groupby("DRUG_PARENT_ROW")
                     if len(g) >= MIN_N and g[m].std() > 0 and g.Y_TRUE.std() > 0])

# per-seed strict-mean within-drug SCC and RMSE
rows = []
for k, col in zip(range(1, 6), ["PPG_DRN", "PPG_S2", "PPG_S3", "PPG_S4", "PPG_S5"]):
    wd = [wd_vec(S[S.RUN == r], col).mean() for r in STRICT]
    rm = [np.sqrt(np.mean((S.loc[S.RUN == r, col] - S.loc[S.RUN == r, "Y_TRUE"]) ** 2)) for r in STRICT]
    rows.append(dict(SEED_INDEX=k, WD_R1=wd[0], WD_R2=wd[1], WD_R3=wd[2], WD_STRICT_MEAN=np.mean(wd), RMSE_STRICT_MEAN=np.mean(rm)))
wd_avg = [wd_vec(S[S.RUN == r], "PPG_AVG").mean() for r in STRICT]
rm_avg = [np.sqrt(np.mean((S.loc[S.RUN == r, "PPG_AVG"] - S.loc[S.RUN == r, "Y_TRUE"]) ** 2)) for r in STRICT]
rows.append(dict(SEED_INDEX="seed-averaged", WD_R1=wd_avg[0], WD_R2=wd_avg[1], WD_R3=wd_avg[2], WD_STRICT_MEAN=np.mean(wd_avg), RMSE_STRICT_MEAN=np.mean(rm_avg)))
PS = pd.DataFrame(rows); PS.to_csv(OUT / "S13_PER_SEED_STRICT_MEAN.csv", index=False); print(PS.round(3).to_string(index=False))

# seed-averaged PPG-DRN vs every model, strict mean: RMSE (two-way, Holm over 6) and within-drug SCC (drug bootstrap, Holm over 5)
rng = np.random.default_rng(20261215); dR = {o: [] for o in ALL}; pR = {o: [] for o in ALL}
for r in STRICT:
    d = S[S.RUN == r]; w = weights(d.DRUG_PARENT_ROW.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy(), B, rng)
    y = d.Y_TRUE.to_numpy(); ra = wrmse(w, y, d.PPG_AVG.to_numpy())
    for o in ALL:
        dR[o].append(ra - wrmse(w, y, d[o].to_numpy())); pR[o].append(np.sqrt(np.mean((d.PPG_AVG - y) ** 2)) - np.sqrt(np.mean((d[o] - y) ** 2)))
rows = []
for o in ALL:
    if o == "PPG_DRN": continue
    db = np.mean(dR[o], 0); rows.append(dict(METRIC="RMSE", OTHER=o, DELTA=np.mean(pR[o]), CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db)))
R1 = pd.DataFrame(rows); R1["P_HOLM"] = holm(R1.P)
rows = []; dW = {o: [] for o in LM[:-1]}; pW = {o: [] for o in LM[:-1]}
for r in STRICT:
    d = S[S.RUN == r]; va = wd_vec(d, "PPG_AVG"); n = len(va); ix = rng.integers(0, n, (B, n))
    for o in LM[:-1]:
        vo = wd_vec(d, o); assert len(vo) == n
        dW[o].append(va[ix].mean(1) - vo[ix].mean(1)); pW[o].append(va.mean() - vo.mean())
for o in LM[:-1]:
    db = np.mean(dW[o], 0); rows.append(dict(METRIC="WITHIN_DRUG_SCC", OTHER=o, DELTA=np.mean(pW[o]), CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db)))
R2 = pd.DataFrame(rows); R2["P_HOLM"] = holm(R2.P)
T = pd.concat([R1, R2], ignore_index=True)
sig = (T.P_HOLM < 0.05) & ((T.CI_HI < 0) | (T.CI_LO > 0)); T["RESOLVED"] = sig
T.to_csv(OUT / "S13_SEED_AVERAGED_PPG.csv", index=False); print(T.round(3).to_string(index=False))

# ---------- IC-12: two-way bootstrap for within-drug SCC differences ----------
def wcorr(w, a, b):
    sw = w.sum(1, keepdims=True); ma = (w * a).sum(1, keepdims=True) / sw; mb = (w * b).sum(1, keepdims=True) / sw
    cov = (w * (a - ma) * (b - mb)).sum(1); va = (w * (a - ma) ** 2).sum(1); vb = (w * (b - mb) ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"): return cov / np.sqrt(va * vb)
rng = np.random.default_rng(20261216); WD2 = {}
for r in RUNS:
    d = W[W.RUN == r]
    du, di = np.unique(d.DRUG_PARENT_ROW, return_inverse=True); cu, ci = np.unique(d.PATHWAY_CELL_ROW, return_inverse=True)
    dwt = rng.multinomial(len(du), np.ones(len(du)) / len(du), size=B).astype(float)
    cwt = rng.multinomial(len(cu), np.ones(len(cu)) / len(cu), size=B).astype(float)
    elig = [j for j, (_, g) in enumerate(d.groupby(di)) if len(g) >= MIN_N and g.Y_TRUE.std() > 0]
    per = {m: np.full((B, len(elig)), np.nan) for m in LM}; pt = {m: [] for m in LM}
    groups = list(d.groupby(di))
    for jj, j in enumerate(elig):
        g = groups[j][1]; cidx = np.searchsorted(cu, g.PATHWAY_CELL_ROW.to_numpy())
        wc = cwt[:, cidx]; ry = rankdata(g.Y_TRUE.to_numpy())
        for m in LM:
            rp = rankdata(g[m].to_numpy()); per[m][:, jj] = wcorr(wc, np.broadcast_to(ry, wc.shape), np.broadcast_to(rp, wc.shape))
            pt[m].append(spearmanr(g.Y_TRUE, g[m])[0])
    dw = dwt[:, [groups[j][0] for j in elig]]
    for m in LM:
        v = per[m]; ok = ~np.isnan(v); ww = np.where(ok, dw, 0.0)
        WD2[(r, m)] = (np.nanmean(pt[m]), (np.nan_to_num(v) * ww).sum(1) / ww.sum(1))
def comp(o, runs, scope):
    db = np.mean([WD2[(r, "PPG_DRN")][1] - WD2[(r, o)][1] for r in runs], 0)
    return dict(SCOPE=scope, OTHER=o, DELTA=np.mean([WD2[(r, "PPG_DRN")][0] - WD2[(r, o)][0] for r in runs]),
                CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db))
others = LM[:-1]
SM = pd.DataFrame([comp(o, STRICT, "Strict mean") for o in others]); SM["P_HOLM"] = holm(SM.P)
PR = pd.DataFrame([comp(o, [r], NAME[r]) for r in RUNS for o in others]); PR["P_HOLM"] = holm(PR.P)
T2 = pd.concat([SM, PR], ignore_index=True)
sig = (T2.P_HOLM < 0.05) & ((T2.CI_HI < 0) | (T2.CI_LO > 0))
T2["VERDICT_TWO_WAY"] = np.where(sig & (T2.DELTA > 0), "better", np.where(sig & (T2.DELTA < 0), "worse", "not distinguishable"))
T2.to_csv(OUT / "S13_WITHIN_DRUG_TWO_WAY.csv", index=False); print(T2.round(3).to_string(index=False))
