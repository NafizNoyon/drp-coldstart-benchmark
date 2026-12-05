"""Phase 2 (Review 1, Q1-002/003/025/007): post hoc re-analysis of locked predictions. Seed 20261204. No retraining."""
from common import *
from itertools import combinations
from scipy.stats import spearmanr, norm
import time; T0 = time.time()
W, rm = load(); SEED2 = 20261204; B2 = 2000
strict = RUNS[:3]; PAIRS = list(combinations(MODELS, 2))           # 21 pairs, A before B in MODELS order
Z = norm.ppf(0.975) + norm.ppf(0.80)                                 # 2.80
DATA = {r: W[W.RUN == r].reset_index(drop=True) for r in RUNS}
def arr(r): d = DATA[r]; return d.DRUG_PARENT_ROW.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy(), d.Y_TRUE.to_numpy()
rng = np.random.default_rng(SEED2)

# ---- A. per-replicate SE/MDE for all 21 pairs; C. variance decomposition
A, V = [], []
for r in strict + [RUNS[3], RUNS[4]]:
    dg, cl, y = arr(r); d = DATA[r]
    Wm = {m: weights(dg, cl, B2, rng, m) for m in ("two", "drug", "cell")}
    R = {mode: {m: wrmse(Wm[mode], y, d[m].to_numpy()) for m in MODELS} for mode in Wm}
    for a, b in PAIRS:
        delta = rm[(a, r)] - rm[(b, r)]
        dd = {mode: R[mode][a] - R[mode][b] for mode in Wm}
        se = dd["two"].std(ddof=1)
        A.append(dict(RUN=SHORT[r], A=a, B=b, DELTA=delta, SE=se, MDE=Z * se, ABS_DELTA_OVER_MDE=abs(delta) / (Z * se),
                      CI_LO=np.percentile(dd["two"], 2.5), CI_HI=np.percentile(dd["two"], 97.5), P_BOOT=pboot(dd["two"])))
        vd, vc, vt = dd["drug"].var(ddof=1), dd["cell"].var(ddof=1), dd["two"].var(ddof=1)
        V.append(dict(RUN=SHORT[r], A=a, B=b, VAR_DRUG_ONLY=vd, VAR_CELL_ONLY=vc, VAR_TWO_WAY=vt, DRUG_SHARE=vd / (vd + vc), DRUG_ONLY_OVER_TWO_WAY=vd / vt))
A = pd.DataFrame(A); V = pd.DataFrame(V)

# ---- B. strict-mean estimand: (i) independent per-replicate resampling (method used in the inference tables), (ii) joint resampling of the union of drugs and cells
S = pd.concat([DATA[r].assign(R=i) for i, r in enumerate(strict)], ignore_index=True)
ud, udi = np.unique(S.DRUG_PARENT_ROW, return_inverse=True); uc, uci = np.unique(S.PATHWAY_CELL_ROW, return_inverse=True)
dw = rng.multinomial(len(ud), np.ones(len(ud)) / len(ud), size=B2); cw = rng.multinomial(len(uc), np.ones(len(uc)) / len(uc), size=B2)
wj = (dw[:, udi] * cw[:, uci]).astype(np.float64)
def joint_rmse(m):
    out = []
    for i in range(3):
        k = (S.R == i).to_numpy(); w = wj[:, k]; e2 = (S.loc[k, m].to_numpy() - S.loc[k, "Y_TRUE"].to_numpy()) ** 2
        sw = w.sum(1); out.append(np.sqrt((w * e2).sum(1) / np.where(sw > 0, sw, np.nan)))
    return np.nanmean(out, axis=0)
JR = {m: joint_rmse(m) for m in MODELS}
IND = {}
for r in strict:
    dg, cl, y = arr(r); w = weights(dg, cl, B2, rng); IND[r] = {m: wrmse(w, y, DATA[r][m].to_numpy()) for m in MODELS}
SM = []
for a, b in PAIRS:
    delta = np.mean([rm[(a, r)] - rm[(b, r)] for r in strict])
    di = np.mean([IND[r][a] - IND[r][b] for r in strict], axis=0); dj = JR[a] - JR[b]
    SM.append(dict(A=a, B=b, DELTA=delta, SE_INDEP=di.std(ddof=1), SE_JOINT=np.nanstd(dj, ddof=1), MDE_INDEP=Z * di.std(ddof=1), MDE_JOINT=Z * np.nanstd(dj, ddof=1),
                   CI_LO_JOINT=np.nanpercentile(dj, 2.5), CI_HI_JOINT=np.nanpercentile(dj, 97.5), P_JOINT=pboot(dj[np.isfinite(dj)]),
                   CI_LO_INDEP=np.percentile(di, 2.5), CI_HI_INDEP=np.percentile(di, 97.5)))
SM = pd.DataFrame(SM); SM["ABS_DELTA_OVER_MDE_JOINT"] = SM.DELTA.abs() / SM.MDE_JOINT
n_empty = int((wj.reshape(B2, -1).sum(1) == 0).sum())

# ---- D. power grid per strict replicate (projection beyond the observed 21 drugs)
GRID = [21, 42, 84, 168, 215]; G = []
for r in strict:
    dg, cl, y = arr(r); d = DATA[r]
    for nd in GRID:
        w = weights(dg, cl, 1000, rng, "two", n_drugs=nd)
        R = {m: wrmse(w, y, d[m].to_numpy()) for m in MODELS}
        for a, b in PAIRS:
            se = (R[a] - R[b]).std(ddof=1); G.append(dict(RUN=SHORT[r], A=a, B=b, N_DRUGS=nd, SE=se, MDE=Z * se, PROJECTION=nd > 21))
G = pd.DataFrame(G)

# ---- Q1-007: paired drug-level SCC (drug bootstrap), PPG-DRN minus each learned model
def druglevel(d, m):
    g = d.groupby("DRUG_PARENT_ROW")[["Y_TRUE", m]].mean(); return g.Y_TRUE.to_numpy(), g[m].to_numpy()
DL = []
for r in RUNS:
    d = DATA[r]; drugs = np.unique(d.DRUG_PARENT_ROW); nd = len(drugs)
    obs = {m: druglevel(d, m) for m in MODELS[1:]}
    idx = rng.integers(0, nd, size=(B2, nd))
    for m in MODELS[1:-1]:
        yp, pp = obs["PPG_DRN"]; yo, po = obs[m]
        pt = spearmanr(yp, pp)[0] - spearmanr(yo, po)[0]
        bs = np.array([spearmanr(yp[i], pp[i])[0] - spearmanr(yo[i], po[i])[0] for i in idx])
        bs = bs[np.isfinite(bs)]
        DL.append(dict(RUN=SHORT[r], A="PPG_DRN", B=m, DELTA_DRUG_LEVEL_SCC=pt, CI_LO=np.percentile(bs, 2.5), CI_HI=np.percentile(bs, 97.5), P_BOOT=pboot(bs)))
DL = pd.DataFrame(DL)
for run, g in DL.groupby("RUN"): DL.loc[g.index, "P_HOLM"] = holm(g.P_BOOT)

for n, t in (("A_PER_REPLICATE", A), ("B_STRICT_MEAN", SM), ("C_VARDECOMP", V), ("D_POWER_GRID", G), ("E_DRUG_LEVEL_SCC_PAIRED", DL)):
    t.to_csv(OUT + f"P2_{n}.csv", index=False)
json.dump(dict(seed=SEED2, B=B2, grid_B=1000, distinct_strict_test_drugs=int(len(ud)), distinct_strict_test_cells=int(len(uc)),
               joint_draws_with_empty_replicate=n_empty, runtime_s=round(time.time() - T0)), open(OUT + "P2_SUMMARY.json", "w"), indent=2)
print("done", round(time.time() - T0), "s", "distinct drugs", len(ud), "cells", len(uc))
