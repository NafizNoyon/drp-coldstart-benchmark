"""Q1-003 (five seeds) and Q1-018 (post hoc, added after unblinding): PPG-DRN training-seed variance on strict R1-R3.

Five seeds per strict replicate (original 5101-5103; 52xx, 53xx (6 Dec) and 54xx, 55xx (13 Dec), same frozen code, splits and budget).
For each replicate, the variance of the test RMSE (and of PPG-DRN minus each other model) across seeds is compared with
the two-way cluster-bootstrap variance of the same quantity (B = 2000, seed 20261209, same weights for all seeds and models).
Seed share = seed variance / (seed variance + mean bootstrap variance). Strict-mean versions average over R1-R3.
Q1-018: test within-drug SCC of the primary checkpoint (best validation RMSE) and of the secondary checkpoint (best validation
within-drug SCC), both locked before the test read; and best epoch versus within-drug SCC across all strict full-model runs.
"""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import load, weights, wrmse, holm, pboot, OUT, DATA
SEEDS = DATA.parents[0] / "ppg_drn" / "seeds"; SEEDS2 = DATA.parents[0] / "ppg_drn" / "seeds2"; FULL = DATA.parents[0] / "ppg_drn" / "full"
W, rm = load(); R = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]
OTHERS = ["GLOBAL_MEAN", "RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR"]
def wd_scc(d, col):
    return float(np.mean([spearmanr(g.Y_TRUE, g[col])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[col].std() > 0]))
rng = np.random.default_rng(20261209); B = 2000; rows, comp, ck, BS = [], [], [], {}
for r in R:
    d = W[W.RUN == r].copy(); d["PPG_5101"] = d.PPG_DRN; seeds = ["PPG_5101"]  # original seed (5101/5102/5103 for R1/R2/R3), labelled 5101 here
    for k in (2, 3, 4, 5):
        s = 5000 + 100 * k + int(r[-1]); f = (SEEDS if k <= 3 else SEEDS2) / f"{r}_S{s}"
        t = pd.read_csv(f / "TEST_PREDICTIONS.csv"); rc = json.loads((f / "RUN_COMPLETE.json").read_text())
        d = d.merge(t[["IMPLEMENTATION_PAIR_INDEX", "Y_TRUE_LN_IC50", "Y_PRED_FULL", "Y_PRED_WDSCC_CHECKPOINT"]].rename(
            columns={"Y_PRED_FULL": f"PPG_{s}", "Y_PRED_WDSCC_CHECKPOINT": f"PPGSEC_{s}"}), on="IMPLEMENTATION_PAIR_INDEX", validate="one_to_one")
        assert np.abs(d.Y_TRUE_LN_IC50 - d.Y_TRUE).max() < 1e-4; d = d.drop(columns="Y_TRUE_LN_IC50"); seeds.append(f"PPG_{s}")
        ck.append(dict(RUN=r, SEED=s, BEST_EPOCH=rc["best_epoch"], SECONDARY_EPOCH=rc["secondary_epoch"],
                       RMSE=rc["test_metrics"]["FULL"]["RMSE"], WD_SCC=wd_scc(d, f"PPG_{s}"),
                       SEC_RMSE=rc["test_metrics"]["WDSCC_CHECKPOINT"]["RMSE"], SEC_WD_SCC=wd_scc(d, f"PPGSEC_{s}")))
    y = d.Y_TRUE.to_numpy(); w = weights(d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B, rng)
    bs = {c: wrmse(w, y, d[c].to_numpy()) for c in seeds + OTHERS}; BS[r] = bs
    pt = {c: float(np.sqrt(np.mean((d[c] - y) ** 2))) for c in seeds + OTHERS}
    for s in seeds: rows.append(dict(RUN=r, SEED=int(s[4:]), RMSE=pt[s], WD_SCC=wd_scc(d, s)))
    for o in [None] + OTHERS:
        vals = [pt[s] - (pt[o] if o else 0) for s in seeds]
        boot_var = np.mean([np.var(bs[s] - (bs[o] if o else 0), ddof=1) for s in seeds])
        sv = np.var(vals, ddof=1)
        comp.append(dict(SCOPE=r, QUANTITY="PPG-DRN RMSE" if o is None else f"PPG-DRN minus {o}", MEAN=np.mean(vals), SEED_SD=np.sqrt(sv),
                         BOOT_SD=np.sqrt(boot_var), SEED_SHARE=sv / (sv + boot_var), RANGE_LO=min(vals), RANGE_HI=max(vals)))
# strict mean over R1-R3 (seed index k paired across replicates: original, second, third seed)
for o in [None] + OTHERS:
    pts, bvar = [], []
    for k in range(5):
        sk = [[c for c in BS[r] if c.startswith("PPG_")][k] for r in R]
        v = np.mean([BS[r][s] - (BS[r][o] if o else 0) for r, s in zip(R, sk)], 0); bvar.append(np.var(v, ddof=1))
        pts.append(np.mean([[x for x in rows if x["RUN"] == r and x["SEED"] == int(s[4:])][0]["RMSE"] - (rm[(o, r)] if o else 0) for r, s in zip(R, sk)]))
    sv = np.var(pts, ddof=1); bv = np.mean(bvar)
    comp.append(dict(SCOPE="Strict mean", QUANTITY="PPG-DRN RMSE" if o is None else f"PPG-DRN minus {o}", MEAN=np.mean(pts), SEED_SD=np.sqrt(sv),
                     BOOT_SD=np.sqrt(bv), SEED_SHARE=sv / (sv + bv), RANGE_LO=min(pts), RANGE_HI=max(pts)))
S = pd.DataFrame(rows); C = pd.DataFrame(comp); K = pd.DataFrame(ck)
S.to_csv(OUT + "P8B_SEED_RUNS.csv", index=False); C.to_csv(OUT + "P8B_SEED_VARIANCE.csv", index=False); K.to_csv(OUT + "P8B_CHECKPOINT_RULES.csv", index=False)
# best epoch vs within-drug SCC over all 15 strict full-model runs
ep = [json.loads((FULL / r / "RUN_COMPLETE.json").read_text())["best_epoch"] for r in R] + K.BEST_EPOCH.tolist()
wd = [S[(S.RUN == r) & (S.SEED == 5101)].WD_SCC.iloc[0] for r in R] + K.WD_SCC.tolist()
rho, p = spearmanr(ep, wd)
summ = dict(n_runs=15, spearman_best_epoch_vs_within_drug=rho, p=p, epoch1_runs=[x for x, e in zip(wd, ep) if e == 1], later_runs=[x for x, e in zip(wd, ep) if e > 1],
            secondary_minus_primary_within_drug=(K.SEC_WD_SCC - K.WD_SCC).tolist(), secondary_minus_primary_rmse=(K.SEC_RMSE - K.RMSE).tolist())
json.dump(summ, open(OUT + "P8B_SUMMARY.json", "w"), indent=2, default=float)
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False)); print(C.round(3).to_string(index=False)); print(K.round(3).to_string(index=False)); print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3)))
