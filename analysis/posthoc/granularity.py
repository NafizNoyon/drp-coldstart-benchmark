"""Ranking granularity (Supplementary Tables S14 and S15), re-run from the archived predictions.

Within-drug SCC: mean Spearman correlation across drugs with >= 10 test cell lines. Within-cell SCC: mean across cell lines
with >= 10 test drugs. Drug-level SCC: Spearman correlation of drug-mean observed and predicted responses.
Bootstrap (B = 2000, one generator seeded 20261104, three index draws per run in this order): drugs for within-drug,
cell lines for within-cell, drugs for drug-level. The same indices are used for every model, so differences are paired.
Paired differences (PPG-DRN minus each model, within-drug SCC): Holm within the 5 strict-mean and within the 25 per-run tests.
Note: within-drug and within-cell intervals and all paired differences reproduce the archived tables exactly; the original
drug-level interval procedure was not archived, and the drug-level intervals here (Spearman on the resampled drug means)
differ from the first version of Table S14 in the second or third decimal.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "review1"))
from common import load, holm, RUNS
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
B, SEED, MIN_N = 2000, 20261104, 10
LM = ["RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
NAME = dict(zip(RUNS, ["Strict R1", "Strict R2", "Strict R3", "Scaffold R1", "Cell-blind R1"]))
W, _ = load()

def per_group(d, m, key):
    return np.array([spearmanr(g.Y_TRUE, g[m])[0] for _, g in d.groupby(key)
                     if len(g) >= MIN_N and g[m].std() > 0 and g.Y_TRUE.std() > 0])

rng = np.random.default_rng(SEED); rows, WD = [], {}
for r in RUNS:
    d = W[W.RUN == r]
    nd, nc = len(per_group(d, "RIDGE", "DRUG_PARENT_ROW")), len(per_group(d, "RIDGE", "PATHWAY_CELL_ROW"))
    dm_all = d.groupby("DRUG_PARENT_ROW")[["Y_TRUE"] + LM].mean().to_numpy(); n3 = len(dm_all)
    ix_d, ix_c, ix_l = rng.integers(0, nd, (B, nd)), rng.integers(0, nc, (B, nc)), rng.integers(0, n3, (B, n3))
    for k, m in enumerate(LM):
        v, cv = per_group(d, m, "DRUG_PARENT_ROW"), per_group(d, m, "PATHWAY_CELL_ROW")
        assert len(v) == nd and len(cv) == nc
        y, p = dm_all[:, 0], dm_all[:, 1 + k]
        lvl = np.array([spearmanr(y[i], p[i])[0] for i in ix_l])
        WD[(r, m)] = (v.mean(), v[ix_d].mean(1))
        rows.append(dict(RUN=NAME[r], MODEL=m, WITHIN_DRUG=v.mean(), WD_LO=np.percentile(v[ix_d].mean(1), 2.5), WD_HI=np.percentile(v[ix_d].mean(1), 97.5),
                         WITHIN_CELL=cv.mean(), WC_LO=np.percentile(cv[ix_c].mean(1), 2.5), WC_HI=np.percentile(cv[ix_c].mean(1), 97.5),
                         DRUG_LEVEL=spearmanr(y, p)[0], DL_LO=np.nanpercentile(lvl, 2.5), DL_HI=np.nanpercentile(lvl, 97.5)))
pd.DataFrame(rows).to_csv(OUT / "GRAN_METRICS.csv", index=False)

def comp(o, runs, scope):
    db = np.mean([WD[(r, "PPG_DRN")][1] - WD[(r, o)][1] for r in runs], axis=0)
    pt = np.mean([WD[(r, "PPG_DRN")][0] - WD[(r, o)][0] for r in runs])
    p = min(max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1 / B), 1.0)
    lo, hi = np.percentile(db, [2.5, 97.5])
    return dict(SCOPE=scope, OTHER=o, DELTA=pt, CI_LO=lo, CI_HI=hi, P=p)
others = LM[:-1]
SM = pd.DataFrame([comp(o, RUNS[:3], "Strict mean") for o in others]); SM["P_HOLM"] = holm(SM.P)
PR = pd.DataFrame([comp(o, [r], NAME[r]) for r in RUNS for o in others]); PR["P_HOLM"] = holm(PR.P)
T = pd.concat([SM, PR], ignore_index=True)
sig = (T.P_HOLM < 0.05) & ((T.CI_HI < 0) | (T.CI_LO > 0))
T["VERDICT"] = np.where(sig & (T.DELTA > 0), "better", np.where(sig & (T.DELTA < 0), "worse", "not distinguishable"))
T.to_csv(OUT / "GRAN_PAIRED.csv", index=False)
print("granularity done")
