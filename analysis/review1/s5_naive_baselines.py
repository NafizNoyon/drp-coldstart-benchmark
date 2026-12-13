"""Q1-011: natural naive baselines, added after unblinding (post hoc; archived 23B2 predictions, no retraining).

Drug mean (training mean response of the drug) is defined only in the cell-blind setting, where every test drug was seen;
cell-line mean only in the scaffold drug-blind setting, where every test cell line was seen. In the strict setting both fall
back to the global mean, and an additive drug + cell model reduces to one of the two means in the other settings.
For each model: RMSE minus the natural baseline (two-way cluster bootstrap, B = 2000, seed 20261206, paired), Holm over the
12 comparisons (6 models x 2 settings). Also within-drug SCC of the cell-line mean in scaffold and drug-level SCC of the
drug mean in cell-blind.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import load, weights, wrmse, holm, pboot, OUT, NICE
W, rm = load()
rng = np.random.default_rng(20261206); B = 2000
LM = ["RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
rows, metr = [], []
for run, base, lab in [("SCAFFOLD_DRUG_BLIND_R1", "CELL_MEAN", "Scaffold R1"), ("CELL_BLIND_R1", "DRUG_MEAN", "Cell-blind R1")]:
    d = W[W.RUN == run].reset_index(drop=True); y = d.Y_TRUE.to_numpy()
    w = weights(d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B, rng)
    bb = wrmse(w, y, d[base].to_numpy()); r0 = float(np.sqrt(np.mean((d[base] - y) ** 2)))
    wd = np.mean([spearmanr(g.Y_TRUE, g[base])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[base].std() > 0]) if base == "CELL_MEAN" else np.nan
    dm = d.groupby("DRUG_PARENT_ROW")[["Y_TRUE", base]].mean()
    metr.append(dict(SETTING=lab, BASELINE=NICE[base], RMSE=r0, CI_LO=np.percentile(bb, 2.5), CI_HI=np.percentile(bb, 97.5),
                     WITHIN_DRUG_SCC=wd, DRUG_LEVEL_SCC=spearmanr(dm.Y_TRUE, dm[base])[0] if base == "DRUG_MEAN" else np.nan))
    for m in LM:
        db = wrmse(w, y, d[m].to_numpy()) - bb; pt = float(np.sqrt(np.mean((d[m] - y) ** 2))) - r0
        rows.append(dict(SETTING=lab, MODEL=NICE[m], BASELINE=NICE[base], DELTA=pt, CI_LO=np.percentile(db, 2.5), CI_HI=np.percentile(db, 97.5), P=pboot(db)))
T = pd.DataFrame(rows); T["P_HOLM"] = holm(T.P)
sig = (T.P_HOLM < 0.05) & ((T.CI_HI < 0) | (T.CI_LO > 0))
T["VERDICT"] = np.where(sig & (T.DELTA < 0), "better than baseline", np.where(sig & (T.DELTA > 0), "worse than baseline", "not distinguishable"))
T.to_csv(OUT + "P5_NAIVE_BASELINE_COMPARISONS.csv", index=False); pd.DataFrame(metr).to_csv(OUT + "P5_NAIVE_BASELINES.csv", index=False)
print(pd.DataFrame(metr).round(3).to_string(index=False)); print(T.round(3).to_string(index=False))
