"""Q1-016 (post hoc): ranking on the external ChEMBL 33 cohort by chemical similarity to the 215 training drugs, separated into
pooled, drug-level and within-drug ranking, with compound-clustered bootstrap CIs (B = 2000, seed 20261210).

Pooled SCC: all pairs in the bin. Drug-level SCC: compound-mean observed versus compound-mean predicted ln IC50.
Within-drug SCC: mean over compounds with >= 5 external cell lines (ranking cell lines for one compound).
Bins of maximum Tanimoto similarity as in Fig. 6 (Morgan radius 2, 1,024 bits).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "data" / "external"; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
E = pd.read_parquet(D / "E09_2/E09_2_EVALUATED_PAIRS.parquet")
S = pd.read_csv(D / "E09_3/E09_3_EXTERNAL_DRUG_SIMILARITY.csv")[["DRUG_PARENT_INCHIKEY", "MAX_TANIMOTO_TO_SOURCE"]]
E = E.merge(S, on="DRUG_PARENT_INCHIKEY", validate="many_to_one")
BINS = [(-1, 0.2, "<0.2"), (0.2, 0.3, "0.2-0.3"), (0.3, 0.4, "0.3-0.4"), (0.4, 0.5, "0.4-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 2, ">0.7")]
x = E.MAX_TANIMOTO_TO_SOURCE   # same bins as E09_3: left-closed, except that 0.7 itself falls in 0.5-0.7
E["BIN"] = np.select([x < 0.2, x < 0.3, x < 0.4, x < 0.5, x <= 0.7], ["<0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.7"], ">0.7")
MOD = {"PPG-DRN (ensemble)": "PRED_PPG_DRN_ENSEMBLE", "XGBoost": "PRED_XGBOOST", "Ridge": "PRED_RIDGE", "Cell-line mean": "PRED_CELL_MEAN"}
Y = "EXTERNAL_LN_IC50_uM"; B = 2000; rng = np.random.default_rng(20261210); rows = []
def spear_w(y, p, w):  # weighted Spearman (ranks of the observed data, weights = resampling counts)
    ry, rp = rankdata(y), rankdata(p); sw = w.sum(1, keepdims=True)
    my, mp = (w * ry).sum(1, keepdims=True) / sw, (w * rp).sum(1, keepdims=True) / sw
    return (w * (ry - my) * (rp - mp)).sum(1) / np.sqrt((w * (ry - my) ** 2).sum(1) * (w * (rp - mp) ** 2).sum(1))
for _, _, b in BINS:
    d = E[E.BIN == b]; comp, ci = np.unique(d.DRUG_PARENT_INCHIKEY, return_inverse=True); nc = len(comp)
    wc = rng.multinomial(nc, np.ones(nc) / nc, size=B)            # compound resampling counts
    g = d.groupby("DRUG_PARENT_INCHIKEY")
    dm = g[[Y] + list(MOD.values())].mean().loc[comp]; ncell = g.size().loc[comp].to_numpy()
    keep = ncell >= 5
    for name, col in MOD.items():
        pooled = spearmanr(d[Y], d[col])[0]
        pb = np.concatenate([spear_w(d[Y].to_numpy(), d[col].to_numpy(), wc[k:k + 50][:, ci].astype(np.float32)) for k in range(0, B, 50)])
        lvl = spearmanr(dm[Y], dm[col])[0]; lb = spear_w(dm[Y].to_numpy(), dm[col].to_numpy(), wc.astype(float))
        wd = np.array([spearmanr(x[Y], x[col])[0] if x[col].std() > 0 and x[Y].std() > 0 else np.nan for _, x in g if len(x) >= 5])
        wdk = pd.Series([k for k, x in g if len(x) >= 5]); idx = np.searchsorted(comp, wdk.to_numpy())
        wv = wc[:, idx].astype(float); ok = ~np.isnan(wd)
        wdb = (wv[:, ok] * wd[ok]).sum(1) / np.maximum(wv[:, ok].sum(1), 1)
        rows.append(dict(BIN=b, MODEL=name, PAIRS=len(d), COMPOUNDS=nc, COMPOUNDS_GE5_CELLS=int(ok.sum()),
                         POOLED_SCC=pooled, POOLED_LO=np.nanpercentile(pb, 2.5), POOLED_HI=np.nanpercentile(pb, 97.5),
                         DRUG_LEVEL_SCC=lvl, DL_LO=np.nanpercentile(lb, 2.5), DL_HI=np.nanpercentile(lb, 97.5),
                         WITHIN_DRUG_SCC=np.nanmean(wd), WD_LO=np.nanpercentile(wdb, 2.5), WD_HI=np.nanpercentile(wdb, 97.5)))
T = pd.DataFrame(rows); T.to_csv(OUT / "EXT_SIMILARITY_RANKING.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
