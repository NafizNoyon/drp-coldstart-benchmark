"""Q1-027 (post hoc): positive controls on CTRPv2 showing that the AUC label is learnable when drugs or cell lines are seen.

Labels are built exactly as in c3_reproduce.py (CurveCurator AUC, averaged per parent drug x cell line).
Settings, five repeats each:
  random   - 10% of all pairs held out at random (seed 20261211 + repeat); drugs and cell lines seen in training.
  cellblind- the 72 test cell lines of strict replicate k held out with all drugs; every test drug is seen in training.
Predictors fitted on training pairs only: global mean, drug mean, cell-line mean and the additive model
drug mean + cell-line mean - global mean (each falls back to the global mean for an unseen entity).
Reported: RMSE / SD of the training labels (as in Table S30), pooled SCC and within-drug SCC (drugs with >= 5 test cells).
Usage: python positive_control.py /path/to/CTRPv2.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; BASE = HERE.parents[1] / "data" / "ctrp" / "NAFIZ_CTRP"; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
F_RESP = Path(sys.argv[1])
pairs = pd.read_parquet(BASE / "C0/CTRP_C0_PAIRS.parquet").sort_values("CTRP_PAIR_INDEX").reset_index(drop=True)
drugs = pd.read_csv(BASE / "C0/CTRP_C0_DRUGS.csv", usecols=["pubchem_id", "PARENT_INCHIKEY"], dtype=str)
cells = pd.read_csv(BASE / "C0/CTRP_C0_CELLS.csv").dropna(subset=["PATHWAY_CELL_ROW"])
r = pd.read_csv(F_RESP, usecols=["cellosaurus_id", "pubchem_id", "AUC_curvecurator"], dtype={"pubchem_id": str}, low_memory=False)
r["pubchem_id"] = r.pubchem_id.str.strip().str.replace(r"\.0$", "", regex=True)
r["PATHWAY_CELL_ROW"] = r.cellosaurus_id.astype(str).str.strip().map(dict(zip(cells.cellosaurus_id.astype(str), cells.PATHWAY_CELL_ROW.astype(int))))
r["PARENT_INCHIKEY"] = r.pubchem_id.map(dict(zip(drugs.pubchem_id, drugs.PARENT_INCHIKEY)))
r = r.dropna(subset=["PATHWAY_CELL_ROW", "PARENT_INCHIKEY"]); r["AUC_curvecurator"] = pd.to_numeric(r.AUC_curvecurator, errors="coerce")
r = r[np.isfinite(r.AUC_curvecurator)]
lab = r.groupby(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]).AUC_curvecurator.mean().rename("Y").reset_index()
lab["PATHWAY_CELL_ROW"] = lab.PATHWAY_CELL_ROW.astype(int)
D = pairs[["CTRP_PAIR_INDEX", "PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]].merge(lab, on=["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]).dropna(subset=["Y"])
SPL = pd.read_parquet(BASE / "C1/CTRP_C1_SPLITS.parquet")
def fit_predict(tr, te):
    g = tr.Y.mean(); dm = tr.groupby("PARENT_INCHIKEY").Y.mean(); cm = tr.groupby("PATHWAY_CELL_ROW").Y.mean()
    pd_ = te.PARENT_INCHIKEY.map(dm).fillna(g).to_numpy(); pc = te.PATHWAY_CELL_ROW.map(cm).fillna(g).to_numpy()
    return {"Global mean": np.full(len(te), g), "Drug mean": pd_, "Cell-line mean": pc, "Additive (drug + cell)": pd_ + pc - g}
def wd(y, p, d):
    x = pd.DataFrame(dict(y=y, p=p, d=d)); v = [spearmanr(s.y, s.p)[0] for _, s in x.groupby("d") if len(s) >= 5 and s.p.std() > 0]
    return float(np.mean(v)) if v else np.nan
rows = []
for k in range(1, 6):
    rng = np.random.default_rng(20261211 + k); te_m = rng.random(len(D)) < 0.10
    test_cells = set(D.merge(SPL[["CTRP_PAIR_INDEX", f"STRICT_R{k}"]], on="CTRP_PAIR_INDEX").query(f"STRICT_R{k} == 'TEST'").PATHWAY_CELL_ROW)
    cb_m = D.PATHWAY_CELL_ROW.isin(test_cells).to_numpy()
    for setting, m in [("Random pairs", te_m), ("Cell-blind", cb_m)]:
        tr, te = D[~m], D[m]; sd = tr.Y.std()
        for name, p in fit_predict(tr, te).items():
            y = te.Y.to_numpy()
            rows.append(dict(SETTING=setting, REPEAT=k, MODEL=name, N_TEST=len(te), TEST_CELLS=te.PATHWAY_CELL_ROW.nunique(),
                             RMSE=float(np.sqrt(np.mean((p - y) ** 2))), RMSE_OVER_TRAIN_SD=float(np.sqrt(np.mean((p - y) ** 2)) / sd),
                             SCC=spearmanr(y, p)[0] if np.std(p) > 0 else np.nan, WITHIN_DRUG_SCC=wd(y, p, te.PARENT_INCHIKEY.to_numpy())))
T = pd.DataFrame(rows); T.to_csv(OUT / "CTRP_POSITIVE_CONTROL.csv", index=False)
S = T.groupby(["SETTING", "MODEL"])[["RMSE_OVER_TRAIN_SD", "SCC", "WITHIN_DRUG_SCC"]].agg(["mean", "min", "max"]).round(3)
S.to_csv(OUT / "CTRP_POSITIVE_CONTROL_SUMMARY.csv"); print(S.to_string())
