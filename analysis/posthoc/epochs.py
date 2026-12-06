"""Selected epoch, within-drug ranking and validation curves for the 20 PPG-DRN test runs (Supplementary Table S16; exploratory).

Within-drug SCC: mean Spearman correlation over drugs with >= 10 test cell lines, from the archived TEST_PREDICTIONS.csv.
Rise after best: mean validation RMSE over the epochs after the selected epoch minus the validation RMSE at that epoch.
Median step change: median absolute change in validation RMSE between consecutive epochs (TRAINING_HISTORY.csv; validation only).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "data" / "ppg_drn"
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
VAR = [("Full model", None), ("Expression only", "EXPRESSION_ONLY"), ("Expression + mutation", "EXPRESSION_PLUS_DAMAGING"),
       ("No pathway attention", "NO_PATHWAY_MODULE"), ("Fingerprint instead of graph", "NO_DRUG_GRAPH"), ("No target prior", "NO_TARGET_PRIOR")]
RUNS = [("Strict R1", "STRICT_DOUBLE_BLIND_R1"), ("Strict R2", "STRICT_DOUBLE_BLIND_R2"), ("Strict R3", "STRICT_DOUBLE_BLIND_R3"),
        ("Scaffold R1", "SCAFFOLD_DRUG_BLIND_R1"), ("Cell-blind R1", "CELL_BLIND_R1")]
rows = []
for rn, r in RUNS:
    for vn, v in VAR:
        if v is not None and not r.startswith("STRICT"): continue
        base = D / "full" / r if v is None else D / "ablations" / v / r
        pr = pd.read_csv(base / "TEST_PREDICTIONS.csv"); col = "Y_PRED_FULL" if v is None else "Y_PRED"
        y = "Y_TRUE_LN_IC50" if "Y_TRUE_LN_IC50" in pr else "Y_TRUE"
        wd = np.mean([spearmanr(g[y], g[col])[0] for _, g in pr.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[col].std() > 0])
        rc = json.loads((base / "RUN_COMPLETE.json").read_text()); h = pd.read_csv(base / "TRAINING_HISTORY.csv")
        be = int(rc["best_epoch"]); v_best = h.loc[h.epoch == be, "val_rmse"].iloc[0]
        rows.append(dict(RUN=rn, VARIANT=vn, BEST_EPOCH=be, EPOCHS_RUN=int(rc["epochs_run"]), WITHIN_DRUG_SCC=wd,
                         RISE_AFTER_BEST=h.loc[h.epoch > be, "val_rmse"].mean() - v_best, MEDIAN_STEP=np.median(np.abs(np.diff(h.val_rmse)))))
T = pd.DataFrame(rows); T.to_csv(OUT / "EPOCHS.csv", index=False)
rho, p = spearmanr(T.BEST_EPOCH, T.WITHIN_DRUG_SCC)
st = T[T.RUN.str.startswith("Strict")]; e1 = st[st.BEST_EPOCH == 1].WITHIN_DRUG_SCC; later = st[st.BEST_EPOCH > 1].WITHIN_DRUG_SCC  # strict runs only
summ = dict(spearman_all_20=rho, p_all_20=p,
            within_replicate={rn: spearmanr(g.BEST_EPOCH, g.WITHIN_DRUG_SCC)[0] for rn, g in st.groupby("RUN")},
            epoch1_n=len(e1), epoch1_range=[e1.min(), e1.max()], later_n=len(later), later_range=[later.min(), later.max()],
            mannwhitney_p_post_hoc=mannwhitneyu(e1, later, alternative="two-sided").pvalue)
json.dump(summ, open(OUT / "EPOCHS_SUMMARY.json", "w"), indent=2, default=float)
print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 4)))
