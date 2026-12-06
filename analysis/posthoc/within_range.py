"""Within-assay-range sensitivity (Supplementary Tables S11-S13), re-run from the archived predictions.

Test pairs are linked to the STEP12 response table by (parent drug, ln IC50 rounded to 6 decimals), keeping unique matches.
The archived prediction file stores drug row indices, not drug identifiers, so each drug row is first mapped to its STEP12
parent group by the ln IC50 values it shares with that group (rows with <5% of values shared are left unmapped).
This mapping links 13,021 cell-blind pairs instead of the 13,020 in Table S11; the within-range subsets, and so all
values in Tables S12-S13, are identical. Then: RMSE with two-way cluster-bootstrap CIs and PPG-DRN-minus-other paired differences (B = 2000, seed 20261103),
Holm within the 6 strict-mean and within the 30 per-run comparisons.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "review1"))
from common import load, holm, RUNS, MODELS
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
B, SEED = 2000, 20261103  # seed of the within-range protocol (recovered by matching the archived intervals)

W, _ = load()
S = pd.read_csv(REPO / "data/gdsc2/STEP12/step12_gdsc_response_quality_policy_freeze/tables/12_PRIMARY_STRICT_IDENTITY_RESPONSE_MASTER.csv.gz",
                usecols=["canonical_parent_group_id", "TARGET_LN_IC50", "WITHIN_RANGE_SENSITIVITY_INCLUDED"])
S["K"] = S.TARGET_LN_IC50.round(6); W["K"] = W.Y_TRUE.round(6)

# drug row -> STEP12 parent group
m = W[["DRUG_PARENT_ROW", "K"]].drop_duplicates().merge(S[["canonical_parent_group_id", "K"]].drop_duplicates(), on="K")
vote = (m.groupby(["DRUG_PARENT_ROW", "canonical_parent_group_id"]).size().reset_index(name="n")
          .sort_values(["n", "canonical_parent_group_id"]).groupby("DRUG_PARENT_ROW").tail(1))
vote["frac"] = vote.n / vote.DRUG_PARENT_ROW.map(W.groupby("DRUG_PARENT_ROW").K.nunique())
vote = vote[vote.frac >= 0.05]
W["G"] = W.DRUG_PARENT_ROW.map(dict(zip(vote.DRUG_PARENT_ROW, vote.canonical_parent_group_id)))

# unique links and within-range flag
agg = S.groupby(["canonical_parent_group_id", "K"]).agg(CNT=("K", "size"), WR=("WITHIN_RANGE_SENSITIVITY_INCLUDED", "first")).reset_index()
W = W.merge(agg, left_on=["G", "K"], right_on=["canonical_parent_group_id", "K"], how="left")
W["LINKED"] = W.CNT == 1; W["WITHIN"] = W.LINKED & (W.WR == True)

NAME = dict(zip(RUNS, ["Strict R1", "Strict R2", "Strict R3", "Scaffold R1", "Cell-blind R1"]))
link = [dict(RUN=NAME[r], TEST_PAIRS=int((W.RUN == r).sum()), LINKED=int(W[W.RUN == r].LINKED.sum()),
             WITHIN_RANGE=int(W[W.RUN == r].WITHIN.sum())) for r in RUNS]
pd.DataFrame(link).to_csv(OUT / "WR_LINKAGE.csv", index=False)

rng = np.random.default_rng(SEED); BOOT, RM, rows = {}, {}, []
for r in RUNS:
    d = W[(W.RUN == r) & W.WITHIN].reset_index(drop=True)
    du, di = np.unique(d.DRUG_PARENT_ROW, return_inverse=True); cu, ci = np.unique(d.PATHWAY_CELL_ROW, return_inverse=True)
    dw = rng.multinomial(len(du), np.ones(len(du)) / len(du), size=B); cw = rng.multinomial(len(cu), np.ones(len(cu)) / len(cu), size=B)
    w = (dw[:, di] * cw[:, ci]).astype(float); y = d.Y_TRUE.to_numpy()
    BOOT[r] = {mm: np.sqrt((w * (d[mm].to_numpy() - y) ** 2).sum(1) / w.sum(1)) for mm in MODELS}
    for mm in MODELS:
        RM[(mm, r)] = float(np.sqrt(np.mean((d[mm].to_numpy() - y) ** 2)))
        rows.append(dict(RUN=NAME[r], MODEL=mm, PAIRS=len(d), DRUGS=len(du), CELLS=len(cu), RMSE=RM[(mm, r)],
                         CI_LO=np.percentile(BOOT[r][mm], 2.5), CI_HI=np.percentile(BOOT[r][mm], 97.5)))
pd.DataFrame(rows).to_csv(OUT / "WR_METRICS.csv", index=False)

def comp(o, runs, scope):
    db = np.mean([BOOT[r]["PPG_DRN"] - BOOT[r][o] for r in runs], axis=0)
    pt = np.mean([RM[("PPG_DRN", r)] - RM[(o, r)] for r in runs])
    p = min(max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1 / B), 1.0)
    lo, hi = np.percentile(db, [2.5, 97.5])
    return dict(SCOPE=scope, OTHER=o, DELTA=pt, CI_LO=lo, CI_HI=hi, P=p)
others = [o for o in MODELS if o != "PPG_DRN"]
SM = pd.DataFrame([comp(o, RUNS[:3], "Strict mean") for o in others]); SM["P_HOLM"] = holm(SM.P)
PR = pd.DataFrame([comp(o, [r], NAME[r]) for r in RUNS for o in others]); PR["P_HOLM"] = holm(PR.P)
T = pd.concat([SM, PR], ignore_index=True)
sig = (T.P_HOLM < 0.05) & ((T.CI_HI < 0) | (T.CI_LO > 0))
T["VERDICT"] = np.where(sig & (T.DELTA < 0), "better", np.where(sig & (T.DELTA > 0), "worse", "not distinguishable"))
T.to_csv(OUT / "WR_PAIRED.csv", index=False)
print(pd.DataFrame(link).to_string(index=False)); print(T.round(3).head(8).to_string(index=False))
