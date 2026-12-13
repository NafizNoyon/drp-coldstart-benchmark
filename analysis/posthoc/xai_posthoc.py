"""Robust pathway consensus (Supplementary Table S24) and drug case studies (Table S25), post hoc, from the archived
integrated-gradients outputs of the Kaggle cell E10 (NAFIZ_E10_EXPLAINABILITY.zip, 79 MB, deposited on Zenodo only).
Usage: python xai_posthoc.py /path/to/unzipped/NAFIZ_E10_EXPLAINABILITY

Consensus: pathways ranked by global importance (mean |IG|) in each of the 5 runs; the 25 pathways with the lowest median
rank are listed (ties by matrix index) with the number of runs in which they are in the top 5% (rank <= 106 of 2,123).
Pathway names: full table exported by the Kaggle cell E10R. Names come from the union of the per-run top-30 lists.
Case studies: per pair, share of |IG| on the pathway set divided by the set's share under uniform attribution; averaged over
each drug's explained pairs in all runs; drugs without a GDSC putative-target annotation are excluded (195 remain). One-sided Mann-Whitney test, target-class drugs vs all other drugs; Holm over 3 sets.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "analysis" / "review1")); from common import holm
E10 = Path(sys.argv[1]); OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
Z = {r: np.load(E10 / r / "E10_PAIR_PATHWAY_IG.npz") for r in RUNS}
NP = Z[RUNS[0]]["global_importance"].shape[0]; TOP = int(np.floor(0.05 * NP))
names = pd.read_csv(REPO / "data/gdsc2/E10R/E10R_PATHWAY_NAMES.csv").set_index("PATHWAY_MATRIX_INDEX").PATHWAY_NAME  # all 2,123 (E10R)

# ---- consensus
R = np.stack([(-Z[r]["global_importance"].astype(np.float64)).argsort(kind="stable").argsort() + 1 for r in RUNS], 1)
C = pd.DataFrame(R, columns=["SR1", "SR2", "SR3", "Scaffold", "Cell"])
C["MEDIAN"] = np.median(R, 1).astype(int); C["RUNS_TOP5"] = (R <= TOP).sum(1)
C["PATHWAY"] = [names.get(i, "(not in any top-30 list)") for i in C.index]
C = C.rename_axis("PATHWAY_MATRIX_INDEX").reset_index().sort_values(["MEDIAN", "PATHWAY_MATRIX_INDEX"]).head(25)
C.to_csv(OUT / "XAI_CONSENSUS.csv", index=False)

# ---- case studies
SETS = {"ERBB2": [1451, 1422, 428, 102], "NTRK2": [1638, 1639], "MET": [1243, 1469, 1470, 1471]}
rows = []
for r in RUNS:
    pr = pd.read_csv(E10 / r / "E10_PAIRS.csv"); a = Z[r]["abs_ig"].astype(np.float64); tot = a.sum(1)
    for s, ix in SETS.items():
        pr[s] = a[:, ix].sum(1) / tot / (len(ix) / NP)
    rows.append(pr[["DRUG_PARENT_INCHIKEY"] + list(SETS)])
S = pd.concat(rows).groupby("DRUG_PARENT_INCHIKEY").mean()
D = pd.read_csv(REPO / "data/gdsc2/11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv", usecols=["DRUG_NAME_GDSC", "GDSC_PUTATIVE_TARGET", "GDSC_PATHWAY_NAME", "frozen_parent_inchikey"])
D = D.dropna(subset=["frozen_parent_inchikey"]).drop_duplicates("frozen_parent_inchikey").set_index("frozen_parent_inchikey")
S = S.join(D, how="inner").dropna(subset=["GDSC_PUTATIVE_TARGET"])  # 195 drugs with a GDSC target annotation
CLASS = {"ERBB2": S.GDSC_PATHWAY_NAME.eq("EGFR signaling"),
         "NTRK2": S.GDSC_PUTATIVE_TARGET.fillna("").str.contains(r"\bNTRK"),
         "MET": S.GDSC_PUTATIVE_TARGET.fillna("").str.contains(r"\bMET\b")}
tests, cases = [], []
for s in SETS:
    inn = CLASS[s]; pct = S[s].rank(pct=True) * 100
    tests.append(dict(SET=s, N_CLASS=int(inn.sum()), N_OTHER=int((~inn).sum()), MEDIAN_CLASS=S.loc[inn, s].median(),
                      MEDIAN_OTHER=S.loc[~inn, s].median(), P=mannwhitneyu(S.loc[inn, s], S.loc[~inn, s], alternative="greater").pvalue))
    for k in S.index[inn]:
        cases.append(dict(SET=s, DRUG=S.at[k, "DRUG_NAME_GDSC"], TARGET=S.at[k, "GDSC_PUTATIVE_TARGET"], SCORE=S.at[k, s], PERCENTILE=pct[k]))
T = pd.DataFrame(tests); T["P_HOLM"] = holm(T.P)
T.to_csv(OUT / "XAI_CASE_TESTS.csv", index=False)
pd.DataFrame(cases).sort_values(["SET", "SCORE"], ascending=[True, False]).to_csv(OUT / "XAI_CASES.csv", index=False)
print(len(S), "drugs"); print(T.round(4).to_string(index=False)); print(pd.DataFrame(cases).round(2).to_string(index=False))
