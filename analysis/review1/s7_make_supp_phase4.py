"""Supplementary Section S16 (Review 1, Phase 4): Tables S36-S39 from P5/P6 outputs."""
import pandas as pd, numpy as np
from common import OUT
T = pd.read_csv(OUT + "P6_CLASSICAL_15_RUNS.csv"); N = pd.read_csv(OUT + "P5_NAIVE_BASELINE_COMPARISONS.csv"); NB = pd.read_csv(OUT + "P5_NAIVE_BASELINES.csv")
C = pd.read_csv(OUT + "P6_PPG_VS_TUNED.csv"); DD = pd.read_csv(OUT + "P6_STRICT_MEAN_VS_GLOBAL.csv")
f3 = lambda x: f"{x:.3f}"; sg = lambda x: f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$")
ci = lambda lo, hi: f"[{lo:.2f}, {hi:.2f}]".replace("-", "$-$")
ci2 = lambda lo, hi: f"[{lo:.2f},{hi:.2f}]"
pp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
RUN = {"SCAFFOLD_DRUG_BLIND": "Scaffold", "CELL_BLIND": "Cell-blind", "STRICT_DOUBLE_BLIND": "Strict"}
def rname(s):
    if s.startswith("STRICT_MEAN"): return "Strict mean R" + s.split("_R")[1]
    a, r = s.rsplit("_R", 1); return f"{RUN[a]} R{r}"
L = [r"\section{Classical replicates, natural baselines and re-tuned classical models (post hoc)}\label{sec:phase4}",
     r"All analyses in this section were added after the test sets had been read. The archived classical predictions (ridge with $\alpha=0.1$ and XGBoost with fixed settings) are unchanged. The re-tuned models were fitted in a separate locked run: for each of the 15 classical runs the ridge penalty was chosen from $\{0.01, 0.1, 1, 10, 100, 1000, 10000\}$ and XGBoost from 12 configurations (maximum depth 4, 6 or 8; minimum child weight 1 or 10; learning rate 0.03 or 0.1; up to 3,000 trees with early stopping after 50 rounds), in both cases by validation RMSE only. Their test predictions were hashed before any test label was compared with them, and the refitted ridge with $\alpha=0.1$ reproduced the archived ridge predictions exactly. The drug-mean and cell-line-mean predictors are the training means of the test drug or test cell line; in the strict setting both equal the global mean. Intervals come from the two-way cluster bootstrap ($B=2000$; seeds 20261206--20261208); the strict means average the replicate-level bootstrap distributions.", ""]
# ---- Table S36
L += [r"\begingroup\scriptsize\setlength{\tabcolsep}{2.2pt}", r"\begin{longtable}{lrrcccccc}",
      r"\caption{\textbf{All 15 classical runs.} Test RMSE (ln\,\textmu M) with two-way cluster-bootstrap 95\% CIs. Natural mean: drug mean in the cell-blind runs, cell-line mean in the scaffold runs, global mean in the strict runs. The strict means over replicates 1--3 and 1--5 cover 58 and 86 distinct test drugs.}\label{tab:classical15}\\",
      r"\toprule Run & Drugs & Cells & Global mean & Natural mean & Ridge & Ridge (tuned) & XGBoost & XGBoost (tuned) \\ \midrule \endfirsthead",
      r"\toprule Run & Drugs & Cells & Global mean & Natural mean & Ridge & Ridge (tuned) & XGBoost & XGBoost (tuned) \\ \midrule \endhead"]
order = [f"{s}_R{r}" for s in ["STRICT_DOUBLE_BLIND", "SCAFFOLD_DRUG_BLIND", "CELL_BLIND"] for r in range(1, 6)] + ["STRICT_MEAN_R1-3", "STRICT_MEAN_R1-5"]
for s in order:
    g = T[T.SPLIT == s].set_index("MODEL"); nat = "DRUG_MEAN" if s.startswith("CELL") else "CELL_MEAN" if s.startswith("SCAFFOLD") else "GLOBAL_MEAN"
    cell = lambda m: f"{f3(g.at[m,'RMSE'])} {ci2(g.at[m,'CI_LO'], g.at[m,'CI_HI'])}"
    if s == "STRICT_MEAN_R1-3": L.append(r"\midrule")
    L.append(f"{rname(s)} & {int(g.DRUGS.iloc[0])} & {int(g.CELLS.iloc[0])} & " + " & ".join(cell(m) for m in ["GLOBAL_MEAN", nat, "RIDGE", "RIDGE_TUNED", "XGBOOST", "XGBOOST_TUNED"]) + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
# ---- Table S37
L += [r"\begingroup\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{longtable}{llrcrrl}",
      r"\caption{\textbf{Models versus natural baselines.} RMSE difference (model minus baseline; negative favours the model) with paired two-way cluster-bootstrap 95\% CIs; Holm correction over the 12 comparisons. Baselines: cell-line mean in scaffold replicate 1 (RMSE " + f3(NB.RMSE[0]) + ", " + ci(NB.CI_LO[0], NB.CI_HI[0]) + "; mean within-drug SCC " + f3(NB.WITHIN_DRUG_SCC[0]) + "), drug mean in cell-blind replicate 1 (RMSE " + f3(NB.RMSE[1]) + ", " + ci(NB.CI_LO[1], NB.CI_HI[1]) + "; drug-level SCC " + f3(NB.DRUG_LEVEL_SCC[1]) + r").}\label{tab:naive}\\",
      r"\toprule Run & Model & $\Delta$RMSE & 95\% CI & $P$ & Holm $P$ & Verdict \\ \midrule \endfirsthead", r"\toprule Run & Model & $\Delta$RMSE & 95\% CI & $P$ & Holm $P$ & Verdict \\ \midrule \endhead"]
for _, r in N.iterrows():
    v = r.VERDICT.replace("baseline", "baseline")
    L.append(f"{r.SETTING} & {r.MODEL} & {sg(r.DELTA)} & {ci(r.CI_LO, r.CI_HI)} & {pp(r.P)} & {r.P_HOLM:.3f} & " + (r"\textbf{" + v + "}" if v != "not distinguishable" else v) + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
# ---- Table S38
L += [r"\begingroup\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{longtable}{llrcrrl}",
      r"\caption{\textbf{Paired comparisons with the re-tuned classical models.} Top: \ppg\ minus re-tuned ridge and minus tuned XGBoost on the five matched runs and the strict mean (Holm over 12). Bottom: classical models minus the global mean, strict mean over replicates 1--3 (58 drugs) and 1--5 (86 drugs; Holm over 8).}\label{tab:tuned}\\",
      r"\toprule Scope & Comparison & $\Delta$RMSE & 95\% CI & $P$ & Holm $P$ & Verdict \\ \midrule \endfirsthead", r"\toprule Scope & Comparison & $\Delta$RMSE & 95\% CI & $P$ & Holm $P$ & Verdict \\ \midrule \endhead"]
sc = lambda s: s if s == "Strict mean" else rname(s)
for _, r in C.iterrows():
    L.append(f"{sc(r.SCOPE)} & \\ppg\\ $-$ {r.OTHER} & {sg(r.DELTA)} & {ci(r.CI_LO, r.CI_HI)} & {pp(r.P)} & {r.P_HOLM:.3f} & " + (r"\textbf{" + r.VERDICT + "}" if r.VERDICT != "not distinguishable" else r.VERDICT) + r" \\")
L.append(r"\midrule")
MN = {"RIDGE": "Ridge", "XGBOOST": "XGBoost", "RIDGE_TUNED": "Ridge (re-tuned)", "XGBOOST_TUNED": "XGBoost (tuned)"}
for _, r in DD.iterrows():
    L.append(f"{r.SCOPE.replace('R1-', 'R1--')} & {MN[r.MODEL]} $-$ global mean & {sg(r.DELTA_VS_GLOBAL_MEAN)} & {ci(r.CI_LO, r.CI_HI)} & {pp(r.P)} & {r.P_HOLM:.3f} & not distinguishable" + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
# ---- Table S39
L += [r"\begingroup\footnotesize", r"\begin{longtable}{lrlr}",
      r"\caption{\textbf{Hyperparameters selected on validation data.} The ridge penalty reached the largest grid value in 12 of 15 runs, but validation RMSE changed by at most 0.06 across the grid. XGBoost configuration: maximum depth / minimum child weight / learning rate; trees = boosting rounds kept by early stopping.}\label{tab:tunedhp}\\",
      r"\toprule Run & Ridge $\alpha$ & XGBoost configuration & Trees \\ \midrule \endfirsthead", r"\toprule Run & Ridge $\alpha$ & XGBoost configuration & Trees \\ \midrule \endhead"]
import itertools
GRID = list(itertools.product([4, 6, 8], [1, 10], [0.03, 0.1]))
for s in order[:15]:
    g = T[(T.SPLIT == s) & (T.MODEL == "XGBOOST_TUNED")].iloc[0]; d, w, lr = GRID[int(g.XGB_CONFIG)]
    L.append(f"{rname(s)} & {g.RIDGE_ALPHA:g} & {d} / {w} / {lr} & {int(g.XGB_TREES)}" + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
open(OUT + "supp_S16_phase4.tex", "w").write("\n".join(L)); print("written", len(L), "lines")
