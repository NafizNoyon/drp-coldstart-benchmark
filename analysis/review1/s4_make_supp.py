"""Generate Supplementary Section S5 (replacement) and Section S14 (new) from P2 outputs. No hand-typed numbers."""
import pandas as pd, numpy as np, json
from common import NICE, MODELS, OUT
O = OUT; A = pd.read_csv(O + "P2_A_PER_REPLICATE.csv"); SM = pd.read_csv(O + "P2_B_STRICT_MEAN.csv"); V = pd.read_csv(O + "P2_C_VARDECOMP.csv")
G = pd.read_csv(O + "P2_D_POWER_GRID.csv"); DL = pd.read_csv(O + "P2_E_DRUG_LEVEL_SCC_PAIRED.csv"); F = pd.read_csv(O + "P2_F_BOOTSTRAP_CALIBRATION.csv", keep_default_na=False)
C288 = pd.read_csv(O + "P2_G_CELLS_288.csv"); SUM = json.load(open(O + "P2_SUMMARY.json"))
nm = lambda a, b: f"{NICE[a]} vs {NICE[b]}"
PAIRS = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
def longt(cols, caption, label, header, rows, small=True):
    t = [r"\begingroup\small\setlength{\tabcolsep}{3.5pt}" if small else "", r"\begin{longtable}{" + cols + "}", r"\caption{" + caption + "}", r"\label{" + label + r"}\\",
         r"\toprule", header + r" \\", r"\midrule", r"\endfirsthead", r"\toprule", header + r" \\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    return "\n".join(t + rows + [r"\end{longtable}", r"\endgroup" if small else ""]) + "\n"
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:+.3f}"; pc = lambda x: f"{100 * x:.1f}"
med215 = G[G.N_DRUGS == 215].groupby(["A", "B"]).MDE.median()
c288 = C288.RATIO
S5 = [r"\section{Statistical power and variance decomposition}", r"\label{sec:S5}",
 (r"All analyses in this section are post hoc, were specified after the main results and re-analyse the locked test predictions without retraining "
  rf"(seed 20261204; $B=2000$ unless stated). They cover all 21 model pairs. Two estimands are distinguished. The per-replicate estimand is the RMSE difference within one strict replicate (21 test drugs $\times$ 72 cell lines), with the two-way bootstrap of the main analysis. "
  rf"The strict-mean estimand is the mean of the three per-replicate differences. Because the three strict test sets share some drugs and cell lines ({SUM['distinct_strict_test_drugs']} distinct drugs and {SUM['distinct_strict_test_cells']} distinct cell lines in total), its uncertainty was estimated by resampling the union of drugs and the union of cell lines jointly, so that a drug or cell line drawn once receives the same weight in every replicate that contains it; the per-replicate RMSEs were then recomputed with these weights and averaged. "
  r"The inference tables of the main analysis resampled each replicate independently; joint resampling gave slightly larger standard errors (Table~\ref{tab:reqdrugs}). "
  r"The minimum detectable difference (MDE) at 80\% power and two-sided $\alpha=0.05$ is $2.80\times$ the bootstrap standard error (SE) of the paired difference. "
  r"Projections to more than 21 drugs resample drugs with replacement from the 21 observed test drugs ($B=1000$); they assume that these drugs represent the drug population and are extrapolations. "
  rf"Quadrupling the number of resampled cell lines from 72 to 288 changed the SE by a median of {100 * (c288.median() - 1):+.0f}\% (range {100 * (c288.min() - 1):+.0f}\% to {100 * (c288.max() - 1):+.0f}\%, 63 pair-by-replicate comparisons). "
  r"The drug share describes test-set sampling only: it is the variance under drug-only resampling divided by the sum of the variances under drug-only and cell-only resampling, and it does not include variation between training seeds or splits, which was not measured. "
  r"Simulations of the bootstrap's calibration are reported in Section~\ref{sec:S14}."), ""]
rows = []
for a, b in PAIRS:
    v = V[(V.A == a) & (V.B == b)].set_index("RUN").DRUG_SHARE
    rows.append(f"{nm(a, b)} & {pc(v['SR1'])} & {pc(v['SR2'])} & {pc(v['SR3'])} & {pc(v['Scaffold'])} & {pc(v['Cell'])} \\\\")
S5.append(longt("lrrrrr", r"\textbf{Drug share of the drug-plus-cell bootstrap variance} of each paired RMSE difference (\%), all 21 model pairs. In the cell-blind run all drugs are seen in training, and cell-line sampling dominates.",
                "tab:vardec", r"Comparison & Strict R1 & Strict R2 & Strict R3 & Scaffold & Cell-blind", rows))
rows = []
for a, b in PAIRS:
    x = A[(A.A == a) & (A.B == b)].set_index("RUN")
    rows.append(f"{nm(a, b)} & " + " & ".join(f"{f3(x.loc[r, 'DELTA'])} & {f2(x.loc[r, 'MDE'])}" for r in ["SR1", "SR2", "SR3"]) + f" & {f2(med215[(a, b)])} \\\\")
S5.append(longt("lrrrrrrr", r"\textbf{Per-replicate estimand: observed RMSE difference ($\Delta$, ln\,\textmu M; first minus second model) and minimum detectable difference (MDE) in each strict replicate} (21 test drugs $\times$ 72 cell lines). The last column is the median over replicates of the projected MDE with 215 test drugs (extrapolation).",
                "tab:mde", r"Comparison & $\Delta$ R1 & MDE R1 & $\Delta$ R2 & MDE R2 & $\Delta$ R3 & MDE R3 & MDE, 215 drugs", rows))
rows = []
for _, s in SM.iterrows():
    rows.append(f"{nm(s.A, s.B)} & {f3(s.DELTA)} & [{s.CI_LO_JOINT:.3f}, {s.CI_HI_JOINT:.3f}] & {s.P_JOINT:.3f} & {f2(s.MDE_INDEP)} & {f2(s.MDE_JOINT)} \\\\")
S5.append(longt("lrcrrr", rf"\textbf{{Strict-mean estimand}} (mean over the three strict replicates; {SUM['distinct_strict_test_drugs']} distinct test drugs, {SUM['distinct_strict_test_cells']} distinct cell lines). CI and unadjusted bootstrap $P$ from joint resampling of the union of drugs and cell lines; MDE from independent per-replicate resampling (as in the main inference tables) and from joint resampling.",
                "tab:reqdrugs", r"Comparison & $\Delta$ & 95\% CI (joint) & $P$ & MDE (independent) & MDE (joint)", rows))
S14 = [r"%% ---------------------------------------------------------------------", r"\section{Bootstrap calibration and drug-level ranking (post hoc)}", r"\label{sec:S14}",
 (r"\textbf{Calibration.} With 21 drug clusters, percentile intervals from a cluster bootstrap may be too narrow. We simulated test sets of 21 drugs $\times$ 72 cell lines with the density of each strict replicate. "
  r"The errors of two models were written as $e_A=c+s$ and $e_B=c-s$, where the common part $c$ and the model-specific part $s$ each had an intercept, a drug effect, a cell-line effect and a residual, with standard deviations fitted to the errors of \ppg\ and XGBoost in that replicate by an additive two-way decomposition. "
  r"Under the null hypothesis the drug effects of $c$ and $s$ were independent and $s$ had mean zero, so that the population RMSE difference was exactly zero; one null scenario used heavy-tailed drug effects ($t_4$). "
  r"Non-null scenarios kept the fitted intercepts and correlated the drug effects of $c$ and $s$ ($\rho=0.3, 0.6$); the population difference was computed analytically. Each scenario used 2,000 simulated test sets and $B=1000$ bootstrap replicates (seed 20261205). "
  r"We compared the percentile interval with a $t$ interval, $\hat\Delta\pm t_{0.975,\,20}\,\widehat{\mathrm{SE}}$."), ""]
rows = [f"{r.FITTED_ON.replace('SR', 'Strict R')} & {r.SCENARIO.replace('null, heavy-tailed drug effects', 'null, $t_4$ drug effects').replace('rho=', '$\\rho=$')} & {r.POP_DELTA:.3f} & {pc(r.COVERAGE_PERCENTILE)} & {pc(r.COVERAGE_T)} & {pc(r.REJECT_PERCENTILE)} & {pc(r.REJECT_T)} & {r.SE_RATIO:.2f} \\\\" for r in F.itertuples()]
S14.append(longt("llrrrrrr", r"\textbf{Simulated calibration of the two-way cluster bootstrap with 21 drugs.} Coverage of 95\% intervals for the population RMSE difference and rejection rate (interval excluding zero; type I error under the null), for percentile (pct) and $t$ intervals, in percent. True $\Delta$: population RMSE difference. SE ratio: mean bootstrap SE divided by the standard deviation of the estimates across simulated test sets.",
                 "tab:calib", r"Fitted on & Scenario & True $\Delta$ & Cov.\ pct & Cov.\ $t$ & Rej.\ pct & Rej.\ $t$ & SE ratio", rows))
rows = [f"{r.RUN.replace('SR', 'Strict R').replace('Cell', 'Cell-blind')} & PPG-DRN $-$ {NICE[r.B]} & {r.DELTA_DRUG_LEVEL_SCC:+.3f} & [{r.CI_LO:.3f}, {r.CI_HI:.3f}] & {r.P_BOOT:.3f} & {r.P_HOLM:.3f} \\\\" for r in DL.itertuples()]
S14.append(longt("llrcrr", r"\textbf{Paired differences in drug-level Spearman correlation} (ranking drugs by mean potency; \ppg\ minus each learned model; drug bootstrap, $B=2000$, seed 20261204; Holm correction within each run). Positive values favour \ppg.",
                 "tab:dlscc", r"Run & Comparison & $\Delta$SCC & 95\% CI & $P$ & $P_{\mathrm{Holm}}$", rows))
open(O + "supp_S5.tex", "w").write("\n".join(S5)); open(O + "supp_S14.tex", "w").write("\n".join(S14)); print("ok")
