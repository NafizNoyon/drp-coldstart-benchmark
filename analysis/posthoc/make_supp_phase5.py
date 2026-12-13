"""Supplementary Sections S18-S19 (Review 1, Phase 5): Tables S42-S44."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; CT = HERE.parents[0] / "ctrp" / "out"
E = pd.read_csv(OUT / "EXT_SIMILARITY_RANKING.csv"); P = pd.read_csv(CT / "CTRP_POSITIVE_CONTROL.csv")
f2 = lambda x: f"{x:.2f}".replace("-", "$-$"); ci = lambda a, b: f"[{f2(a)}, {f2(b)}]"
L = [r"\section{External cohort construction and ranking by chemical similarity (post hoc)}\label{sec:extflow}",
     r"Table~\ref{tab:extflow} lists the filters that produced the external cohort from ChEMBL 33. The external test is drug-blind with seen cell lines: every external cell line is one of the 713 source cell lines, whose features and GDSC2 responses were available in training. Target priors for external compounds were built from ChEMBL 33 curated mechanisms and from binding assays (confidence score 9, direct relationship, single human protein) with the rules used for the training drugs, whose prior came from ChEMBL 37; cell-based response assays were never used as target evidence, and no potency threshold was applied. Table~\ref{tab:extsim} separates the ranking performance of Fig.~6c into pooled, drug-level and within-drug components.", "",
     r"\begin{table}[h]", r"\centering\footnotesize", r"\caption{\textbf{External cohort construction (ChEMBL 33).} Counts after each step; no response value was read before the predictions were locked.}\label{tab:extflow}",
     r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.56\linewidth}>{\raggedright\arraybackslash}p{0.38\linewidth}}", r"\toprule Step & Count \\ \midrule",
     r"IC$_{50}$ records with relation ``='', value $>0$ in nM, functional assay in cell-based format (BAO\_0000219), human assay and cell source, Cellosaurus identifier, no duplicate or data-validity flag & \num{420541} records; \num{45148} assays; \num{132016} compounds; \num{1189} cell lines \\",
     r"Mapped to ChEMBL parent compounds & \num{131624} parents \\",
     r"Parents sharing a full InChIKey (148) or an InChIKey connectivity block (24) with a GDSC2 training drug removed & \num{376252} records \\",
     r"Restricted to the 713 source cell lines & \num{276430} records \\",
     r"Averaged per parent compound and cell line on the ln\,\textmu M scale (\num{13950} pairs with repeated measurements) & \num{254141} pairs; \num{110263} parents; 578 cell lines \\",
     r"Parents with a target-gene prior / with a target-pathway prior & \num{19356} / \num{18864} (17.1\%) \\",
     r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
     r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{llrrccc}",
     r"\caption{\textbf{External ranking by maximum Tanimoto similarity to the training drugs.} Pooled SCC over all pairs; drug-level SCC between compound-mean observed and predicted responses; within-drug SCC averaged over compounds tested on at least five cell lines. 95\% CIs from resampling compounds ($B=2000$).}\label{tab:extsim}\\",
     r"\toprule Similarity & Model & Compounds & $\geq$5 cells & Pooled SCC & Drug-level SCC & Within-drug SCC \\ \midrule \endfirsthead",
     r"\toprule Similarity & Model & Compounds & $\geq$5 cells & Pooled SCC & Drug-level SCC & Within-drug SCC \\ \midrule \endhead"]
lastb = None
for _, r in E.iterrows():
    if lastb is not None and r.BIN != lastb: L.append(r"\midrule")
    lastb = r.BIN; b = r.BIN.replace(">", "$>$").replace("<", "$<$")
    L.append(f"{b} & {r.MODEL.replace('PPG-DRN', chr(92)+'ppg'+chr(92))} & \\num{{{r.COMPOUNDS}}} & {r.COMPOUNDS_GE5_CELLS} & {f2(r.POOLED_SCC)} {ci(r.POOLED_LO, r.POOLED_HI)} & {f2(r.DRUG_LEVEL_SCC)} {ci(r.DL_LO, r.DL_HI)} & {f2(r.WITHIN_DRUG_SCC)} {ci(r.WD_LO, r.WD_HI)}" + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
L += [r"\section{CTRPv2 positive controls (post hoc)}\label{sec:ctrppos}",
      r"To check that the refitted AUC can be predicted at all, simple predictors were fitted on CTRPv2 in two settings in which drugs are seen in training: random pairs (10\% of pairs held out) and cell-blind (the 72 test cell lines of each strict replicate held out with all drugs). Predictors were the global, drug and cell-line training means and an additive model (drug mean + cell-line mean $-$ global mean); an unseen entity falls back to the global mean. Errors are given in standard deviations of the training labels, as in Table~\ref{tab:ctrpmetrics}, where the strict models reached 1.00--1.17.", "",
      r"\begin{table}[h]", r"\centering\footnotesize", r"\caption{\textbf{CTRPv2 positive controls (refitted AUC).} Mean [range] over five repeats. Within-drug SCC over drugs with at least five test cell lines (undefined for predictors that are constant within a drug).}\label{tab:ctrppos}",
      r"\begin{tabular}{llccc}", r"\toprule Setting & Predictor & RMSE / training SD & Pooled SCC & Within-drug SCC \\ \midrule"]
ORD = ["Global mean", "Drug mean", "Cell-line mean", "Additive (drug + cell)"]
for st in ["Random pairs", "Cell-blind"]:
    for m in ORD:
        x = P[(P.SETTING == st) & (P.MODEL == m)]
        cell = lambda c: "--" if x[c].isna().all() else f"{x[c].mean():.2f} [{x[c].min():.2f}, {x[c].max():.2f}]"
        L.append(f"{st} & {m} & {cell('RMSE_OVER_TRAIN_SD')} & {cell('SCC')} & {cell('WITHIN_DRUG_SCC')}" + r" \\")
    if st == "Random pairs": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(OUT / "supp_S18_S19_phase5.tex", "w").write("\n".join(L)); print("ok")
