"""Supplementary Section S20 (Review 1, Q1-028): controls for the explanation analysis. Tables S45-S46 from E10R outputs."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "data" / "gdsc2" / "E10R"; OUT = HERE / "out"
F = pd.read_csv(D / "E10R_FAITHFULNESS_CONTROLS.csv"); S = pd.read_csv(D / "E10R_PRIOR_SHUFFLE.csv")
RN = {"STRICT_DOUBLE_BLIND_R1": "Strict R1", "STRICT_DOUBLE_BLIND_R2": "Strict R2", "STRICT_DOUBLE_BLIND_R3": "Strict R3", "SCAFFOLD_DRUG_BLIND_R1": "Scaffold R1", "CELL_BLIND_R1": "Cell-blind R1"}
RK = {"IG_ZERO": "IG, zero baseline", "IG_TRAINMEAN": "IG, training-mean baseline", "ATTENTION": "Attention", "MAGNITUDE": "Input magnitude"}
L = [r"\section{Controls for the explanation analysis (post hoc)}\label{sec:xaictrl}",
     r"The deletion test of Section~S10 compares the top-ranked pathways with uniformly random pathways and deletes them to the zero baseline used by integrated gradients (IG). Both choices could favour IG. Using the locked checkpoints and the same pairs, we therefore (i) ranked pathways by IG with a zero baseline, by IG with a training-mean baseline (mean of the training cell lines in every channel), by attention, and by input magnitude $|x-b|$ without the model; (ii) deleted the top 5\% to the zero baseline and to the training-mean baseline; and (iii) compared each deletion with five uniformly random sets and with five sets matched to the top set on input magnitude (the same number of pathways from each decile of $|x-b|$). Results at 10\% were similar and are given in the code archive. For prior enrichment, each pair's IG top 5\% was compared with the prior of a randomly chosen other drug with a prior (200 permutations). No response label was read.", "",
     r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{llcccccc}",
     r"\caption{\textbf{Deletion faithfulness with magnitude-matched controls} (top 5\% of 2,123 pathways). Ratio: mean absolute change in prediction after deleting the top set divided by that after deleting a random set; Frac.: fraction of pairs in which the top set changed the prediction more than the magnitude-matched set.}\label{tab:xaictrl}\\",
     r"\toprule & & \multicolumn{3}{c}{Deletion to zero} & \multicolumn{3}{c}{Deletion to training mean} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} Run & Ranking & vs uniform & vs matched & Frac. & vs uniform & vs matched & Frac. \\ \midrule \endfirsthead",
     r"\toprule Run & Ranking & vs uniform & vs matched & Frac. & vs uniform & vs matched & Frac. \\ \midrule \endhead"]
f5 = F[F.K == 0.05]
for i, r in enumerate(RN):
    if i: L.append(r"\midrule")
    for k, nm in RK.items():
        z = f5[(f5.RUN == r) & (f5.RANKING == k) & (f5.DELETION_BASELINE == "ZERO")].iloc[0]; t = f5[(f5.RUN == r) & (f5.RANKING == k) & (f5.DELETION_BASELINE == "TRAINMEAN")].iloc[0]
        L.append(f"{RN[r]} & {nm} & {z.RATIO_VS_UNIFORM:.1f} & {z.RATIO_VS_MAGNITUDE_MATCHED:.1f} & {z.FRAC_TOP_GT_MAGNITUDE_MATCHED:.2f} & {t.RATIO_VS_UNIFORM:.1f} & {t.RATIO_VS_MAGNITUDE_MATCHED:.1f} & {t.FRAC_TOP_GT_MAGNITUDE_MATCHED:.2f}" + r" \\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", "",
      r"\begin{table}[h]", r"\centering\footnotesize", r"\caption{\textbf{Prior enrichment against a shuffled-prior null.} Median fold enrichment of each drug's target-pathway prior among the IG top 5\% of pathways, for the drug's own prior and for the prior of a random other drug (200 permutations; $P$ is the permutation $P$ value, whose minimum is 0.005).}\label{tab:priorshuffle}",
      r"\begin{tabular}{lrrrrrr}", r"\toprule Run & Pairs with prior & Drugs with prior & Own prior & Shuffled median & Shuffled 95th pct & $P$ \\ \midrule"]
for _, s in S.iterrows():
    L.append(f"{RN[s.RUN]} & \\num{{{s.PAIRS_WITH_PRIOR}}} & {s.DRUGS_WITH_PRIOR} & {s.OWN_PRIOR_ENRICHMENT:.2f} & {s.SHUFFLED_MEDIAN:.2f} & {s.SHUFFLED_P95:.2f} & {s.P_PERM:.3f}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(OUT / "supp_S20_xai.tex", "w").write("\n".join(L)); print("ok")
