"""Supplementary Section S17 (Review 1): training-seed variance and checkpoint selection. Tables S40-S41."""
import json
import pandas as pd, numpy as np
from common import OUT, DATA
S = pd.read_csv(OUT + "P8_SEED_RUNS.csv"); C = pd.read_csv(OUT + "P8_SEED_VARIANCE.csv"); K = pd.read_csv(OUT + "P8_CHECKPOINT_RULES.csv")
SM = json.load(open(OUT + "P8_SUMMARY.json")); FULL = DATA.parents[0] / "ppg_drn" / "full"
NM = {"GLOBAL_MEAN": "global mean", "RIDGE": "ridge", "XGBOOST": "XGBoost", "GCNPath": "GCNPath", "DeepFusionCDR": "DeepFusionCDR", "HypergraphCDR": "HypergraphCDR"}
f3 = lambda x: f"{x:.3f}".replace("-", "$-$")
L = [r"\section{Training-seed variance and checkpoint selection (post hoc)}\label{sec:seeds}",
     r"After unblinding, \ppg\ was trained with two further seeds on each strict replicate (seeds 5201--5203 and 5301--5303; original seeds 5101--5103) with the frozen code, splits and training budget of the main runs. Each run was evaluated on its test set once. In addition to the primary checkpoint (lowest validation RMSE), a secondary checkpoint with the highest mean within-drug SCC on the validation set (drugs with at least 10 validation cell lines) was declared before training and locked together with the primary checkpoint before the test read. Seed variance is the variance of a test quantity across the three seeds of a replicate; it is compared with the two-way cluster-bootstrap variance of the same quantity (B = 2000, seed 20261209; seed share = seed variance / (seed variance + bootstrap variance)). For the strict mean, the $k$-th seeds of the three replicates are averaged.", ""]
L += [r"\begingroup\footnotesize", r"\begin{longtable}{lrrrrrrr}",
      r"\caption{\textbf{\ppg\ test results by training seed (strict replicates).} Best epoch: checkpoint selected by validation RMSE (primary). Secondary: checkpoint selected by validation within-drug SCC, locked before the test read (not available for the original seeds). Within-drug SCC: mean over test drugs with at least 10 test cell lines.}\label{tab:seeds}\\",
      r"\toprule & & \multicolumn{3}{c}{Primary checkpoint} & \multicolumn{3}{c}{Secondary checkpoint} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} Replicate & Seed & Epoch & RMSE & Within-drug SCC & Epoch & RMSE & Within-drug SCC \\ \midrule \endfirsthead",
      r"\toprule & & \multicolumn{3}{c}{Primary checkpoint} & \multicolumn{3}{c}{Secondary checkpoint} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} Replicate & Seed & Epoch & RMSE & Within-drug SCC & Epoch & RMSE & Within-drug SCC \\ \midrule \endhead"]
for i, r in enumerate(["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]):
    be = json.loads((FULL / r / "RUN_COMPLETE.json").read_text())["best_epoch"]
    for _, s in S[S.RUN == r].iterrows():
        seed = 5101 + i if s.SEED == 5101 else int(s.SEED)
        if s.SEED == 5101:
            L.append(f"Strict R{i+1} & {seed} & {be} & {f3(s.RMSE)} & {f3(s.WD_SCC)} & -- & -- & -- " + r"\\")
        else:
            k = K[(K.RUN == r) & (K.SEED == s.SEED)].iloc[0]
            L.append(f"Strict R{i+1} & {seed} & {int(k.BEST_EPOCH)} & {f3(s.RMSE)} & {f3(s.WD_SCC)} & {int(k.SECONDARY_EPOCH)} & {f3(k.SEC_RMSE)} & {f3(k.SEC_WD_SCC)} " + r"\\")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
L += [r"\begingroup\footnotesize", r"\begin{longtable}{llrrrr}",
      r"\caption{\textbf{Training-seed variance compared with test-sampling variance.} Mean over three seeds, range across seeds, seed standard deviation (SD), two-way cluster-bootstrap SD and the seed share of the summed variance.}\label{tab:seedvar}\\",
      r"\toprule Scope & Quantity & Mean [range across seeds] & Seed SD & Bootstrap SD & Seed share \\ \midrule \endfirsthead",
      r"\toprule Scope & Quantity & Mean [range across seeds] & Seed SD & Bootstrap SD & Seed share \\ \midrule \endhead"]
for _, c in C.iterrows():
    sc = c.SCOPE if c.SCOPE == "Strict mean" else "Strict R" + c.SCOPE[-1]
    q = r"\ppg\ RMSE" if c.QUANTITY == "PPG-DRN RMSE" else r"\ppg\ $-$ " + NM[c.QUANTITY.replace("PPG-DRN minus ", "")]
    L.append(f"{sc} & {q} & {f3(c.MEAN)} [{f3(c.RANGE_LO)}, {f3(c.RANGE_HI)}] & {c.SEED_SD:.3f} & {c.BOOT_SD:.3f} & {100*c.SEED_SHARE:.1f}\\% " + r"\\")
    if c.SCOPE == "STRICT_DOUBLE_BLIND_R3" and c.QUANTITY.endswith("HypergraphCDR"): L.append(r"\midrule")
    elif c.QUANTITY.endswith("HypergraphCDR") and c.SCOPE != "Strict mean": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
open(OUT + "supp_S17_seeds.tex", "w").write("\n".join(L)); print("ok", len(L))
