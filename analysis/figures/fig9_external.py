"""Figure 5 (file Fig5) - Locked external audit on ChEMBL 33. v2 (integrity check IC-18): panel d shows pooled, drug-level
and within-drug Spearman correlation per similarity bin with compound-resampling 95% CIs (Table S43), instead of pooled only.
Inputs: data/external/E09_3 (label shift, error decomposition, applicability domain) and
analysis/posthoc/out/EXT_SIMILARITY_RANKING.csv (external_similarity.py)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, panel, save, INK, INK2, MUTED, GRAY, GRID, C, PPG, HERE
REPO = HERE.parents[1]; E = REPO / "data" / "external" / "E09_3"
setup()
A = pd.read_csv(E / "E09_3_A_LABEL_SHIFT.csv", index_col=0)
Bd = pd.read_csv(E / "E09_3_B_RMSE_DECOMPOSITION.csv").set_index("MODEL")
AD = pd.read_csv(E / "E09_3_C_APPLICABILITY_DOMAIN.csv")
R = pd.read_csv(REPO / "analysis" / "posthoc" / "out" / "EXT_SIMILARITY_RANKING.csv")
BINS = ["<0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.7", ">=0.7"]
LAB = ["<0.2", "0.2–0.3", "0.3–0.4", "0.4–0.5", "0.5–0.7", "≥0.7"]
R["BIN"] = R.BIN.replace({">0.7": ">=0.7", "≥0.7": ">=0.7"}).str.replace("–", "-")
assert set(R.BIN) == set(BINS), set(R.BIN)
MOD = [("PPG-DRN (ensemble)", "PPG-DRN", PPG, "o", "-"), ("XGBoost", "XGBoost", C[2], "s", "-"),
       ("Ridge", "Ridge", C[1], "^", "-"), ("Cell-line mean", "Cell-line mean", GRAY, "D", "--")]

fig = plt.figure(figsize=(7.0, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.55)
# (a) label shift
a = fig.add_subplot(gs[0, 0]); q = ["q01", "q05", "q25", "q50", "q75", "q95", "q99"]; ql = ["1st", "5th", "25th", "50th", "75th", "95th", "99th"]
for i, k in enumerate(q):
    a.plot([A.loc[k, "EXTERNAL"], A.loc[k, "SOURCE"]], [i, i], color=GRID, lw=1.6, zorder=1)
a.scatter(A.loc[q, "SOURCE"], range(7), s=12, color=INK2, zorder=3, label="GDSC2 source (training)")
a.scatter(A.loc[q, "EXTERNAL"], range(7), s=12, color=C[1], zorder=3, label="ChEMBL 33 external")
a.set_yticks(range(7)); a.set_yticklabels(ql); a.set_ylabel("Percentile"); a.set_xlabel("ln IC50 (µM)"); a.set_xlim(-8, 10); a.set_ylim(-0.6, 7.6)
a.legend(loc="upper left", fontsize=5.5, handletextpad=0.2); a.set_title("Label shift", loc="left", fontsize=7)
panel(a, "a", x=-0.34)
# (b) external RMSE and offset-removed RMSE
b = fig.add_subplot(gs[0, 1]); order = ["PPG_DRN_ENSEMBLE", "RIDGE", "XGBOOST", "CELL_MEAN", "GLOBAL_MEAN"]
names = {"PPG_DRN_ENSEMBLE": "PPG-DRN (3 seeds)", "RIDGE": "Ridge", "XGBOOST": "XGBoost", "CELL_MEAN": "Cell-line mean", "GLOBAL_MEAN": "Global mean"}
for i, m in enumerate(order):
    b.barh(i, Bd.loc[m, "OFFSET_REMOVED_RMSE"], color=PPG if m.startswith("PPG") else GRAY, height=0.62)
    b.plot([Bd.loc[m, "RMSE"]] * 2, [i - 0.36, i + 0.36], color=INK, lw=1.0)
    b.text(Bd.loc[m, "RMSE"] + 0.08, i, f"{Bd.loc[m, 'RMSE']:.2f}", va="center", fontsize=5.5, color=INK2)
b.set_yticks(range(5)); b.set_yticklabels([names[m] for m in order]); b.set_xlim(0, 4.4)
b.set_xlabel("External RMSE (ln µM)\nbar, offset removed; tick, observed"); b.set_title("No model beats mean predictors", loc="left", fontsize=7)
panel(b, "b", x=-0.62)
# (c) compounds per bin
d = fig.add_subplot(gs[0, 2]); n = AD[AD.MODEL == "GLOBAL_MEAN"].set_index("SIM_BIN").reindex([x.replace(">=", ">=") for x in BINS])
if n.N_DRUGS.isna().any():
    n = AD[AD.MODEL == "GLOBAL_MEAN"].copy(); n["SIM_BIN"] = n.SIM_BIN.str.replace("≥", ">=").str.replace(">0.7", ">=0.7"); n = n.set_index("SIM_BIN").reindex(BINS)
cnt = n.N_DRUGS.to_numpy(int)
d.bar(range(6), cnt, color=GRAY, width=0.7); d.set_yscale("log"); d.set_ylim(300, 3e5)
for i, v in enumerate(cnt): d.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=5, color=INK2)
d.set_xticks(range(6)); d.set_xticklabels(LAB, rotation=35, ha="right"); d.set_ylabel("External compounds")
d.set_xlabel("Max Tanimoto similarity"); d.set_title(f"{cnt[:4].sum() / cnt.sum():.0%} lie below 0.5", loc="left", fontsize=7)
panel(d, "c", x=-0.42)
# (d) three ranking tasks by similarity
TASK = [("POOLED_SCC", "POOLED_LO", "POOLED_HI", "Pooled pairs"), ("DRUG_LEVEL_SCC", "DL_LO", "DL_HI", "Drug level (which compound is more potent)"),
        ("WITHIN_DRUG_SCC", "WD_LO", "WD_HI", "Within drug (which cell line responds)")]
for j, (col, lo, hi, ttl) in enumerate(TASK):
    c = fig.add_subplot(gs[1, j]); off = np.linspace(-0.18, 0.18, len(MOD))
    for k, (key, lab, colr, mk, ls) in enumerate(MOD):
        s = R[R.MODEL == key].set_index("BIN").reindex(BINS)
        x = np.arange(6) + off[k]
        c.errorbar(x, s[col], yerr=[s[col] - s[lo], s[hi] - s[col]], fmt=mk, ms=2.6, color=colr, ecolor=colr, elinewidth=0.6, capsize=0, ls="none")
        c.plot(x, s[col], color=colr, lw=0.7, ls=ls, label=lab)
    c.axhline(0, color=GRID, lw=0.6, zorder=0); c.set_ylim(-0.05, 0.7)
    c.set_xticks(range(6)); c.set_xticklabels(LAB, rotation=35, ha="right"); c.set_xlabel("Max Tanimoto similarity")
    c.set_title(ttl, loc="left", fontsize=6.5)
    if j == 0:
        c.set_ylabel("Spearman correlation"); panel(c, "d", x=-0.34)
    if j == 2: c.legend(loc="upper left", fontsize=5.3, handlelength=1.6)
save(fig, "Fig5_external")
print("Fig 5 done", cnt)
