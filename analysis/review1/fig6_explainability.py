"""Main Fig 6 (explanations of PPG-DRN), redrawn for Review 1 (Q1-035): panel d transposed so that pathway names are
horizontal and readable, larger fonts; values unchanged (E10 archive and analysis/posthoc/expected/XAI_CONSENSUS.csv)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from style import setup, panel, save, C, INK, INK2, GRAY, GRID  # noqa: E402

E10 = Path("/tmp/e10")  # unzipped NAFIZ_E10_EXPLAINABILITY.zip (release asset of v1.0.1)
REPO = Path("/home/claude/work/repo/drp-coldstart-benchmark")
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
SHORT = ["Strict R1", "Strict R2", "Strict R3", "Scaffold R1", "Cell-blind R1"]
TICK = ["S-R1", "S-R2", "S-R3", "Scaf", "Cell"]
S = pd.read_csv(E10 / "E10_RUN_SUMMARY.csv").set_index("RUN").loc[RUNS]
# same rank rule as analysis/posthoc/xai_posthoc.py (rank by mean |IG|, top 5% = rank <= 106)
Z = {r: np.load(E10 / r / "E10_PAIR_PATHWAY_IG.npz") for r in RUNS}
R = np.stack([(-Z[r]["global_importance"].astype(np.float64)).argsort(kind="stable").argsort() + 1 for r in RUNS], 1)
TOP = int(np.floor(0.05 * R.shape[0]))
NAMES = pd.read_csv(REPO / "data/gdsc2/E10R/E10R_PATHWAY_NAMES.csv").set_index("PATHWAY_MATRIX_INDEX").PATHWAY_NAME
CONS = pd.DataFrame(R, columns=["SR1", "SR2", "SR3", "Scaffold", "Cell"])
CONS["MEDIAN"] = np.median(R, 1); CONS["RUNS_TOP5"] = (R <= TOP).sum(1)
CONS["PATHWAY"] = [NAMES[i] for i in CONS.index]
CONS = CONS.rename_axis("PATHWAY_MATRIX_INDEX").reset_index()
CONS = CONS[CONS.RUNS_TOP5 >= 4].sort_values(["MEDIAN", "PATHWAY_MATRIX_INDEX"])
ref = pd.read_csv(REPO / "analysis" / "posthoc" / "expected" / "XAI_CONSENSUS.csv").set_index("PATHWAY_MATRIX_INDEX")
for i, r in CONS.set_index("PATHWAY_MATRIX_INDEX").iterrows():  # agrees with the archived table where both list it
    if i in ref.index: assert (ref.loc[i, ["SR1", "SR2", "SR3", "Scaffold", "Cell"]].to_numpy() == r[["SR1", "SR2", "SR3", "Scaffold", "Cell"]].to_numpy()).all()
assert len(CONS) == 14

setup()
fig = plt.figure(figsize=(7.2, 6.8))

# (a) deletion faithfulness
ax = fig.add_axes([0.09, 0.66, 0.22, 0.29])
ks = [5, 10, 20]
for run in RUNS:
    y = [S.loc[run, f"DEL_RATIO_K{k}"] for k in ks]
    col = C[0] if run.startswith("STRICT") else GRAY
    ax.plot(ks, y, "-o", color=col, ms=3, lw=1)
ax.axhline(1, color=INK2, ls="--", lw=0.7)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(ks); ax.set_xticklabels(["5%", "10%", "20%"]); ax.minorticks_off()
ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
ax.set_ylim(0.8, 25); ax.set_xlim(4.3, 23)
ax.set_xlabel("Pathways removed (top by |IG|)")
ax.set_ylabel("|Δprediction| top / random")
ax.text(0.03, 0.17, "blue, strict R1–R3\ngray, scaffold and cell-blind", transform=ax.transAxes, fontsize=5.5, color=INK2)
ax.set_title("Deletion faithfulness")
fig.text(0.01, 0.965, "a", fontsize=9, fontweight="bold", color=INK)

# (b) prior enrichment
ax = fig.add_axes([0.42, 0.66, 0.22, 0.29])
x = np.arange(len(RUNS))
ax.plot(x - 0.12, S.PRIOR_ENRICH_IG_MEDIAN, "o", color=C[0], ms=3.5, label="Integrated gradients")
ax.plot(x + 0.12, S.PRIOR_ENRICH_ATT_MEDIAN, "s", color=C[1], ms=3.5, label="Attention")
ax.axhline(1, color=INK2, ls="--", lw=0.7)
ax.set_yscale("log"); ax.minorticks_off()
ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"]); ax.set_ylim(0.4, 14)
ax.set_xticks(x); ax.set_xticklabels(TICK); ax.set_xlim(-0.5, 4.5)
ax.set_ylabel("Fold enrichment of drug's\nprior pathways in top 5%")
ax.legend(loc="upper left", fontsize=5.5, handletextpad=0.3)
ax.set_title("Target-prior enrichment")
fig.text(0.34, 0.965, "b", fontsize=9, fontweight="bold", color=INK)

# (c) channel shares
ax = fig.add_axes([0.80, 0.66, 0.18, 0.29])
parts = [("Expression", S.CH_EXPRESSION, C[0]), ("Mutation fraction", S.CH_DAMAGING, C[2]),
         ("CNV (value + coverage)", S.CH_CNV + S.CH_CNV_FRACTION, C[1]),
         ("Availability flags*", S.CH_CNV_OBSERVED + S.CH_DAMAGING_OBSERVED, "#c9c8c3")]
left = np.zeros(len(RUNS)); yy = np.arange(len(RUNS))[::-1]
for name, v, col in parts:
    v = v.to_numpy(); ax.barh(yy, v, left=left, color=col, height=0.65, label=name); left += v
for i, v in enumerate(S.CH_EXPRESSION.to_numpy()):
    ax.text(v / 2, yy[i], f"{100 * v:.0f}%", ha="center", va="center", fontsize=5.5, color="white")
ax.set_yticks(yy); ax.set_yticklabels(SHORT)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
ax.set_xlabel("Share of total |IG|")
ax.set_title("Input channels used")
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.27), ncol=2, fontsize=5.3, handlelength=1, columnspacing=0.8)
fig.text(0.68, 0.965, "c", fontsize=9, fontweight="bold", color=INK)

# (d) consensus pathways, transposed heatmap
ax = fig.add_axes([0.37, 0.03, 0.53, 0.47])
M = CONS[["SR1", "SR2", "SR3", "Scaffold", "Cell"]].to_numpy().astype(float)
cmap = LinearSegmentedColormap.from_list("b", ["#0f4c9c", C[0], "#a9c9ef", "#f4f3f0"])
im = ax.imshow(M, aspect="auto", cmap=cmap, norm=LogNorm(1, 2123))
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = int(M[i, j]); ax.text(j, i, str(v), ha="center", va="center", fontsize=6.3, color="white" if v <= 30 else INK)
names = [n if len(n) <= 60 else n[:57] + "..." for n in CONS.PATHWAY]
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6.5)
ax.set_xticks(range(5)); ax.set_xticklabels(SHORT, fontsize=6.5)
ax.xaxis.tick_top(); ax.tick_params(axis="both", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cax = fig.add_axes([0.915, 0.03, 0.012, 0.47]); cb = fig.colorbar(im, cax=cax, ticks=[1, 10, 100, 1000])
cb.ax.set_yticklabels(["1", "10", "100", "1000"]); cb.set_label("Importance rank (of 2,123)", fontsize=6.5)
cb.ax.invert_yaxis()
fig.text(0.37, 0.535, "Pathways in the top 5% in at least four of five runs (14 pathways; post hoc)", fontsize=7, color=INK)
fig.text(0.01, 0.535, "d", fontsize=9, fontweight="bold", color=INK)
ax.set_xlim(-0.5, 4.5); ax.set_ylim(len(names) - 0.5, -0.5)
save(fig, "Fig6_explainability")
print("ok")
