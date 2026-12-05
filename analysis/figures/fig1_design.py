"""Figure 1 - study design (v3, Review 1 Q1-009: lock labels corrected; the statistical analysis plan was post hoc)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Arc
from style import *
setup()
fig, ax = plt.subplots(figsize=(7.1, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(3.5, 50); ax.axis("off")
FILL = "#f7f7f5"; CT = C[2]; EX = C[1]

def box(x, y, w, h, title, lines=(), accent=MUTED, fill=FILL, lw=0.8, tsize=6.5, lsize=5.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fill, ec=accent, lw=lw))
    ax.text(x + 1.0, y + h - 1.2, title, fontsize=tsize, fontweight="bold", va="top", color=INK)
    if lines:
        ax.text(x + 1.0, y + h - 4.1, "\n".join(lines), fontsize=lsize, va="top", color=INK2, linespacing=1.35)
def arrow(p0, p1, color=INK2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color, shrinkA=0, shrinkB=0))
def lock(x, y, s=1.0, color=INK):
    ax.add_patch(Rectangle((x - 0.9 * s, y - 0.8 * s), 1.8 * s, 1.5 * s, fc=color, ec=color, lw=0.5, zorder=5))
    ax.add_patch(Arc((x, y + 0.7 * s), 1.2 * s, 2.0 * s, theta1=0, theta2=180, ec=color, lw=1.0, zorder=5))

TY = 46.0
ax.plot([1, 99], [TY, TY], color=GRID, lw=3.2, solid_capstyle="round", zorder=1)
ax.plot([1, 33.5], [TY, TY], color="#cfd6e3", lw=3.2, solid_capstyle="round", zorder=2)
for x, t in [(33.5, "splits frozen and hashed"), (71.5, "checkpoint locked before each test read")]:
    lock(x, TY, 0.95)
    ax.text(x, TY + 1.9, t, fontsize=5.4, color=INK, va="bottom", ha="center", fontweight="bold")
ax.text(1.4, TY - 1.5, "no response labels used", fontsize=5.2, color=INK2, va="top")
ax.text(52.5, TY - 1.5, "training and validation labels only", fontsize=5.2, color=INK2, va="top", ha="center")
ax.text(98.6, TY - 1.5, "test labels read once per run", fontsize=5.2, color=INK2, va="top", ha="right")

Y, H = 21.5, 19.0
box(0.5, Y, 20.5, H, "1  Data and cohort", ["GDSC2 ln IC50 (as released)", "DepMap 26Q1 expression,", "mutation and CNV", "2,123 Reactome pathways",
                                            "", "135,106 drug–cell pairs", "215 parent drugs (InChIKey)", "713 cancer cell lines"])
X2 = 23.8
box(X2, Y, 26.0, H, "2  Frozen cold-start splits")
gx, gy, gw, gh = X2 + 3.0, Y + 3.4, 10.6, 11.6
bx = [0, 6.6, 8.4, 10.6]; by = [0, 6.8, 8.6, 11.6]
for i in range(3):
    for j in range(3):
        x0, w = gx + bx[i], bx[i + 1] - bx[i]; y0, h = gy + gh - by[j + 1], by[j + 1] - by[j]
        if i == j: ax.add_patch(Rectangle((x0, y0), w, h, fc=["#cfd6e3", "#9aa3b2", EX][i], ec="white", lw=0.4))
        else: ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec=GRID, hatch="////", lw=0.3))
ax.add_patch(Rectangle((gx, gy), gw, gh, fc="none", ec=MUTED, lw=0.5))
ax.text(gx + bx[1] / 2, gy + gh - by[1] / 2, "train", fontsize=5.4, ha="center", va="center", color=INK)
ax.annotate("val", (gx + 7.5, gy + gh - 7.7), (gx + 4.2, gy + 1.3), fontsize=5.0, color=INK2, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2))
ax.text(gx + 9.5, gy - 0.1, "test", fontsize=5.0, color=EX, ha="center", va="top", fontweight="bold")
ax.text(gx + 3.3, gy - 0.6, "cell lines", fontsize=5.0, ha="center", va="top", color=INK2)
ax.text(gx - 0.6, gy + gh / 2, "drugs", fontsize=5.0, ha="right", va="center", rotation=90, color=INK2)
ax.text(gx + gw + 1.0, gy + gh, "Strict double-blind:\nunseen drug and\nunseen cell line\nTest: 21 drugs × 72\n\nAlso scaffold drug-\nblind, cell-blind\nHatched: unused", fontsize=5.0, va="top", color=INK2, linespacing=1.25)
box(52.8, Y, 18.0, H, "3  Models", ["One shared budget", "Global mean", "Ridge, XGBoost", "GCNPath", "DeepFusionCDR", "HypergraphCDR"])
ax.text(53.8, Y + 3.6, "PPG-DRN (case study)", fontsize=5.5, color=PPG, fontweight="bold", va="center")
ax.text(53.8, Y + 1.6, "no hyperparameter search", fontsize=5.0, color=INK2, va="center", style="italic")
box(73.8, Y, 25.7, H, "4  Locked evaluation", ["Two-way cluster bootstrap", "(drugs × cell lines), Holm", "Power: minimum detectable", "difference vs number of drugs",
                                                 "Within-drug, within-cell and", "drug-level ranking", "Response-definition sensitivity", "Explanation faithfulness"], accent=INK2, lw=1.0)
for a, b in [(21.0, 23.8), (49.8, 52.8), (70.8, 73.8)]: arrow((a + 0.4, Y + H / 2), (b - 0.4, Y + H / 2))
Y2, H2 = 4.0, 13.8
box(23.8, Y2, 36.7, H2, "Independent replication: CTRPv2", ["207,645 pairs, 466 drugs (426 not in GDSC2),", "564 cell lines; AUC refitted with CurveCurator",
    "5 strict replicates, 96 test drugs × 72 cells", "nested 21 / 48 / 96-drug subsets", "Classical models; power-law test pre-specified"], accent=CT, lw=1.0)
box(63.3, Y2, 36.2, H2, "External audit: ChEMBL 33", ["254,141 pairs, 110,263 unseen parent compounds,", "578 cell lines; source drugs excluded",
    "Final models refitted on all source pairs", "Predictions locked before the single label read", "Label shift and applicability domain"], accent=EX, lw=1.0)
ax.text(0.8, Y2 + H2 - 1.2, "Same protocol,\nnew data", fontsize=6.5, fontweight="bold", va="top", color=INK)
ax.text(0.8, Y2 + H2 - 6.2, "Every arm: grouped\nsplits frozen before\nmodelling, predictions\nlocked before a\nsingle test read", fontsize=5.4, va="top", color=INK2, linespacing=1.3)
arrow((36.8, Y - 0.4), (36.8, Y2 + H2 + 0.4), color=CT); arrow((86.6, Y - 0.4), (86.6, Y2 + H2 + 0.4), color=EX)
save(fig, "Fig1_study_design")
