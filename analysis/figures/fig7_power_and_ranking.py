"""Figure 4 (file Fig7) v2 for Review 1 (Q1-002, Q1-025, Q1-035): (a) MDE for all 21 model pairs, per-replicate estimand,
values above 21 drugs marked as projections, observed per-replicate differences overlaid; (b) ranking granularity; (c) epoch vs within-drug SCC."""
import json, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from style import *
setup()
G = pd.read_csv(DATA / "P2_D_POWER_GRID.csv"); A = pd.read_csv(DATA / "P2_A_PER_REPLICATE.csv")
A = A[A.RUN.isin(["SR1", "SR2", "SR3"])]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=0.55, width_ratios=[1.15, 1, 1]))

# (a)
med = G.groupby(["A", "B", "N_DRUGS"]).MDE.median().reset_index()
ns = sorted(G.N_DRUGS.unique()); tk = [21, 42, 84, 215]
a.axvspan(21, 230, color=GRID, lw=0, zorder=0)
a.text(24, 1.62, "projection beyond the\n21 observed drugs", fontsize=5.4, color=INK2, va="top")
hl = {("XGBOOST", "PPG_DRN"): "-", ("GCNPath", "PPG_DRN"): "--"}
for (pa, pb), s in med.groupby(["A", "B"]):
    s = s.sort_values("N_DRUGS")
    if (pa, pb) in hl: continue
    a.plot(s.N_DRUGS, s.MDE, color=GRAY, lw=0.6, alpha=0.7, zorder=1)
for (pa, pb), ls in hl.items():
    s = med[(med.A == pa) & (med.B == pb)].sort_values("N_DRUGS")
    a.plot(s.N_DRUGS, s.MDE, color=PPG, lw=1.3, ls=ls, zorder=3)
rng = np.random.default_rng(1)
a.plot(21 * np.exp(rng.uniform(-0.12, -0.02, len(A))), A.DELTA.abs(), "o", ms=2.2, color=C[1], mec="white", mew=0.2, zorder=4)
a.set_xscale("log"); a.set_xticks(tk); a.set_xticklabels([str(n) for n in tk]); a.xaxis.set_minor_formatter(plt.NullFormatter())
a.tick_params(axis="x", which="minor", length=0); a.set_xlim(17, 230); a.set_ylim(0, 1.75)
a.set_xlabel("Test drugs (72 cell lines)"); a.set_ylabel("MDE at 80% power (ln µM)")
from matplotlib.lines import Line2D
a.legend([Line2D([], [], color=PPG, lw=1.3), Line2D([], [], color=PPG, lw=1.3, ls="--"), Line2D([], [], color=GRAY, lw=0.6),
          Line2D([], [], marker="o", ls="", ms=2.5, color=C[1])],
         ["PPG-DRN vs XGBoost", "PPG-DRN vs GCNPath", "other 19 pairs", "observed |ΔRMSE| per replicate"], loc="upper right", fontsize=5.2, handlelength=1.8,
         bbox_to_anchor=(1.0, 0.86))
panel(a, "a", x=-0.27)

# (b) ranking granularity, mean of three strict replicates (recomputed from locked predictions)
import sys; REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "analysis" / "review1"))
from common import load; W, _ = load()
def gran(d, m):
    wd = [spearmanr(g.Y_TRUE, g[m])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[m].std() > 0]
    dm = d.groupby("DRUG_PARENT_ROW")[["Y_TRUE", m]].mean()
    return np.mean(wd), spearmanr(dm.Y_TRUE, dm[m])[0]
LM = ["RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
GR = {m: np.mean([gran(W[W.RUN == r], m) for r in ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]], axis=0) for m in LM}
assert abs(GR["PPG_DRN"][0] - 0.206) < 0.002 and abs(GR["PPG_DRN"][1] - 0.401) < 0.002, GR["PPG_DRN"]
NM = dict(RIDGE="Ridge", XGBOOST="XGBoost", GCNPath="GCNPath", DeepFusionCDR="DeepFusionCDR", HypergraphCDR="HypergraphCDR", PPG_DRN="PPG-DRN")
OFF = dict(RIDGE=(0.009, 0.0, "left"), XGBOOST=(0.009, 0.0, "left"), GCNPath=(0.006, 0.012, "left"), DeepFusionCDR=(-0.009, 0.0, "right"),
           HypergraphCDR=(0.006, 0.012, "left"), PPG_DRN=(0.008, 0.0, "left"))
for m in LM:
    x, y = GR[m]; cls = m in ("RIDGE", "XGBOOST")
    b.plot(x, y, "s" if cls else "o", ms=4.2, color=PPG if m == "PPG_DRN" else INK2, mec="white", mew=0.4)
    dx, dy, ha = OFF[m]; b.text(x + dx, y + dy, NM[m], fontsize=5.6, color=PPG if m == "PPG_DRN" else INK2, ha=ha, va="center")
b.set_xlim(0.17, 0.46); b.set_ylim(0.15, 0.5)
b.set_xlabel("Within-drug SCC\n(which cell line is more sensitive)"); b.set_ylabel("Drug-level SCC\n(which drug is more potent)")
panel(b, "b", x=-0.33)

# (c) selected epoch vs within-drug SCC, 30 strict PPG-DRN runs
root = REPO / "data" / "ppg_drn"; pts = []
for r in ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]:
    for var, base, col in [("FULL", root / "full", "Y_PRED_FULL")] + [(v, root / "ablations" / v, "Y_PRED") for v in
                          ["EXPRESSION_ONLY", "EXPRESSION_PLUS_DAMAGING", "NO_DRUG_GRAPH", "NO_PATHWAY_MODULE", "NO_TARGET_PRIOR"]]:
        d = pd.read_csv(base / r / "TEST_PREDICTIONS.csv"); ep = json.load(open(base / r / "RUN_COMPLETE.json"))["best_epoch"]
        wd = np.mean([spearmanr(g.Y_TRUE_LN_IC50, g[col])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[col].std() > 0])
        pts.append(dict(run=r[-2:], var=var, epoch=ep, wd=wd))
    for sd in (5201, 5301, 5401, 5501):   # four further training seeds per strict replicate (post hoc, Sections S17 and S26)
        sdir = root / ("seeds" if sd < 5400 else "seeds2") / f"{r}_S{sd + int(r[-1]) - 1}"
        d = pd.read_csv(sdir / "TEST_PREDICTIONS.csv"); ep = json.load(open(sdir / "RUN_COMPLETE.json"))["best_epoch"]
        wd = np.mean([spearmanr(g.Y_TRUE_LN_IC50, g["Y_PRED_FULL"])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g["Y_PRED_FULL"].std() > 0])
        pts.append(dict(run=r[-2:], var="FULL_SEED", epoch=ep, wd=wd))
pts = pd.DataFrame(pts); assert len(pts) == 30
lo = min(GR[m][0] for m in LM[:-1]); hi = max(GR[m][0] for m in LM[:-1])
other = [gran(W[W.RUN == r], m)[0] for m in LM[:-1] for r in ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]]
c.axhspan(min(other), max(other), color=GRID, lw=0, zorder=0)
MK = {"R1": "o", "R2": "s", "R3": "^"}
for _, p in pts.iterrows():
    full = p["var"] in ("FULL", "FULL_SEED")
    JIT = dict(FULL=0.5, FULL_SEED=0.85, EXPRESSION_ONLY=-0.7, EXPRESSION_PLUS_DAMAGING=-0.35, NO_DRUG_GRAPH=0.0, NO_PATHWAY_MODULE=0.35, NO_TARGET_PRIOR=-1.05)
    if p["var"] == "FULL_SEED":
        c.plot(p.epoch + JIT[p["var"]], p.wd, MK[p.run], ms=3.8, color=PPG, mfc="white", mec=PPG, mew=0.8, zorder=5)
    else:
        c.plot(p.epoch + JIT[p["var"]], p.wd, MK[p.run], ms=3.8 if full else 3.4, color=PPG if full else GRAY, mec="white", mew=0.3, zorder=4 if full else 3)
c.set_xlabel("Epoch selected by early stopping"); c.set_ylabel("Within-drug SCC")
c.set_xlim(-1.5, max(pts.epoch) + 1.5); c.set_ylim(0.05, 0.5)
c.legend([Line2D([], [], marker=MK[k], ls="", color=INK2, ms=3.2) for k in MK] + [Line2D([], [], marker="o", ls="", color=PPG, ms=3.2), Line2D([], [], marker="o", ls="", color=PPG, mfc="white", mec=PPG, ms=3.2), Line2D([], [], marker="o", ls="", color=GRAY, ms=3.2)],
         ["strict R1", "strict R2", "strict R3", "full model", "full, new seeds", "ablations"], fontsize=5.0, loc="lower right", ncol=2, handletextpad=0.3, columnspacing=0.8)
panel(c, "c", x=-0.3)
pts.to_csv(DATA / "FIG4C_EPOCH_WITHIN_DRUG.csv", index=False)
print("epoch-1 runs", int((pts.epoch == 1).sum()), "by replicate", pts[pts.epoch == 1].run.value_counts().to_dict(), "| wd range epoch1", pts[pts.epoch == 1].wd.agg(["min", "max"]).round(2).tolist(), "later", pts[pts.epoch > 1].wd.agg(["min", "max"]).round(2).tolist())
save(fig, "Fig7_power_and_ranking")
