"""Figure 5 (file Fig8) - Locked CTRPv2 replication. v2 (Q1-005): y-axis of panel b covers every point; save() asserts no clipping."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
setup()
M = pd.read_csv(DATA / "CTRP_C3_METRICS.csv"); Cp = pd.read_csv(DATA / "CTRP_C3_COMPARE.csv")
PL = pd.read_csv(DATA / "CTRP_C3_POWERLAW.csv"); VD = pd.read_csv(DATA / "CTRP_C3_VARDECOMP.csv")
x = M[(M.LABEL == "AUC") & (M.N_DRUGS == 96)].groupby("MODEL").RMSE.mean()
assert abs(x["GLOBAL_MEAN"] - 0.1809) < 5e-5 and abs(x["XGB_TUNED"] - 0.1786) < 5e-5
CT = {"GLOBAL_MEAN": "Global mean", "RIDGE": "Ridge", "XGB_FIXED": "XGBoost (fixed)", "XGB_TUNED": "XGBoost (tuned)"}
COL = {"GLOBAL_MEAN": INK2, "RIDGE": C[1], "XGB_FIXED": C[2], "XGB_TUNED": C[0]}
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=0.5))

m = M[(M.LABEL == "AUC") & (M.N_DRUGS == 96)]
for i, mod in enumerate(CT):
    s = m[m.MODEL == mod].sort_values("REPLICATE")
    xs = i + np.linspace(-0.24, 0.24, 5)
    a.vlines(xs, s.RMSE_LO, s.RMSE_HI, color=COL[mod], lw=0.8, alpha=0.7)
    a.plot(xs, s.RMSE, "o", ms=3, color=COL[mod], mec="white", mew=0.4)
    a.hlines(s.RMSE.mean(), i - 0.32, i + 0.32, color=COL[mod], lw=1.2)
a.axhline(x["GLOBAL_MEAN"], color=MUTED, lw=0.5, ls=":")
a.set_xticks(range(4)); a.set_xticklabels(["Global\nmean", "Ridge", "XGBoost\n(fixed)", "XGBoost\n(tuned)"], fontsize=5.6)
a.set_ylabel("Test RMSE (AUC)"); a.set_title("96 drugs x 72 cells, 5 replicates", fontweight="normal", fontsize=6.5)
panel(a, "a", x=-0.3)

p = PL[PL.LABEL == "AUC"]
ns = np.array([21, 48, 96]); grid = np.linspace(21, 100, 100)
b.fill_between(grid, 0.75 * np.sqrt(21 / grid), 1.25 * np.sqrt(21 / grid), color=GRID, zorder=0, lw=0)
b.plot(grid, np.sqrt(21 / grid), color=INK2, lw=0.9, zorder=1)
rng = np.random.default_rng(0)
vals = []
for _, r in p.iterrows():
    prim = r.MODEL_A == "RIDGE" and r.MODEL_B == "XGB_FIXED"
    obs = r.SE_OBS / (r.SE_PRED / np.sqrt(21 / r.N_DRUGS)); vals.append(obs)
    b.plot(r.N_DRUGS * (1 + rng.uniform(-0.06, 0.06)), obs, "o", ms=3.6 if prim else 2.6,
           color=C[0] if prim else GRAY, alpha=1 if prim else 0.6, mec="white", mew=0.3, zorder=3 if prim else 2)
b.plot(21, 1, "o", ms=3, color=INK2, zorder=4)
ymax = max(1.35, np.ceil((max(vals) + 0.1) * 10) / 10)
b.set_xscale("log"); b.set_xticks(ns); b.set_xticklabels([str(n) for n in ns]); b.xaxis.set_minor_formatter(plt.NullFormatter())
b.tick_params(axis="x", which="minor", length=0); b.set_xlim(18, 112); b.set_ylim(0, ymax)
b.set_xlabel("Test drugs (nested subsets)"); b.set_ylabel("SE(n) / SE(21)")
within = p.groupby("N_DRUGS").WITHIN_25PCT.mean()
b.set_title(f"Within ±25%: {within[48]*100:.0f}% (n=48), {within[96]*100:.0f}% (n=96)", fontweight="normal", fontsize=6.5)
b.legend([Line2D([], [], color=INK2, lw=0.9), Line2D([], [], marker="o", ls="", color=C[0], ms=3.6),
          Line2D([], [], marker="o", ls="", color=GRAY, ms=2.6)],
         ["√(21/n) prediction ±25%", "Ridge vs XGBoost (primary)", "other pairs"], loc="lower left", fontsize=5.4, handlelength=1.6)
panel(b, "b", x=-0.3)
print("panel b: points", len(vals), "max", round(max(vals), 3), "ylim", ymax)

LL = {"AUC": ("AUC (primary)", C[0], "o"), "LN_IC50": ("ln IC50", C[1], "s"), "AUC_CTRP": ("CTRP native AUC", C[2], "^")}
for L, (lab, col, mk) in LL.items():
    s = Cp[Cp.LABEL == L].groupby("N_DRUGS").VERDICT.apply(lambda v: (v != "not distinguishable").mean())
    c.plot(s.index, s.values * 100, marker=mk, ms=3.5, color=col, lw=1, label=lab)
c.set_xscale("log"); c.set_xticks(ns); c.set_xticklabels([str(n) for n in ns]); c.xaxis.set_minor_formatter(plt.NullFormatter())
c.tick_params(axis="x", which="minor", length=0); c.set_xlim(18, 112); c.set_ylim(0, 60)
c.set_xlabel("Test drugs (nested subsets)"); c.set_ylabel("Comparisons resolved (%)")
ds = VD[VD.LABEL == "AUC"].drug_share
c.set_title(f"Drug share of variance {ds.median()*100:.0f}% (AUC)", fontweight="normal", fontsize=6.5)
c.legend(loc="upper left", fontsize=5.6)
panel(c, "c", x=-0.3)
save(fig, "Fig8_CTRP_replication")
