"""Fig. 2 (Review 1, merges former Figs 2 and 3): test RMSE with two-way cluster-bootstrap CIs (top) and paired
differences PPG-DRN minus each model (bottom) for the strict mean, scaffold R1 and cell-blind R1. Natural baselines
(cell-line mean in scaffold, drug mean in cell-blind; added after unblinding) are shown as orange diamonds."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, panel, save, DATA, INK, INK2, MUTED, GRID, C, PPG
setup()
M = pd.read_csv(DATA / "E11_METRICS_WITH_CI.csv"); SP = pd.read_csv(DATA / "E11_STRICT_POOLED_RMSE.csv")
D1 = pd.read_csv(DATA / "E11_FAMILY1_PPG_VS_ALL_PER_RUN.csv"); D0 = pd.read_csv(DATA / "E11_FAMILY1_PPG_VS_ALL_STRICT_POOLED.csv")
NB = pd.read_csv(DATA / "P5_NAIVE_BASELINES.csv"); NC = pd.read_csv(DATA / "P5_NAIVE_BASELINE_COMPARISONS.csv")
ORDER = ["GLOBAL_MEAN", "RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
NICE = {"GLOBAL_MEAN": "Global mean", "RIDGE": "Ridge", "XGBOOST": "XGBoost", "GCNPath": "GCNPath", "DeepFusionCDR": "DeepFusionCDR",
        "HypergraphCDR": "HypergraphCDR", "PPG_DRN": "PPG-DRN"}
CLASSICAL = {"GLOBAL_MEAN", "RIDGE", "XGBOOST"}; ORANGE = C[1]
def style_of(m):
    if m == "PPG_DRN": return dict(marker="o", color=PPG, mfc=PPG)
    if m in CLASSICAL: return dict(marker="s", color=INK2, mfc=INK2)
    return dict(marker="o", color=INK2, mfc="white")
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), gridspec_kw=dict(hspace=0.6, wspace=0.85))
COLS = [("Strict, mean of R1–R3 (58 drugs)", None, None), ("Scaffold R1 (21 drugs)", "SCAFFOLD_DRUG_BLIND_R1", "Scaffold R1"),
        ("Cell-blind R1 (215 drugs)", "CELL_BLIND_R1", "Cell-blind R1")]
RUNKEY = {"SCAFFOLD_DRUG_BLIND_R1": "Scaffold", "CELL_BLIND_R1": "Cell"}
for j, (title, run, nbset) in enumerate(COLS):
    ax = axes[0, j]; rows = []
    for m in ORDER:
        if run is None:
            r = SP[SP.MODEL == m].iloc[0]; rows.append((NICE[m], r.STRICT_MEAN_RMSE, r.CI_LO, r.CI_HI, m))
        else:
            r = M[(M.RUN == RUNKEY[run]) & (M.MODEL == m)].iloc[0]; rows.append((NICE[m], r.RMSE, r.RMSE_CI_LO, r.RMSE_CI_HI, m))
    if nbset:
        b = NB[NB.SETTING == nbset].iloc[0]; rows.insert(1, (b.BASELINE, b.RMSE, b.CI_LO, b.CI_HI, "NAT"))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, lo, hi, m) in zip(y, rows):
        st = dict(marker="D", color=ORANGE, mfc=ORANGE) if m == "NAT" else style_of(m)
        ax.plot([lo, hi], [yy, yy], color=st["color"], lw=0.9, solid_capstyle="butt")
        ax.plot([v], [yy], ls="none", marker=st["marker"], ms=3.6, mec=st["color"], mfc=st["mfc"], mew=0.8)
    gm = rows[0][1]; ax.axvline(gm, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_title(title, loc="left", fontsize=6.8)
    ax.set_xlabel("Test RMSE (ln µM), 95% CI"); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    lo_all = min(r[2] for r in rows); hi_all = max(r[3] for r in rows); pad = 0.06 * (hi_all - lo_all)
    ax.set_xlim(lo_all - pad, hi_all + pad); ax.set_ylim(-0.7, len(rows) - 0.3); panel(ax, "abc"[j], x=-0.62)
    # ---- bottom: paired differences
    ax = axes[1, j]
    if run is None: d = D0.copy()
    else: d = D1[D1.SCOPE == RUNKEY[run]].copy()
    d["LAB"] = d.B.map(NICE); d["SIG"] = d.VERDICT != "not distinguishable"; d["NAT"] = False
    if nbset:
        c = NC[(NC.SETTING == nbset) & (NC.MODEL == "PPG-DRN")].iloc[0]
        d = pd.concat([d.iloc[:1], pd.DataFrame([dict(LAB=c.BASELINE, DELTA=c.DELTA, CI_LO=c.CI_LO, CI_HI=c.CI_HI, SIG=c.VERDICT != "not distinguishable", NAT=True)]), d.iloc[1:]], ignore_index=True)
    y = np.arange(len(d))[::-1]
    for yy, (_, r) in zip(y, d.iterrows()):
        col = ORANGE if r.NAT else INK2
        ax.plot([r.CI_LO, r.CI_HI], [yy, yy], color=col, lw=0.9)
        ax.plot([r.DELTA], [yy], ls="none", marker="D" if r.NAT else "o", ms=3.6, mec=col, mfc=col if r.SIG else "white", mew=0.8)
    ax.axvline(0, color=INK2, lw=0.6); ax.set_yticks(y); ax.set_yticklabels(d.LAB.tolist())
    ax.set_xlabel("ΔRMSE, PPG-DRN − model\n(negative favours PPG-DRN)"); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    lo_all, hi_all = d.CI_LO.min(), d.CI_HI.max(); pad = 0.08 * (hi_all - lo_all)
    ax.set_xlim(min(lo_all - pad, -0.05), max(hi_all + pad, 0.05)); ax.set_ylim(-0.7, len(d) - 0.3); panel(ax, "def"[j], x=-0.62)
h = [plt.Line2D([], [], ls="none", marker="s", ms=3.6, mec=INK2, mfc=INK2, label="Classical"),
     plt.Line2D([], [], ls="none", marker="o", ms=3.6, mec=INK2, mfc="white", label="Published deep model"),
     plt.Line2D([], [], ls="none", marker="o", ms=3.6, mec=PPG, mfc=PPG, label="PPG-DRN"),
     plt.Line2D([], [], ls="none", marker="o", ms=3.6, mec=INK2, mfc=INK2, label="(d–f) filled: Holm P < 0.05 and CI excludes 0"),
     plt.Line2D([], [], ls="none", marker="D", ms=3.6, mec=ORANGE, mfc=ORANGE, label="Natural baseline (post hoc)"),
     plt.Line2D([], [], color=MUTED, lw=0.6, ls=(0, (3, 2)), label="Global-mean RMSE")]
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09), handletextpad=0.3, columnspacing=1.0)
save(fig, "Fig2_benchmark_merged"); print("ok")
