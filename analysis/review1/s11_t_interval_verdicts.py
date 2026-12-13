"""Review 1, Q1-013 follow-up: do any claim-rule verdicts change if the percentile interval is replaced by the
t-based interval (estimate +- t_{n_drugs-1} x bootstrap SE), which was best calibrated in the simulation
(P2_F_BOOTSTRAP_CALIBRATION_BCA.csv)?  Same Holm families as the primary analyses; P from the t reference.

Families re-checked
  A  GDSC2 RMSE, PPG-DRN vs every other model (strict mean with joint resampling; five runs)   [Tables S6/S7]
  B  GDSC2 natural baselines: every model vs drug mean (cell-blind) and vs cell-line mean (scaffold)  [Table S37]
  C  GDSC2 within-drug SCC, PPG-DRN vs every other model (strict mean; five runs)               [Table S15]
  D  CTRPv2 classical comparisons (all labels, subsets and replicates; archived SE)            [Table S31]
Seeds: A/B 20261213 (+k), C reuses the granularity bootstrap indices (seed 20261104).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist, spearmanr

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "dcboot" / "src"))
from common import load, holm, RUNS, MODELS, NICE  # noqa: E402
import dcboot as dc  # noqa: E402

OUT = HERE / "out"; B, SEED = 2000, 20261213
W, _ = load()
NAME = dict(zip(RUNS, ["Strict R1", "Strict R2", "Strict R3", "Scaffold R1", "Cell-blind R1"]))


def t_p(delta, se, df):
    return float(2 * tdist.sf(abs(delta) / se, df)) if se > 0 else 1.0


def verdict(delta, lo, hi, ph):
    return "resolved" if (ph < 0.05 and (hi < 0 or lo > 0)) else "not resolved"


rows = []
# ---------------- A: RMSE family 1 ----------------
def famA():
    out = []
    frames = [W[W.RUN == r].rename(columns={"Y_TRUE": "y", "DRUG_PARENT_ROW": "drug", "PATHWAY_CELL_ROW": "cell"}) for r in RUNS[:3]]
    for k, o in enumerate([m for m in MODELS if m != "PPG_DRN"]):
        r = dc.compare_pooled(frames, "PPG_DRN", o, B=B, seed=SEED + k)
        out.append(dict(FAMILY="A strict mean", SCOPE="Strict mean", A="PPG_DRN", B=o, DELTA=r["delta"], SE=r["se"], DF=r["n_drugs"] - 1,
                        PCT_LO=r["ci_lo"], PCT_HI=r["ci_hi"], P_BOOT=r["p_boot"]))
    for i, run in enumerate(RUNS):
        d = W[W.RUN == run]
        for k, o in enumerate([m for m in MODELS if m != "PPG_DRN"]):
            r = dc.compare(d.Y_TRUE, d.PPG_DRN, d[o], d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B=B, seed=SEED + 100 * (i + 1) + k)
            out.append(dict(FAMILY="A per run", SCOPE=NAME[run], A="PPG_DRN", B=o, DELTA=r["delta"], SE=r["se"], DF=r["n_drugs"] - 1,
                            PCT_LO=r["ci_lo"], PCT_HI=r["ci_hi"], P_BOOT=r["p_boot"]))
    return out


# ---------------- B: natural baselines ----------------
def famB():
    out = []
    for run, base in [("CELL_BLIND_R1", "DRUG_MEAN"), ("SCAFFOLD_DRUG_BLIND_R1", "CELL_MEAN")]:
        d = W[W.RUN == run]
        for k, m in enumerate([m for m in MODELS if m != "GLOBAL_MEAN"]):
            r = dc.compare(d.Y_TRUE, d[m], d[base], d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, B=B, seed=SEED + 1000 + 10 * k + (run == "CELL_BLIND_R1"))
            out.append(dict(FAMILY="B " + NAME[run], SCOPE=NAME[run], A=m, B=base, DELTA=r["delta"], SE=r["se"], DF=r["n_drugs"] - 1,
                            PCT_LO=r["ci_lo"], PCT_HI=r["ci_hi"], P_BOOT=r["p_boot"]))
    return out


# ---------------- C: within-drug SCC ----------------
def famC():
    LM = ["RIDGE", "XGBOOST", "GCNPath", "DeepFusionCDR", "HypergraphCDR", "PPG_DRN"]
    def per_group(d, m):
        return np.array([spearmanr(g.Y_TRUE, g[m])[0] for _, g in d.groupby("DRUG_PARENT_ROW") if len(g) >= 10 and g[m].std() > 0 and g.Y_TRUE.std() > 0])
    rng = np.random.default_rng(20261104); WD, ND = {}, {}
    for r in RUNS:  # same draw order as granularity.py (drug, cell, drug-level)
        d = W[W.RUN == r]
        nd = len(per_group(d, "RIDGE")); nc = d.groupby("PATHWAY_CELL_ROW").size().pipe(lambda s: None)
        cells = [spearmanr(g.Y_TRUE, g.RIDGE)[0] for _, g in d.groupby("PATHWAY_CELL_ROW") if len(g) >= 10 and g.RIDGE.std() > 0 and g.Y_TRUE.std() > 0]
        n3 = d.DRUG_PARENT_ROW.nunique()
        ix_d = rng.integers(0, nd, (B, nd)); rng.integers(0, len(cells), (B, len(cells))); rng.integers(0, n3, (B, n3))
        ND[r] = nd
        for m in LM:
            v = per_group(d, m); WD[(r, m)] = (v.mean(), v[ix_d].mean(1))
    out = []
    for scope, runs in [("Strict mean", RUNS[:3])] + [(NAME[r], [r]) for r in RUNS]:
        for o in LM[:-1]:
            db = np.mean([WD[(r, "PPG_DRN")][1] - WD[(r, o)][1] for r in runs], axis=0)
            pt = np.mean([WD[(r, "PPG_DRN")][0] - WD[(r, o)][0] for r in runs])
            df = (sum(ND[r] for r in runs) if len(runs) > 1 else ND[runs[0]]) - 1
            out.append(dict(FAMILY="C strict mean" if len(runs) > 1 else "C per run", SCOPE=scope, A="PPG_DRN", B=o, DELTA=pt, SE=db.std(ddof=1), DF=df,
                            PCT_LO=np.percentile(db, 2.5), PCT_HI=np.percentile(db, 97.5),
                            P_BOOT=min(max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1 / B), 1.0)))
    return out


T = pd.DataFrame(famA() + famB() + famC())
T["T_LO"] = T.DELTA - tdist.ppf(0.975, T.DF) * T.SE; T["T_HI"] = T.DELTA + tdist.ppf(0.975, T.DF) * T.SE
T["P_T"] = [t_p(d, s, f) for d, s, f in zip(T.DELTA, T.SE, T.DF)]
T["P_BOOT_HOLM"] = T.groupby("FAMILY").P_BOOT.transform(lambda p: holm(p.to_numpy()))
T["P_T_HOLM"] = T.groupby("FAMILY").P_T.transform(lambda p: holm(p.to_numpy()))
T["VERDICT_PERCENTILE"] = [verdict(*a) for a in zip(T.DELTA, T.PCT_LO, T.PCT_HI, T.P_BOOT_HOLM)]
T["VERDICT_T"] = [verdict(*a) for a in zip(T.DELTA, T.T_LO, T.T_HI, T.P_T_HOLM)]

# ---------------- D: CTRPv2 (archived SE) ----------------
C = pd.read_csv(REPO / "data/ctrp/NAFIZ_CTRP/C3/CTRP_C3_COMPARE.csv")
fam = ["REPLICATE", "LABEL", "N_DRUGS"]
assert np.allclose(C.groupby(fam).P.transform(lambda p: holm(p.to_numpy())), C.P_HOLM), "CTRP Holm family not (replicate, label, n_drugs)"
C["DF"] = C.N_DRUGS - 1
C["T_LO"] = C.DELTA_RMSE - tdist.ppf(0.975, C.DF) * C.SE; C["T_HI"] = C.DELTA_RMSE + tdist.ppf(0.975, C.DF) * C.SE
C["P_T"] = [t_p(d, s, f) for d, s, f in zip(C.DELTA_RMSE, C.SE, C.DF)]
C["P_T_HOLM"] = C.groupby(fam).P_T.transform(lambda p: holm(p.to_numpy()))
C["VERDICT_PERCENTILE"] = np.where(C.VERDICT == "not distinguishable", "not resolved", "resolved")
C["VERDICT_T"] = [verdict(*a) for a in zip(C.DELTA_RMSE, C.T_LO, C.T_HI, C.P_T_HOLM)]
D = C.assign(FAMILY="D CTRPv2 " + C.LABEL + " " + C.N_DRUGS.astype(str), SCOPE="R" + C.REPLICATE.astype(str), A=C.MODEL_A, B=C.MODEL_B,
             DELTA=C.DELTA_RMSE, PCT_LO=C.CI_LO, PCT_HI=C.CI_HI, P_BOOT=C.P, P_BOOT_HOLM=C.P_HOLM)[T.columns]
ALL = pd.concat([T, D], ignore_index=True)
ALL.to_csv(OUT / "S11_T_INTERVAL_VERDICTS.csv", index=False)

S = ALL.assign(GROUP=ALL.FAMILY.str.split().str[0]).groupby("GROUP").apply(
    lambda g: pd.Series(dict(N=len(g), RESOLVED_PCT=(g.VERDICT_PERCENTILE == "resolved").sum(), RESOLVED_T=(g.VERDICT_T == "resolved").sum(),
                             CHANGED=(g.VERDICT_PERCENTILE != g.VERDICT_T).sum())), include_groups=False)
print(S.to_string())
ch = ALL[ALL.VERDICT_PERCENTILE != ALL.VERDICT_T]
print("\nchanged verdicts:\n", ch[["FAMILY", "SCOPE", "A", "B", "DELTA", "PCT_LO", "PCT_HI", "P_BOOT_HOLM", "T_LO", "T_HI", "P_T_HOLM", "VERDICT_PERCENTILE", "VERDICT_T"]].round(3).to_string())
S.to_csv(OUT / "S11_T_INTERVAL_SUMMARY.csv")
