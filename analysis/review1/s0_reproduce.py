from common import *
W, rm = load()
rng = np.random.default_rng(SEED); BOOT = {}
for r in RUNS:
    d = W[W.RUN == r].reset_index(drop=True)
    w = weights(d.DRUG_PARENT_ROW.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy(), B, rng)
    BOOT[r] = {m: wrmse(w, d.Y_TRUE.to_numpy(), d[m].to_numpy()) for m in MODELS}
strict = RUNS[:3]
db = np.mean([BOOT[r]["PPG_DRN"] - BOOT[r]["GLOBAL_MEAN"] for r in strict], axis=0)
pt = np.mean([rm[("PPG_DRN", r)] - rm[("GLOBAL_MEAN", r)] for r in strict])
print("strict-mean PPG-GM", round(pt, 3), np.percentile(db, [2.5, 97.5]).round(3), "published -0.234 [-0.627, 0.179]")
d1 = BOOT[RUNS[4]]["PPG_DRN"] - BOOT[RUNS[4]]["GLOBAL_MEAN"]; print("cell-blind PPG-GM", np.percentile(d1, [2.5, 97.5]).round(3), "published [-1.567, -1.015]")
print({SHORT[r]: (int((W.RUN == r).sum()), W[W.RUN == r].DRUG_PARENT_ROW.nunique(), W[W.RUN == r].PATHWAY_CELL_ROW.nunique()) for r in RUNS})
s = [set(W[W.RUN == r].DRUG_PARENT_ROW) for r in strict]; c = [set(W[W.RUN == r].PATHWAY_CELL_ROW) for r in strict]
print("distinct strict test drugs", len(s[0] | s[1] | s[2]), "overlaps", len(s[0] & s[1]), len(s[0] & s[2]), len(s[1] & s[2]), "| distinct cells", len(c[0] | c[1] | c[2]), "cell overlaps", len(c[0] & c[1]), len(c[0] & c[2]), len(c[1] & c[2]))
