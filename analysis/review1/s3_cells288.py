from common import *
from itertools import combinations
W, rm = load(); rng = np.random.default_rng(20261206); PAIRS = list(combinations(MODELS, 2)); out = []
for r in RUNS[:3]:
    d = W[W.RUN == r]; dg, cl, y = d.DRUG_PARENT_ROW.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy(), d.Y_TRUE.to_numpy()
    for nc in (72, 288):
        w = weights(dg, cl, 1000, rng, "two", n_cells=nc); R = {m: wrmse(w, y, d[m].to_numpy()) for m in MODELS}
        for a, b in PAIRS: out.append(dict(RUN=SHORT[r], A=a, B=b, N_CELLS=nc, SE=(R[a] - R[b]).std(ddof=1)))
o = pd.DataFrame(out).pivot_table(index=["RUN", "A", "B"], columns="N_CELLS", values="SE").reset_index(); o["RATIO"] = o[288] / o[72]
o.to_csv(OUT + "P2_G_CELLS_288.csv", index=False); print(o.RATIO.describe().round(3))
