"""Review 1, Q1-003 step 3: crossed random-effects decomposition of the per-pair squared error of PPG-DRN on strict R1-R3,
five training seeds per replicate (15 locked runs; no new test read).

Model for the squared error e2 = (prediction - observed)^2 of pair (drug d, cell c) in replicate r and training run s (seed):
    e2 = mu + a_drug + b_cell + g_replicate + h_run(seed within replicate) + (a x run) + (b x run) + residual,
all terms random and normally distributed with their own variance.  Fitted by REML (profiled restricted likelihood,
maximised over log variance ratios; dense mixed-model equations with about 1,700 random effects).  The share of each component is its variance over the total.
Drugs and cell lines that recur across replicates share one random effect.  A second fit uses log(e2 + 0.01) to check that
the conclusion does not depend on the heavy upper tail of squared errors.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUT = HERE / "out"
D = REPO / "data" / "ppg_drn"
R = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]
frames = []
for i, r in enumerate(R):
    f = pd.read_csv(D / "full" / r / "TEST_PREDICTIONS.csv")
    frames.append(f.assign(RUN=r, SEED=5101 + i, PRED=f.Y_PRED_FULL))
    for k in (2, 3, 4, 5):
        s = 5000 + 100 * k + i + 1
        t = pd.read_csv(D / ("seeds" if k <= 3 else "seeds2") / f"{r}_S{s}" / "TEST_PREDICTIONS.csv")
        frames.append(t.assign(RUN=r, SEED=s, PRED=t.Y_PRED_FULL))
A = pd.concat(frames, ignore_index=True)
A["E2"] = (A.PRED - A.Y_TRUE_LN_IC50) ** 2
assert A.groupby(["RUN", "SEED"]).size().nunique() <= 3 and A.SEED.nunique() == 15


def codes(x):
    u, inv = np.unique(np.asarray(x).astype(str), return_inverse=True); return inv, len(u)


def fit(y, terms):
    """REML by direct maximisation of the profiled restricted likelihood (variance ratios on the log scale), using
    -2 l_R = (n - p) log s2_e + log|D| + log|C|, with C the mixed-model coefficient matrix and D the ratio matrix."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize
    n = len(y); X = np.ones((n, 1)); blocks = []
    for name, idx in terms:
        ix, q = codes(idx); Zk = np.zeros((n, q)); Zk[np.arange(n), ix] = 1.0; blocks.append((name, Zk, q))
    Z = np.hstack([b[1] for b in blocks]); qs = [b[2] for b in blocks]
    W = np.hstack([X, Z]); WtW = W.T @ W; Wty = W.T @ y; yty = y @ y; p = 1
    def obj(th):
        g = np.exp(th); dinv = np.concatenate([np.full(q, 1.0 / gk) for gk, q in zip(g, qs)])
        C = WtW.copy(); C[1:, 1:] += np.diag(dinv); cf = cho_factor(C)
        sol = cho_solve(cf, Wty); s2 = (yty - sol @ Wty) / (n - p)
        return (n - p) * np.log(s2) + sum(q * t for q, t in zip(qs, th)) + 2 * np.sum(np.log(np.diag(cf[0]))), s2
    th0 = np.full(len(blocks), np.log(0.1)); best = None
    for start in (th0, th0 - 2.0):
        r = minimize(lambda t: obj(np.clip(t, -25, 10))[0], start, method="L-BFGS-B", bounds=[(-25, 10)] * len(blocks))
        if best is None or r.fun < best.fun: best = r
    th = best.x; s2e = obj(th)[1]; g = np.exp(th)
    comp = {name: gk * s2e for (name, _, _), gk in zip(blocks, g)}; comp["residual"] = s2e
    tot = sum(comp.values())
    return pd.DataFrame([dict(COMPONENT=k, VARIANCE=v, SHARE=v / tot, LEVELS=(q if k != "residual" else n)) for (k, v), q in
                         zip(comp.items(), qs + [n])]), int(best.nit)


run = A.RUN + "_" + A.SEED.astype(str)
terms = [("drug", A.DRUG_PARENT_ROW), ("cell", A.PATHWAY_CELL_ROW), ("replicate", A.RUN), ("seed (within replicate)", run),
         ("drug x seed", A.DRUG_PARENT_ROW.astype(str) + "|" + run), ("cell x seed", A.PATHWAY_CELL_ROW.astype(str) + "|" + run)]
res = []
for resp, y in [("squared error", A.E2.to_numpy(float)), ("log(squared error + 0.01)", np.log(A.E2.to_numpy(float) + 0.01))]:
    T, n_it = fit(y, terms); T.insert(0, "RESPONSE", resp); T["OPTIMIZER_ITERATIONS"] = n_it; res.append(T)
    print(resp, "| iterations", n_it); print(T.round(4).to_string(index=False))
Tall = pd.concat(res, ignore_index=True)
Tall.to_csv(OUT / "S12_CROSSED_VARIANCE_DECOMPOSITION.csv", index=False)
json.dump(dict(n_rows=int(len(A)), n_runs=int(A.groupby(["RUN", "SEED"]).ngroups), n_drugs=int(A.DRUG_PARENT_ROW.nunique()),
               n_cells=int(A.PATHWAY_CELL_ROW.nunique())), open(OUT / "S12_CROSSED_VARIANCE_META.json", "w"), indent=2)
