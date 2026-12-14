"""Integrity check IC-07: own-prior enrichment of the integrated-gradient top 5% against the uniform expectation of 1,
with drug-clustered intervals and per-pair hypergeometric tests. No labels, no model evaluation.

Inputs: the archived E10 explanation arrays (NAFIZ_E10_EXPLAINABILITY.zip, release asset of v1.0.1; per run
E10_PAIRS.csv and E10_PAIR_PATHWAY_IG.npz with |IG| per pathway) and the frozen drug-pathway prior
(PPG1_DRUG_PATHWAY_PRIOR.npz, exported by kaggle_cells/gdsc2/P10_auc_and_prior_cell.py).
Per pair with a prior: enrichment = (share of the top 5% of pathways, 106 of 2,123, that are prior pathways) /
(share of all pathways that are prior pathways); one-sided hypergeometric P for at least the observed overlap.
Per run: median enrichment (as in Table S22), 95% interval from resampling drugs (B = 2000, seed 20261217),
one-sided bootstrap P for median <= 1, and the share of pairs with hypergeometric P < 0.05.
Usage: python s14_prior_enrichment_intervals.py <E10 zip> <prior npz>
"""
import sys, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import hypergeom
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
E10, PRIOR = Path(sys.argv[1]), Path(sys.argv[2])
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
TABLE_S22 = [2.86, 1.13, 4.45, 1.43, 1.74]
N_PW = 2123; K = int(round(0.05 * N_PW)); B = 2000
with np.load(PRIOR, allow_pickle=True) as z:
    prior = np.asarray(z["prior"], np.float32) > 0; avail = np.asarray(z["available"], np.float32) >= 0.5
rng = np.random.default_rng(20261217); rows = []
with zipfile.ZipFile(E10) as zf:
    for run, ref in zip(RUNS, TABLE_S22):
        pairs = pd.read_csv(io.BytesIO(zf.read(f"{run}/E10_PAIRS.csv")))
        with np.load(io.BytesIO(zf.read(f"{run}/E10_PAIR_PATHWAY_IG.npz"))) as z:
            a = z["abs_ig"].astype(np.float32)
        assert len(a) == len(pairs)
        top = np.argsort(-a, 1, kind="stable")[:, :K]
        dr = pairs.DRUG_PARENT_ROW.to_numpy()
        ok = np.array([avail[d] and prior[d].sum() > 0 for d in dr])
        e, p = [], []
        for r in np.flatnonzero(ok):
            pr = prior[dr[r]]; m = int(pr.sum()); x = int(pr[top[r]].sum())
            e.append((x / K) / (m / N_PW)); p.append(hypergeom.sf(x - 1, N_PW, m, K))
        e, p, d = np.array(e), np.array(p), dr[ok]
        med = float(np.median(e))
        ud, inv = np.unique(d, return_inverse=True); groups = [np.flatnonzero(inv == g) for g in range(len(ud))]
        boot = np.empty(B)
        for b in range(B):
            pick = rng.integers(0, len(ud), len(ud)); boot[b] = np.median(e[np.concatenate([groups[g] for g in pick])])
        rows.append(dict(RUN=run, PAIRS_WITH_PRIOR=int(ok.sum()), DRUGS_WITH_PRIOR=len(ud), MEDIAN_ENRICHMENT=med, TABLE_S22=ref,
                         CI_LO=float(np.percentile(boot, 2.5)), CI_HI=float(np.percentile(boot, 97.5)),
                         P_MEDIAN_LE_1=float(max((boot <= 1).mean(), 1 / B)), SHARE_PAIRS_HYPERGEOM_P_LT_0_05=float((p < 0.05).mean()),
                         SHARE_PAIRS_ENRICHMENT_GT_1=float((e > 1).mean())))
T = pd.DataFrame(rows)
assert np.allclose(T.MEDIAN_ENRICHMENT.round(2), T.TABLE_S22, atol=0.02), "does not reproduce Table S22"
T.to_csv(OUT / "S14_PRIOR_ENRICHMENT_INTERVALS.csv", index=False); print(T.round(3).to_string(index=False))
