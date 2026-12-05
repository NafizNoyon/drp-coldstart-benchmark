"""dcboot core: drug- and cell-clustered (two-way) bootstrap for paired model comparisons in drug response prediction.

Functions from v0.1.0 are unchanged. v0.2.0 adds `compare` (paired comparison with percentile or t interval),
`compare_pooled` (mean over replicate test sets that share drugs or cell lines, joint resampling) and a `ci` option,
following a calibration simulation that showed percentile intervals to be slightly too narrow with about 21 drug clusters."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

Z80 = norm.ppf(0.975) + norm.ppf(0.80)  # 2.80


def two_way_weights(drug, cell, B=2000, rng=None, n_drugs=None, n_cells=None, mode="two"):
    """Multinomial bootstrap weights for each pair: product of a drug weight and a cell-line weight.
    mode: 'two' (drugs and cell lines), 'drug' (drugs only) or 'cell' (cell lines only).
    n_drugs / n_cells: number of draws (defaults to the observed numbers; larger values give projections)."""
    rng = np.random.default_rng(rng)
    du, di = np.unique(np.asarray(drug), return_inverse=True)
    cu, ci = np.unique(np.asarray(cell), return_inverse=True)
    nd = len(du) if n_drugs is None else int(n_drugs)
    nc = len(cu) if n_cells is None else int(n_cells)
    dw = rng.multinomial(nd, np.ones(len(du)) / len(du), size=B) if mode in ("two", "drug") else np.ones((B, len(du)))
    cw = rng.multinomial(nc, np.ones(len(cu)) / len(cu), size=B) if mode in ("two", "cell") else np.ones((B, len(cu)))
    return (dw[:, di] * cw[:, ci]).astype(np.float64)


def _wrmse(w, y, p):
    return np.sqrt((w * (p - y) ** 2).sum(1) / w.sum(1))


def holm(p):
    """Holm step-down adjusted P values."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj


def _p_boot(d):
    return float(min(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)), 1.0))


def compare(y, pa, pb, drug, cell, B=2000, seed=0, ci="percentile", level=0.95):
    """Paired RMSE difference RMSE(a) - RMSE(b) with a two-way cluster bootstrap.
    ci='percentile' (as in the paper's inference tables) or 't' (estimate +- t_{n_drugs-1} * SE; better calibrated
    with few drug clusters). Returns a dict with delta, se, ci_lo, ci_hi, p_boot and mde_80 (= 2.80 * SE)."""
    y, pa, pb = (np.asarray(v, float) for v in (y, pa, pb))
    w = two_way_weights(drug, cell, B, seed)
    d = _wrmse(w, y, pa) - _wrmse(w, y, pb)
    delta = float(np.sqrt(np.mean((pa - y) ** 2)) - np.sqrt(np.mean((pb - y) ** 2)))
    se = float(d.std(ddof=1)); a = (1 - level) / 2
    if ci == "percentile":
        lo, hi = np.percentile(d, [100 * a, 100 * (1 - a)])
    elif ci == "t":
        q = tdist.ppf(1 - a, len(np.unique(drug)) - 1); lo, hi = delta - q * se, delta + q * se
    else:
        raise ValueError("ci must be 'percentile' or 't'")
    return dict(delta=delta, se=se, ci_lo=float(lo), ci_hi=float(hi), p_boot=_p_boot(d), mde_80=float(Z80 * se), n_drugs=int(len(np.unique(drug))),
                n_cells=int(len(np.unique(cell))))


def compare_pooled(frames, a, b, B=2000, seed=0, y="y", drug="drug", cell="cell"):
    """Mean over several test sets (replicates) of RMSE(a) - RMSE(b). Drugs and cell lines are resampled jointly over the
    union of all test sets, so an entity shared by several test sets gets the same weight in each of them."""
    S = pd.concat([f.assign(_r=i) for i, f in enumerate(frames)], ignore_index=True)
    ud, udi = np.unique(S[drug], return_inverse=True); uc, uci = np.unique(S[cell], return_inverse=True)
    rng = np.random.default_rng(seed)
    w = (rng.multinomial(len(ud), np.ones(len(ud)) / len(ud), size=B)[:, udi] * rng.multinomial(len(uc), np.ones(len(uc)) / len(uc), size=B)[:, uci]).astype(float)
    out = []
    for i in range(len(frames)):
        k = (S._r == i).to_numpy(); ww = w[:, k]; sw = ww.sum(1); sw = np.where(sw > 0, sw, np.nan)
        ea, eb = (S.loc[k, a] - S.loc[k, y]).to_numpy() ** 2, (S.loc[k, b] - S.loc[k, y]).to_numpy() ** 2
        out.append(np.sqrt((ww * ea).sum(1) / sw) - np.sqrt((ww * eb).sum(1) / sw))
    d = np.nanmean(out, axis=0); d = d[np.isfinite(d)]
    delta = float(np.mean([np.sqrt(np.mean((f[a] - f[y]) ** 2)) - np.sqrt(np.mean((f[b] - f[y]) ** 2)) for f in frames]))
    se = float(d.std(ddof=1))
    return dict(delta=delta, se=se, ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)), p_boot=_p_boot(d), mde_80=float(Z80 * se),
                n_drugs=int(len(ud)), n_cells=int(len(uc)))


def _se(y, pa, pb, drug, cell, nd, nc, B, rng, mode="two"):
    w = two_way_weights(drug, cell, B, rng, nd, nc, mode)
    return float(np.std(_wrmse(w, y, pa) - _wrmse(w, y, pb), ddof=1))


def power_grid(y, pa, pb, drug, cell, n_drugs, B=1000, seed=0):
    """SE and minimum detectable difference (80% power, two-sided 0.05) for several numbers of test drugs.
    Values above the observed number of drugs resample the observed drugs and are projections."""
    rng = np.random.default_rng(seed); nc = len(np.unique(cell)); nobs = len(np.unique(drug))
    t = pd.DataFrame([dict(n_drugs=nd, se=_se(y, pa, pb, drug, cell, nd, nc, B, rng)) for nd in n_drugs])
    t["mde_80"] = Z80 * t.se; t["projection"] = t.n_drugs > nobs; return t


def drugs_needed(grid, delta, power=0.80, alpha=0.05):
    """Interpolated number of test drugs needed to detect `delta`; returns (n, status). Status 'within grid',
    '<= smallest', 'extrapolated' or 'not reachable'. Treat as indicative: SE estimated from one small test set is noisy."""
    g = grid.sort_values("n_drugs"); n = g.n_drugs.to_numpy(float); se = g.se.to_numpy(float)
    target = abs(delta) / (norm.ppf(1 - alpha / 2) + norm.ppf(power))
    if target >= se[0]: return float(n[0]), "<= smallest"
    for k in range(1, len(n)):
        if se[k] <= target:
            f = (np.log(se[k - 1]) - np.log(target)) / (np.log(se[k - 1]) - np.log(se[k]))
            return float(np.exp(np.log(n[k - 1]) + f * (np.log(n[k]) - np.log(n[k - 1])))), "within grid"
    k, c0 = np.polyfit(np.log(n[-3:]), np.log(se[-3:]), 1)
    if k > -0.05: return float("inf"), "not reachable"
    n_req = float(np.exp((np.log(target) - c0) / k))
    return (float("inf"), "not reachable") if n_req > 20 * n[-1] else (n_req, "extrapolated")


def variance_decomposition(y, pa, pb, drug, cell, B=1000, seed=0):
    """Variance of the paired difference under drug-only, cell-only and two-way resampling. drug_share =
    var_drug_only / (var_drug_only + var_cell_only); it describes test-set sampling only (not seed or split variance)."""
    rng = np.random.default_rng(seed)
    v = {m: _se(y, pa, pb, drug, cell, None, None, B, rng, m) ** 2 for m in ("drug", "cell", "two")}
    return dict(var_drug_only=v["drug"], var_cell_only=v["cell"], var_two_way=v["two"], drug_share=v["drug"] / (v["drug"] + v["cell"]))
