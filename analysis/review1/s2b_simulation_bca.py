"""Q1-013 (with BCa, Review 1 follow-up): calibration of the two-way cluster bootstrap with 21 drug clusters. Components fitted to GDSC2 strict test errors
(PPG-DRN vs XGBoost, each strict replicate). Population delta is analytic. Seed 20261205."""
from common import *
import time; T0 = time.time()
from scipy.stats import t as tdist, norm
W, rm = load(); rng = np.random.default_rng(20261205)
def fit_additive(df, col):
    E = df.pivot_table(index="DRUG_PARENT_ROW", columns="PATHWAY_CELL_ROW", values=col).to_numpy()
    mu = np.nanmean(E); a = np.zeros(E.shape[0]); b = np.zeros(E.shape[1])
    for _ in range(50):
        a = np.nanmean(E - mu - b[None, :], 1); a -= a.mean(); b = np.nanmean(E - mu - a[:, None], 0); b -= b.mean()
    r = E - mu - a[:, None] - b[None, :]
    return dict(mu=mu, sd_d=a.std(ddof=1), sd_c=b.std(ddof=1), sd_e=np.nanstd(r, ddof=1), a=a, b=b)
COMP = []
for r in RUNS[:3]:
    d = W[W.RUN == r].copy(); eA = d.PPG_DRN - d.Y_TRUE; eB = d.XGBOOST - d.Y_TRUE
    d["C"] = (eA + eB) / 2; d["S"] = (eA - eB) / 2
    fc, fs = fit_additive(d, "C"), fit_additive(d, "S")
    COMP.append(dict(run=SHORT[r], c=fc, s=fs, density=len(d) / (d.DRUG_PARENT_ROW.nunique() * d.PATHWAY_CELL_ROW.nunique()),
                     rho_d=np.corrcoef(fc["a"], fs["a"])[0, 1]))
    print(SHORT[r], {k: round(v, 3) for k, v in fc.items() if k.startswith(("mu", "sd"))}, {k: round(v, 3) for k, v in fs.items() if k.startswith(("mu", "sd"))}, "rho_d", round(COMP[-1]["rho_d"], 3))

ND, NC, BB, NSIM = 21, 72, 1000, 2000
def simulate(cp, rho, heavy):
    c, s = cp["c"], cp["s"]
    zd = rng.standard_t(4, size=(ND, 2)) / np.sqrt(2) if heavy else rng.standard_normal((ND, 2))
    ad_c = c["sd_d"] * zd[:, 0]; ad_s = s["sd_d"] * (rho * zd[:, 0] + np.sqrt(1 - rho ** 2) * zd[:, 1])
    bc_c = c["sd_c"] * rng.standard_normal(NC); bc_s = s["sd_c"] * rng.standard_normal(NC)
    C = c["mu"] + ad_c[:, None] + bc_c[None, :] + c["sd_e"] * rng.standard_normal((ND, NC))
    Sx = s["mu"] + ad_s[:, None] + bc_s[None, :] + s["sd_e"] * rng.standard_normal((ND, NC))
    keep = rng.random((ND, NC)) < cp["density"]
    di, ci = np.nonzero(keep); return di, ci, (C + Sx)[keep], (C - Sx)[keep]
def pop_delta(cp, rho):
    c, s = cp["c"], cp["s"]
    m2A = (c["mu"] + s["mu"]) ** 2 + c["sd_d"] ** 2 + c["sd_c"] ** 2 + c["sd_e"] ** 2 + s["sd_d"] ** 2 + s["sd_c"] ** 2 + s["sd_e"] ** 2 + 2 * rho * c["sd_d"] * s["sd_d"]
    m2B = (c["mu"] - s["mu"]) ** 2 + c["sd_d"] ** 2 + c["sd_c"] ** 2 + c["sd_e"] ** 2 + s["sd_d"] ** 2 + s["sd_c"] ** 2 + s["sd_e"] ** 2 - 2 * rho * c["sd_d"] * s["sd_d"]
    return np.sqrt(m2A) - np.sqrt(m2B)
ROWS = []
for cp in COMP:
    # null: rho and s mean chosen so that the population delta is exactly zero
    for scen, rho, heavy in [("null", None, False), ("null, heavy-tailed drug effects", None, True), ("rho=0.3", 0.3, False), ("rho=0.6", 0.6, False)]:
        cpx = {**cp, "s": dict(cp["s"])}
        if rho is None: cpx["s"]["mu"] = 0.0; r_ = 0.0
        else: r_ = rho
        dpop = pop_delta(cpx, r_)
        cov_p = cov_t = rej_p = rej_t = cov_b = rej_b = 0; deltas = []; ses = []
        for k in range(NSIM):
            di, ci, eA, eB = simulate(cpx, r_, heavy)
            w = weights(di, ci, BB, rng)
            dA = np.sqrt((w * eA ** 2).sum(1) / w.sum(1)); dB = np.sqrt((w * eB ** 2).sum(1) / w.sum(1))
            bd = dA - dB; pt = np.sqrt(np.mean(eA ** 2)) - np.sqrt(np.mean(eB ** 2)); se = bd.std(ddof=1)
            lo, hi = np.percentile(bd, [2.5, 97.5]); tl, th = pt - tdist.ppf(0.975, ND - 1) * se, pt + tdist.ppf(0.975, ND - 1) * se
            cov_p += lo <= dpop <= hi; cov_t += tl <= dpop <= th; rej_p += (lo > 0) | (hi < 0); rej_t += (tl > 0) | (th < 0)
            # BCa: bias correction from the bootstrap distribution, acceleration from the delete-one-drug jackknife
            z0 = norm.ppf(np.clip((bd < pt).mean() + 0.5 * (bd == pt).mean(), 1e-6, 1 - 1e-6))
            jk = np.array([np.sqrt(np.mean(eA[di != j] ** 2)) - np.sqrt(np.mean(eB[di != j] ** 2)) for j in np.unique(di)])
            u = jk.mean() - jk; acc = (u ** 3).sum() / (6 * ((u ** 2).sum()) ** 1.5) if (u ** 2).sum() > 0 else 0.0
            zl, zh = norm.ppf(0.025), norm.ppf(0.975)
            a1 = norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl))); a2 = norm.cdf(z0 + (z0 + zh) / (1 - acc * (z0 + zh)))
            bl, bh = np.percentile(bd, [100 * a1, 100 * a2])
            cov_b += bl <= dpop <= bh; rej_b += (bl > 0) | (bh < 0)
            deltas.append(pt); ses.append(se)
        ROWS.append(dict(FITTED_ON=cp["run"], SCENARIO=scen, POP_DELTA=dpop, COVERAGE_PERCENTILE=cov_p / NSIM, COVERAGE_T=cov_t / NSIM, COVERAGE_BCA=cov_b / NSIM,
                         REJECT_PERCENTILE=rej_p / NSIM, REJECT_T=rej_t / NSIM, REJECT_BCA=rej_b / NSIM, MEAN_BOOT_SE=np.mean(ses), SD_OF_ESTIMATES=np.std(deltas, ddof=1),
                         SE_RATIO=np.mean(ses) / np.std(deltas, ddof=1), N_SIM=NSIM, B=BB))
        print(ROWS[-1]["FITTED_ON"], scen, {k: round(v, 3) for k, v in ROWS[-1].items() if isinstance(v, float)}, round(time.time() - T0), "s", flush=True)
pd.DataFrame(ROWS).to_csv(OUT + "P2_F_BOOTSTRAP_CALIBRATION_BCA.csv", index=False)
