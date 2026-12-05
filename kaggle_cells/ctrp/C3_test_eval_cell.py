# ==================================================================================================
# NAFIZ | CTRP-C3 | SINGLE TEST READ + METRICS + TWO-WAY BOOTSTRAP + POWER-LAW TEST (CPU)
# Needs : C2 lock (/kaggle/working/NAFIZ_CTRP/C2 or NAFIZ_CTRP_C2.zip attached) + raw CTRPv2.csv + 18B index
# Output: /kaggle/working/NAFIZ_CTRP/C3/*.csv + CTRP_C3_REPORT.json -> NAFIZ_CTRP_C3.zip
# Statistics are the dcboot v0.1.0 functions (copied verbatim below) with the protocol settings.
# ==================================================================================================
import json, time, hashlib, zipfile, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr, rankdata
warnings.filterwarnings("ignore")

ROOT, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
BASE = ROOT / "NAFIZ_CTRP"; OUT = BASE / "C3"; OUT.mkdir(parents=True, exist_ok=True)
sha_b = lambda b: hashlib.sha256(b).hexdigest()
def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def find_any(name):
    for b in (BASE, INPUT):
        h = sorted(b.rglob(name))
        if h: return h[0]
    raise FileNotFoundError(name)

# ---- dcboot v0.1.0 core (verbatim) ----------------------------------------------------------------
def two_way_weights(drug, cell, B=2000, rng=None, n_drugs=None, n_cells=None, mode="two"):
    rng = np.random.default_rng(rng)
    du, di = np.unique(np.asarray(drug), return_inverse=True)
    cu, ci = np.unique(np.asarray(cell), return_inverse=True)
    nd = len(du) if n_drugs is None else int(n_drugs)
    nc = len(cu) if n_cells is None else int(n_cells)
    dw = rng.multinomial(nd, np.ones(len(du)) / len(du), size=B) if mode in ("two", "drug") else np.ones((B, len(du)))
    cw = rng.multinomial(nc, np.ones(len(cu)) / len(cu), size=B) if mode in ("two", "cell") else np.ones((B, len(cu)))
    return (dw[:, di] * cw[:, ci]).astype(np.float64)
def _wrmse(w, y, p): return np.sqrt((w * (p - y) ** 2).sum(1) / w.sum(1))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj
def _se(y, pa, pb, drug, cell, nd, nc, B, rng, mode="two"):
    w = two_way_weights(drug, cell, B, rng, nd, nc, mode)
    return float(np.std(_wrmse(w, y, pa) - _wrmse(w, y, pb), ddof=1))
def power_grid(y, pa, pb, drug, cell, n_drugs, B=1000, seed=0):
    rng = np.random.default_rng(seed); nc = len(np.unique(cell))
    t = pd.DataFrame([dict(n_drugs=nd, se=_se(y, pa, pb, drug, cell, nd, nc, B, rng)) for nd in n_drugs])
    t["mde_80"] = (norm.ppf(0.975) + norm.ppf(0.80)) * t.se; return t
def drugs_needed(grid, delta, power=0.80, alpha=0.05):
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
    rng = np.random.default_rng(seed)
    v = {m: _se(y, pa, pb, drug, cell, None, None, B, rng, m) ** 2 for m in ("drug", "cell", "two")}
    return dict(var_drug_only=v["drug"], var_cell_only=v["cell"], var_two_way=v["two"], drug_share=v["drug"] / (v["drug"] + v["cell"]))

# --------------------------------------------------------------------------------------------------
# 0. LOCK CHECK (before any TEST label is touched)
# --------------------------------------------------------------------------------------------------
print("[0] LOCK CHECK")
P = json.loads(find_any("CTRP_C1_PROTOCOL.json").read_text())
PH = sha_b(json.dumps(P, sort_keys=True, separators=(",", ":")).encode())
lock = json.loads(find_any("CTRP_C2_LOCK.json").read_text())
assert lock["protocol_sha256"] == PH and lock["test_labels_used"] is False
C2 = find_any("CTRP_C2_LOCK.json").parent
for rr in range(1, 6):
    assert sha_f(C2 / f"R{rr}_TEST_PREDICTIONS.parquet") == lock["predictions"][f"R{rr}"], f"R{rr} predictions changed"
assert not (OUT / "TEST_OPENED.json").exists() or json.loads((OUT / "TEST_OPENED.json").read_text())["lock"] == lock["predictions"], \
    "TEST already opened against different predictions"
(OUT / "TEST_OPENED.json").write_text(json.dumps(dict(opened_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                      protocol_sha256=PH, lock=lock["predictions"]), indent=2))
print(f"    protocol {PH[:12]} | 5 prediction files match lock | locked {lock['locked_at']} | TEST opened now")
INF = {rr: json.loads((C2 / f"R{rr}_DONE.json").read_text()) for rr in range(1, 6)}

# --------------------------------------------------------------------------------------------------
# 1. LABELS (same aggregation as C2)
# --------------------------------------------------------------------------------------------------
pairs = pd.read_parquet(find_any("CTRP_C0_PAIRS.parquet")).sort_values("CTRP_PAIR_INDEX").reset_index(drop=True)
drugs = pd.read_csv(find_any("CTRP_C0_DRUGS.csv"), dtype={"pubchem_id": str})
cells = pd.read_csv(sorted(INPUT.rglob("18B_PRIMARY_PATHWAY_CELL_INDEX.csv"))[0])
F_RESP = next(p for p in (BASE / "raw").rglob("CTRPv2.csv") if "DIPK" not in str(p))
r = pd.read_csv(F_RESP, usecols=["cellosaurus_id", "pubchem_id", "AUC_curvecurator", "IC50_curvecurator",
                                 "area_under_curve"], dtype={"pubchem_id": str}, low_memory=False)
r["pubchem_id"] = r.pubchem_id.str.strip().str.replace(r"\.0$", "", regex=True)
r["PATHWAY_CELL_ROW"] = r.cellosaurus_id.astype(str).str.strip().map(
    dict(zip(cells.CANONICAL_CELL_ID.astype(str), cells.PATHWAY_CELL_INDEX.astype(int))))
r["PARENT_INCHIKEY"] = r.pubchem_id.map(dict(zip(drugs.pubchem_id, drugs.PARENT_INCHIKEY)))
r = r.dropna(subset=["PATHWAY_CELL_ROW", "PARENT_INCHIKEY"])
for c in ("AUC_curvecurator", "IC50_curvecurator", "area_under_curve"): r[c] = pd.to_numeric(r[c], errors="coerce")
r["LN_IC50"] = np.log(r.IC50_curvecurator.where(r.IC50_curvecurator > 0))
r = r[np.isfinite(r.AUC_curvecurator)]
lab = (r.groupby(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"])
        .agg(AUC=("AUC_curvecurator", "mean"), LN_IC50=("LN_IC50", "mean"), AUC_CTRP=("area_under_curve", "mean")).reset_index())
lab["PATHWAY_CELL_ROW"] = lab.PATHWAY_CELL_ROW.astype(int)
lab = pairs[["CTRP_PAIR_INDEX", "PARENT_INCHIKEY", "PATHWAY_CELL_ROW"]].merge(lab, how="left", on=["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"])
del r

# --------------------------------------------------------------------------------------------------
# 2. EVALUATION
# --------------------------------------------------------------------------------------------------
def within(y, p, g, min_n=5):
    d = pd.DataFrame(dict(y=y, p=p, g=g)); v = []
    for _, s in d.groupby("g"):
        if len(s) >= min_n and s.p.std() > 1e-12 and s.y.std() > 1e-12: v.append(spearmanr(s.y, s.p)[0])
    return float(np.nanmean(v)) if v else np.nan
def level(y, p, g):
    d = pd.DataFrame(dict(y=y, p=p, g=g)).groupby("g").mean()
    return np.nan if d.p.std() < 1e-12 else float(spearmanr(d.y, d.p)[0])

B, SEED = P["inference"]["B"], P["inference"]["seed"]
M_ROWS, C_ROWS, PL_ROWS, VD_ROWS, DN_ROWS = [], [], [], [], []
t0 = time.time()
for rr in range(1, 6):
    pr = pd.read_parquet(C2 / f"R{rr}_TEST_PREDICTIONS.parquet").merge(lab, on="CTRP_PAIR_INDEX", how="left")
    for L in ("AUC", "LN_IC50", "AUC_CTRP"):
        models = [c.split("__")[1] for c in pr.columns if c.startswith(L + "__")]
        sd_tr = INF[rr][L]["train_sd"]
        se_by_k = {}
        for k, keep in ((21, [21]), (48, [21, 48]), (96, [21, 48, 96])):
            d = pr[pr.NEST.isin(keep) & np.isfinite(pr[L])]
            y, dg, cl = d[L].to_numpy(float), d.PARENT_INCHIKEY.to_numpy(), d.PATHWAY_CELL_ROW.to_numpy()
            pm = {m: d[f"{L}__{m}"].to_numpy(float) for m in models}
            w = two_way_weights(dg, cl, B, SEED)
            rb = {m: _wrmse(w, y, p) for m, p in pm.items()}
            for m, p in pm.items():
                e = p - y; const = np.std(p) < 1e-12
                M_ROWS.append(dict(REPLICATE=rr, LABEL=L, N_DRUGS=k, MODEL=m, N_PAIRS=len(y), N_CELLS=len(np.unique(cl)),
                    RMSE=float(np.sqrt(np.mean(e ** 2))), RMSE_LO=np.percentile(rb[m], 2.5), RMSE_HI=np.percentile(rb[m], 97.5),
                    MAE=float(np.mean(np.abs(e))), R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                    PCC=np.nan if const else float(np.corrcoef(y, p)[0, 1]), SCC=np.nan if const else float(spearmanr(y, p)[0]),
                    WITHIN_DRUG_SCC=within(y, p, dg), WITHIN_CELL_SCC=within(y, p, cl), DRUG_LEVEL_SCC=level(y, p, dg),
                    RMSE_OVER_TRAIN_SD=float(np.sqrt(np.mean(e ** 2))) / sd_tr))
            rows = []
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    dd = rb[a] - rb[b]; pv = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / B)
                    se = float(np.std(dd, ddof=1)); se_by_k[(k, a, b)] = se
                    rows.append(dict(REPLICATE=rr, LABEL=L, N_DRUGS=k, MODEL_A=a, MODEL_B=b,
                                     DELTA_RMSE=float(np.sqrt(np.mean((pm[a] - y) ** 2)) - np.sqrt(np.mean((pm[b] - y) ** 2))),
                                     CI_LO=np.percentile(dd, 2.5), CI_HI=np.percentile(dd, 97.5), P=min(pv, 1.0), SE=se,
                                     MDE_80=2.80 * se, MDE_OVER_TRAIN_SD=2.80 * se / sd_tr))
            t = pd.DataFrame(rows); t["P_HOLM"] = holm(t.P)
            sig = (t.P_HOLM < 0.05) & ((t.CI_HI < 0) | (t.CI_LO > 0))
            t["VERDICT"] = np.where(sig & (t.DELTA_RMSE < 0), "A better", np.where(sig & (t.DELTA_RMSE > 0), "A worse", "not distinguishable"))
            C_ROWS += t.to_dict("records")
            if k == 96:
                for a, b in [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]:
                    if a == "GLOBAL_MEAN" and L != "AUC": continue
                    vd = variance_decomposition(y, pm[a], pm[b], dg, cl, 1000, SEED)
                    VD_ROWS.append(dict(REPLICATE=rr, LABEL=L, MODEL_A=a, MODEL_B=b, **vd))
                    if L == "AUC":
                        g = power_grid(y, pm[a], pm[b], dg, cl, (21, 48, 96, 192, 384, 768), 1000, SEED)
                        delta = float(np.sqrt(np.mean((pm[a] - y) ** 2)) - np.sqrt(np.mean((pm[b] - y) ** 2)))
                        n, st = drugs_needed(g, delta)
                        DN_ROWS.append(dict(REPLICATE=rr, MODEL_A=a, MODEL_B=b, DELTA_RMSE=delta, DRUGS_NEEDED=n, STATUS=st,
                                            **{f"SE_{int(x)}": s for x, s in zip(g.n_drugs, g.se)}))
        for (k, a, b), se in se_by_k.items():
            if k == 21: continue
            pred = se_by_k[(21, a, b)] * np.sqrt(21 / k)
            PL_ROWS.append(dict(REPLICATE=rr, LABEL=L, MODEL_A=a, MODEL_B=b, N_DRUGS=k, SE_OBS=se, SE_PRED=pred,
                                RATIO=se / pred, WITHIN_25PCT=bool(0.75 <= se / pred <= 1.25)))
    print(f"    R{rr} evaluated ({time.time() - t0:.0f} s)")

Mt, Ct, PLt, VDt, DNt = map(pd.DataFrame, (M_ROWS, C_ROWS, PL_ROWS, VD_ROWS, DN_ROWS))
for n, t in (("METRICS", Mt), ("COMPARE", Ct), ("POWERLAW", PLt), ("VARDECOMP", VDt), ("DRUGS_NEEDED", DNt)):
    t.to_csv(OUT / f"CTRP_C3_{n}.csv", index=False)

# --------------------------------------------------------------------------------------------------
# 3. SUMMARY
# --------------------------------------------------------------------------------------------------
pd.set_option("display.width", 220)
print("\n[3a] AUC, 96 test drugs: RMSE (and within-drug SCC) per replicate")
x = Mt[(Mt.LABEL == "AUC") & (Mt.N_DRUGS == 96)]
print(x.pivot(index="MODEL", columns="REPLICATE", values="RMSE").round(4).to_string())
print(x.groupby("MODEL")[["RMSE", "PCC", "SCC", "WITHIN_DRUG_SCC", "WITHIN_CELL_SCC", "DRUG_LEVEL_SCC"]].mean().round(4).to_string())
print("\n[3b] Verdicts (claim rule) by label and test size, counts over 5 replicates x model pairs")
print(Ct.groupby(["LABEL", "N_DRUGS", "VERDICT"]).size().unstack(fill_value=0).to_string())
print("\n[3c] AUC pairwise, 96 drugs (replicate mean delta | n replicates with claim)")
c = Ct[(Ct.LABEL == "AUC") & (Ct.N_DRUGS == 96)]
print(c.groupby(["MODEL_A", "MODEL_B"]).agg(DELTA=("DELTA_RMSE", "mean"), MDE=("MDE_80", "mean"),
      MDE_SD=("MDE_OVER_TRAIN_SD", "mean"), CLAIMS=("VERDICT", lambda v: int((v != "not distinguishable").sum()))).round(4).to_string())
print("\n[3d] MDE in TRAIN-SD units by test size (AUC, median over pairs and replicates)")
print(Ct[Ct.LABEL == "AUC"].groupby("N_DRUGS").MDE_OVER_TRAIN_SD.median().round(3).to_string())
print("\n[3e] POWER-LAW TEST  SE(n) = SE(21) * sqrt(21/n)")
prim = PLt[(PLt.LABEL == "AUC") & (PLt.MODEL_A == "RIDGE") & (PLt.MODEL_B == "XGB_FIXED")]
print("    primary (AUC, RIDGE vs XGB_FIXED):"); print(prim[["REPLICATE", "N_DRUGS", "SE_OBS", "SE_PRED", "RATIO", "WITHIN_25PCT"]].round(4).to_string(index=False))
print("    all pairs/labels: share within +-25% by n:", PLt.groupby("N_DRUGS").WITHIN_25PCT.mean().round(3).to_dict(),
      "| median ratio:", PLt.groupby("N_DRUGS").RATIO.median().round(3).to_dict())
print("\n[3f] DRUG SHARE of variance (96 drugs):", VDt.groupby("LABEL").drug_share.agg(["median", "min", "max"]).round(3).to_dict("index"))
print("\n[3g] DRUGS NEEDED for observed AUC differences (80% power):")
print(DNt.groupby(["MODEL_A", "MODEL_B"]).agg(DELTA=("DELTA_RMSE", "mean"), N_MEDIAN=("DRUGS_NEEDED", "median"),
      STATUS=("STATUS", lambda s: ",".join(sorted(set(s))))).round(4).to_string())

rep = dict(stage="CTRP-C3", protocol_sha256=PH, lock=lock["predictions"], B=B, seed=SEED,
           primary_powerlaw_all_within_25pct=bool(prim.WITHIN_25PCT.all()),
           files={p.name: sha_f(p) for p in sorted(OUT.glob("CTRP_C3_*.csv"))})
(OUT / "CTRP_C3_REPORT.json").write_text(json.dumps(rep, indent=2))
with zipfile.ZipFile(ROOT / "NAFIZ_CTRP_C3.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()): z.write(p, p.relative_to(ROOT))
print(f"\n[4] saved {ROOT / 'NAFIZ_CTRP_C3.zip'} | {time.time() - t0:.0f} s")
