# ==================================================================================================
# NAFIZ — E10R | Review 1, Q1-028: controls for the PPG_DRN explanations (post hoc; no labels, no retraining)
#
# GPU      : ON (T4)      INTERNET : not needed
# ATTACH   : same datasets as E10 (nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint,
#            nafiz-step16-final-biological-prior-checkpoints, nafiz-ppg-drn-artifacts)
#
# Uses the 5 locked FULL checkpoints and the same 1,500-pair samples as E10 (seed 10001). No response labels are read.
# Controls (fixed here before any computation):
#   C1 rankings compared at k = 5% and 10% of pathways: IG (zero baseline, as E10); IG with a training-mean baseline
#      (mean of the TRAIN cell lines in every channel); attention; input magnitude |x - b| (model-free).
#   C2 deletion to the zero baseline AND to the training-mean baseline, each against (a) uniform random pathway sets and
#      (b) magnitude-matched random sets (same number of pathways drawn from each decile of |x - b| as the top set);
#      5 random sets each.
#   C3 prior enrichment of the IG top 5% for the drug's own prior versus 200 permutations in which each pair is given
#      the prior of a random other drug with a prior (shuffled-prior null).
#   C4 export of all 2,123 pathway names (fills the unnamed rows of Table S24).
# ==================================================================================================
import json, time, hashlib, zipfile, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
print("=" * 100); print("NAFIZ — E10R | explanation controls (magnitude-matched deletion, baselines, shuffled prior)"); print("=" * 100)
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E10R"; ROOT.mkdir(parents=True, exist_ok=True)
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
STEPS, MAX_PAIRS, SAMPLE_SEED, KS, N_RANDOM, PAIR_BS, N_PERM, N_PW = 32, 1500, 10001, (0.05, 0.10), 5, 16, 200, 2123
T0 = time.time()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def locate(name, sha=None):
    for h in sorted(WORK.rglob(name)) + sorted(INPUT.rglob(name)):
        if sha is None or sha256_file(h) == sha: return h
    raise FileNotFoundError(f"{name} (SHA {sha})")
def find_one(name):
    hits = sorted(INPUT.rglob(name))
    if len({sha256_file(h) for h in hits}) != 1: raise FileNotFoundError(f"{name}: not exactly one distinct copy")
    return hits[0]
def find_run_dir(run):
    for base in (WORK, INPUT):
        for c in sorted(base.rglob("RUN_COMPLETE.json")):
            if c.parent.name == run and (c.parent / "BEST_CHECKPOINT.pt").exists():
                rc = json.loads(c.read_text())
                if rc.get("variant") == "FULL" and rc.get("stage") == "PPG_DRN-3": return c.parent
    return None

assert torch.cuda.is_available(), "Enable GPU (T4)."
DEV = torch.device("cuda:0")
model_path, data_path = locate("ppg_drn_model.py", MODEL_SHA), locate("ppg_drn_data.py", DATA_SHA)
rep1 = json.loads(locate("PPG1_REPORT.json").read_text())
g = np.load(locate("PPG1_DRUG_GRAPHS_MORGAN.npz", rep1["graph_npz_sha256"]), allow_pickle=True)
pz = np.load(locate("PPG1_DRUG_PATHWAY_PRIOR.npz", rep1["prior_npz_sha256"]), allow_pickle=True)
mns, dns = {}, {}
exec(compile(model_path.read_text(), str(model_path), "exec"), mns); exec(compile(data_path.read_text(), str(data_path), "exec"), dns)
PPGDRN = mns["PPGDRN"]
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"); assert dns["frozen_split_sha"](PAIRS) == EXPECTED_SPLIT_SHA
OMICS = [find_one(n) for n in ("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz",
                               "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz")]
G = {k: torch.as_tensor(g[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
FP = torch.as_tensor(g["morgan_fp"]).to(DEV)
PRIOR_NP, AVAIL_NP = np.asarray(pz["prior"], np.float32), np.asarray(pz["available"], np.float32)
PRIOR, AVAIL = torch.as_tensor(PRIOR_NP).to(DEV), torch.as_tensor(AVAIL_NP).to(DEV)

# ---- C4 pathway names (same lookup as E10, exported in full) -------------------------------------
pidx = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv")).sort_values("PATHWAY_MATRIX_INDEX").reset_index(drop=True)
assert pidx.PATHWAY_MATRIX_INDEX.tolist() == list(range(N_PW))
names = {}
for f in sorted(INPUT.rglob("*.csv")):
    if "REACTOME" not in f.name.upper() and "PATHWAY" not in f.name.upper(): continue
    try:
        cols = pd.read_csv(f, nrows=0).columns
        if "REACTOME_PATHWAY_ID" in cols and "PATHWAY_NAME" in cols:
            t = pd.read_csv(f, usecols=["REACTOME_PATHWAY_ID", "PATHWAY_NAME"]).dropna().drop_duplicates("REACTOME_PATHWAY_ID")
            for k, v in zip(t.REACTOME_PATHWAY_ID.astype(str), t.PATHWAY_NAME.astype(str)): names.setdefault(k, v)
    except Exception:
        pass
pidx["PATHWAY_NAME"] = [names.get(k, "") for k in pidx.REACTOME_PATHWAY_ID.astype(str)]
pidx[["PATHWAY_MATRIX_INDEX", "REACTOME_PATHWAY_ID", "PATHWAY_NAME"]].to_csv(ROOT / "E10R_PATHWAY_NAMES.csv", index=False)
print(f"[C4] pathway names found for {int((pidx.PATHWAY_NAME != '').sum())}/{N_PW} | index 1689: {pidx.REACTOME_PATHWAY_ID[1689]} {pidx.PATHWAY_NAME[1689]} | "
      f"index 2102: {pidx.REACTOME_PATHWAY_ID[2102]} {pidx.PATHWAY_NAME[2102]}")
(ROOT / "E10R_PROTOCOL.json").write_text(json.dumps(dict(stage="E10R", runs=RUNS, steps=STEPS, pairs=MAX_PAIRS, sample_seed=SAMPLE_SEED, k=KS,
    random_sets=N_RANDOM, permutations=N_PERM, rankings=["IG_ZERO", "IG_TRAINMEAN", "ATTENTION", "MAGNITUDE"],
    deletion_baselines=["ZERO", "TRAINMEAN"], random_controls=["UNIFORM", "MAGNITUDE_MATCHED"], labels_read=False), indent=2))

def ig(model, x, d, base):
    B = x.shape[0]; al = (torch.arange(STEPS, device=DEV, dtype=x.dtype) + 0.5) / STEPS
    xs = (base[None, None] + al[:, None, None, None] * (x - base[None])[None]).reshape(STEPS * B, *x.shape[1:]).requires_grad_(True)
    gr = torch.autograd.grad(model(xs, d.repeat(STEPS)).sum(), xs)[0].reshape(STEPS, B, *x.shape[1:]).mean(0)
    return (gr * (x - base[None])).detach()
def masked(model, x, d, keep, base):
    with torch.no_grad():
        return model(torch.where(keep[:, :, None], x, base[None].expand_as(x)), d)
def topmask(score, kk):
    m = torch.zeros_like(score, dtype=torch.bool); m.scatter_(1, torch.argsort(score, 1, descending=True)[:, :kk], True); return m
def matched_random(top, mag, rng):
    """for each pair: random set with the same count per decile of `mag` as the top set (numpy, per pair)."""
    B, P = top.shape; out = np.zeros((B, P), bool)
    for b in range(B):
        dec = np.minimum((np.argsort(np.argsort(mag[b])) * 10) // P, 9)
        for q in range(10):
            n_q = int(top[b, dec == q].sum())
            if n_q: out[b, rng.choice(np.flatnonzero(dec == q), n_q, replace=False)] = True
    return out

rows, prior_rows = [], []
for RUN in RUNS:
    t1 = time.time(); src = find_run_dir(RUN); assert src is not None, f"{RUN}: locked run folder not found"
    rc3 = json.loads((src / "RUN_COMPLETE.json").read_text()); ck = src / "BEST_CHECKPOINT.pt"
    assert sha256_file(ck) == rc3["best_checkpoint_sha256"], f"{RUN}: checkpoint SHA"
    fr = dns["load_run_frame"](PAIRS, RUN); train_cells = sorted(set(fr.loc[fr.SPLIT == "TRAIN", "PATHWAY_CELL_ROW"]))
    X, _ = dns["build_cell_tensor"](*OMICS, train_cells); Xg = torch.as_tensor(X).to(DEV)
    TM = Xg[torch.as_tensor(train_cells, device=DEV)].mean(0)            # training-mean baseline [P, C]
    Z = torch.zeros_like(TM)
    te = fr[fr.SPLIT == "TEST"].reset_index(drop=True)
    sel = np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(te), size=min(MAX_PAIRS, len(te)), replace=False)); te = te.iloc[sel].reset_index(drop=True)
    model = PPGDRN(G, FP, PRIOR, AVAIL, variant="FULL").to(DEV); model.load_state_dict(torch.load(ck, map_location=DEV)); model.eval()
    for p_ in model.parameters(): p_.requires_grad_(False)
    cells = torch.as_tensor(te.PATHWAY_CELL_ROW.to_numpy().copy()).to(DEV); drugs = torch.as_tensor(te.DRUG_PARENT_ROW.to_numpy().copy()).to(DEV)
    n = len(te); acc = {}; IGZ_ALL = np.zeros((n, N_PW), np.float32); rng = np.random.default_rng(SAMPLE_SEED + 7)
    for i in range(0, n, PAIR_BS):
        j = min(i + PAIR_BS, n); x, d = Xg[cells[i:j]], drugs[i:j]
        with torch.no_grad():
            fx = model(x, d); _, att = model(x, d, return_attention=True)
        s_igz = ig(model, x, d, Z).abs().sum(-1); s_igm = ig(model, x, d, TM).abs().sum(-1)
        IGZ_ALL[i:j] = s_igz.cpu().numpy()
        for base_name, base in (("ZERO", Z), ("TRAINMEAN", TM)):
            mag = (x - base[None]).abs().sum(-1)
            scores = {"IG_ZERO": s_igz, "IG_TRAINMEAN": s_igm, "ATTENTION": att.mean(1), "MAGNITUDE": mag}
            mag_np = mag.cpu().numpy()
            for k in KS:
                kk = max(1, int(round(k * N_PW)))
                for rk, sc in scores.items():
                    top = topmask(sc, kk); dtop = (fx - masked(model, x, d, ~top, base)).abs()
                    du = torch.zeros_like(dtop); dm = torch.zeros_like(dtop); top_np = top.cpu().numpy()
                    for _ in range(N_RANDOM):
                        ru = topmask(torch.rand(sc.shape, device=DEV), kk)
                        rmm = torch.as_tensor(matched_random(top_np, mag_np, rng), device=DEV)
                        du += (fx - masked(model, x, d, ~ru, base)).abs() / N_RANDOM
                        dm += (fx - masked(model, x, d, ~rmm, base)).abs() / N_RANDOM
                    key = (base_name, k, rk)
                    a = acc.setdefault(key, dict(top=[], uni=[], mm=[]))
                    a["top"].append(dtop.cpu().numpy()); a["uni"].append(du.cpu().numpy()); a["mm"].append(dm.cpu().numpy())
    for (base_name, k, rk), a in acc.items():
        t_, u_, m_ = (np.concatenate(a[z]) for z in ("top", "uni", "mm"))
        rows.append(dict(RUN=RUN, DELETION_BASELINE=base_name, K=k, RANKING=rk, N_PAIRS=n, MEAN_DEL_TOP=t_.mean(),
                         RATIO_VS_UNIFORM=t_.mean() / u_.mean(), RATIO_VS_MAGNITUDE_MATCHED=t_.mean() / m_.mean(),
                         FRAC_TOP_GT_UNIFORM=(t_ > u_).mean(), FRAC_TOP_GT_MAGNITUDE_MATCHED=(t_ > m_).mean()))
    # ---- C3 shuffled-prior null for the IG (zero baseline) top 5%
    dr = te.DRUG_PARENT_ROW.to_numpy(); kk5 = int(round(0.05 * N_PW)); top5 = np.argsort(-IGZ_ALL, 1)[:, :kk5]
    ok = np.array([AVAIL_NP[x] >= 0.5 and PRIOR_NP[x].sum() > 0 for x in dr])
    def enrich(prior_rows_idx):
        v = []
        for r, pr_drug in zip(np.flatnonzero(ok), prior_rows_idx):
            pr = PRIOR_NP[pr_drug] > 0; v.append(pr[top5[r]].mean() / pr.mean())
        return float(np.median(v)) if v else np.nan
    own = enrich(dr[ok]); pool = np.unique(dr[ok]); prng = np.random.default_rng(SAMPLE_SEED + 11); null = []
    for _ in range(N_PERM):
        sh = np.array([prng.choice(pool[pool != x]) if len(pool) > 1 else x for x in dr[ok]]); null.append(enrich(sh))
    null = np.array(null)
    prior_rows.append(dict(RUN=RUN, PAIRS_WITH_PRIOR=int(ok.sum()), DRUGS_WITH_PRIOR=len(pool), OWN_PRIOR_ENRICHMENT=own,
                           SHUFFLED_MEDIAN=float(np.median(null)), SHUFFLED_P95=float(np.percentile(null, 95)),
                           P_PERM=float((1 + (null >= own).sum()) / (1 + len(null)))))
    pd.DataFrame(rows).to_csv(ROOT / "E10R_FAITHFULNESS_CONTROLS.csv", index=False); pd.DataFrame(prior_rows).to_csv(ROOT / "E10R_PRIOR_SHUFFLE.csv", index=False)
    r5 = pd.DataFrame(rows); r5 = r5[(r5.RUN == RUN) & (r5.K == 0.05)]
    print(f"\n{RUN} | {n} pairs | {time.time() - t1:.0f}s")
    print(r5[["DELETION_BASELINE", "RANKING", "RATIO_VS_UNIFORM", "RATIO_VS_MAGNITUDE_MATCHED", "FRAC_TOP_GT_MAGNITUDE_MATCHED"]].round(2).to_string(index=False))
    print(f"    prior enrichment own {own:.2f}x | shuffled median {np.median(null):.2f}x (95th pct {np.percentile(null, 95):.2f}) | P = {prior_rows[-1]['P_PERM']:.3f}")
    del model, Xg; torch.cuda.empty_cache()

z = WORK / "NAFIZ_E10R.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in sorted(ROOT.iterdir()): f.write(p, f"NAFIZ_E10R/{p.name}")
print(f"\n[done] {z} | {(time.time() - T0) / 60:.1f} min | labels read: none")
