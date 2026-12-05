# ==================================================================================================
# NAFIZ — E10
# PPG_DRN EXPLAINABILITY: Integrated Gradients, attention, faithfulness, stability, prior enrichment
#
# GPU      : ON (T4)
# INTERNET : not needed
# ATTACH   : nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint,
#            nafiz-step16-final-biological-prior-checkpoints, nafiz-ppg-drn-artifacts
#
# Uses ONLY the 5 locked FULL checkpoints (Strict R1-R3, Scaffold R1, Cell R1). Nothing is retrained,
# no TEST metric is recomputed for decisions. Explanations are computed on TEST pairs (unseen entities).
# Protocol (written to E10_PROTOCOL.json before any attribution is computed):
#   * IG on the cell input x [2123 pathways x 6 channels], baseline = 0 (= TRAIN mean for z channels,
#     absent for fraction/flag channels), 32 midpoint steps; pathway score = sum_c |IG|.
#   * Up to 1,500 TEST pairs per run (all strict TEST pairs; random 1,500 for Scaffold/Cell, seed 10001).
#   * Faithfulness: deletion (top-k pathways -> baseline) and insertion (only top-k kept) at k = 5/10/20%,
#     each vs 5 random pathway sets of the same size.
#   * Stability: Spearman + top-50 Jaccard of global pathway importance between runs.
#   * Prior enrichment: share of the top-5% IG pathways that are in the drug's target-pathway prior / expected.
#   * IG vs attention agreement (per-pair Spearman). No causal claims.
# Restart-safe: finished runs are reused.
# ==================================================================================================

import json, time, hashlib, zipfile, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

print("=" * 100)
print("NAFIZ — E10 | PPG_DRN EXPLAINABILITY (IG, attention, faithfulness, stability, prior enrichment)")
print("=" * 100)
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E10"; ROOT.mkdir(parents=True, exist_ok=True)
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
RUNS = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
STEPS, MAX_PAIRS, SAMPLE_SEED, KS, N_RANDOM, TOPN_STAB, PAIR_BS = 32, 1500, 10001, (0.05, 0.10, 0.20), 5, 50, 16
CH_NAMES = ["EXPRESSION", "DAMAGING", "CNV", "CNV_FRACTION", "CNV_OBSERVED", "DAMAGING_OBSERVED"]
N_PW = 2123
T0 = time.time(); gates = {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def locate(name, sha=None):
    for h in sorted(WORK.rglob(name)) + sorted(INPUT.rglob(name)):
        if sha is None or sha256_file(h) == sha:
            return h
    raise FileNotFoundError(f"{name} (SHA {sha})")
def find_one(name):
    hits = sorted(INPUT.rglob(name))
    if len({sha256_file(h) for h in hits}) != 1:
        raise FileNotFoundError(f"{name}: not exactly one distinct copy")
    return hits[0]
def find_run_dir(run):
    for base in (WORK, INPUT):
        for c in sorted(base.rglob("RUN_COMPLETE.json")):
            if c.parent.name == run and (c.parent / "BEST_CHECKPOINT.pt").exists():
                rc = json.loads(c.read_text())
                if rc.get("variant") == "FULL" and rc.get("stage") == "PPG_DRN-3":
                    return c.parent
    return None

assert torch.cuda.is_available(), "Enable GPU (T4)."
DEV = torch.device("cuda:0")

# --------------------------------------------------------------------------------------------------
# 0. FROZEN CODE, DATA, PROTOCOL
# --------------------------------------------------------------------------------------------------
print("\n[0] FROZEN CODE, DATA, PROTOCOL")
model_path, data_path = locate("ppg_drn_model.py", MODEL_SHA), locate("ppg_drn_data.py", DATA_SHA)
rep1 = json.loads(locate("PPG1_REPORT.json").read_text())
g = np.load(locate("PPG1_DRUG_GRAPHS_MORGAN.npz", rep1["graph_npz_sha256"]), allow_pickle=True)
pz = np.load(locate("PPG1_DRUG_PATHWAY_PRIOR.npz", rep1["prior_npz_sha256"]), allow_pickle=True)
mns, dns = {}, {}
exec(compile(model_path.read_text(), str(model_path), "exec"), mns)
exec(compile(data_path.read_text(), str(data_path), "exec"), dns)
PPGDRN = mns["PPGDRN"]
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
gates["FROZEN_SPLIT_SHA"] = dns["frozen_split_sha"](PAIRS) == EXPECTED_SPLIT_SHA
assert gates["FROZEN_SPLIT_SHA"]
OMICS = [find_one(n) for n in ("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz",
                               "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz")]
G = {k: torch.as_tensor(g[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
FP = torch.as_tensor(g["morgan_fp"]).to(DEV)
PRIOR_NP, AVAIL_NP = np.asarray(pz["prior"], np.float32), np.asarray(pz["available"], np.float32)
PRIOR, AVAIL = torch.as_tensor(PRIOR_NP).to(DEV), torch.as_tensor(AVAIL_NP).to(DEV)
drug_keys = np.asarray(g["parent_inchikey"]).astype(str)

# pathway identities (+ names if any frozen table carries them)
pidx = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv")).sort_values("PATHWAY_MATRIX_INDEX").reset_index(drop=True)
gates["PATHWAY_INDEX_2123"] = len(pidx) == N_PW and pidx.PATHWAY_MATRIX_INDEX.tolist() == list(range(N_PW))
PW_ID = pidx.REACTOME_PATHWAY_ID.astype(str).to_numpy()
names = {}
for f in sorted(INPUT.rglob("*.csv")):
    if "REACTOME" not in f.name.upper() and "PATHWAY" not in f.name.upper():
        continue
    try:
        cols = pd.read_csv(f, nrows=0).columns
        if "REACTOME_PATHWAY_ID" in cols and "PATHWAY_NAME" in cols:
            t = pd.read_csv(f, usecols=["REACTOME_PATHWAY_ID", "PATHWAY_NAME"]).dropna().drop_duplicates("REACTOME_PATHWAY_ID")
            for k, v in zip(t.REACTOME_PATHWAY_ID.astype(str), t.PATHWAY_NAME.astype(str)):
                names.setdefault(k, v)
    except Exception:
        pass
PW_NAME = np.array([names.get(k, "") for k in PW_ID])
print(f"    code/data/graph/prior/split SHA exact | pathway names found for {int((PW_NAME != '').sum())}/{N_PW}")

proto_path = ROOT / "E10_PROTOCOL.json"
protocol = dict(stage="E10", runs=RUNS, attribution="Integrated Gradients on cell input, baseline 0, midpoint Riemann",
                steps=STEPS, max_pairs_per_run=MAX_PAIRS, sample_seed=SAMPLE_SEED, deletion_insertion_k=KS,
                random_sets=N_RANDOM, stability_topn=TOPN_STAB, prior_enrichment_k=0.05,
                model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA, frozen_split_sha256=EXPECTED_SPLIT_SHA,
                note="post-TEST explanation of locked checkpoints; no retraining, no model selection, no causal claims")
if proto_path.exists():
    old = json.loads(proto_path.read_text()); old.pop("protocol_sha256", None)
    assert old == protocol, "E10 protocol changed after start"
protocol["protocol_sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
proto_path.write_text(json.dumps(protocol, indent=2))
print("    protocol SHA", protocol["protocol_sha256"][:16], "...")

# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def fwd(model, x, d):
    return model(x, d)

def integrated_gradients(model, x, d):
    """x [B,P,C], d [B] -> IG [B,P,C], f(x) [B], f(0) [B]"""
    B = x.shape[0]
    alphas = (torch.arange(STEPS, device=DEV, dtype=x.dtype) + 0.5) / STEPS
    xs = (alphas[:, None, None, None] * x[None]).reshape(STEPS * B, *x.shape[1:]).requires_grad_(True)
    out = model(xs, d.repeat(STEPS))
    grad = torch.autograd.grad(out.sum(), xs)[0].reshape(STEPS, B, *x.shape[1:]).mean(0)
    with torch.no_grad():
        fx, f0 = model(x, d), model(torch.zeros_like(x), d)
    return (grad * x).detach(), fx, f0

def masked_eval(model, x, d, keep_mask):
    """keep_mask [B,P] bool: pathways kept at their value; others set to baseline 0."""
    with torch.no_grad():
        return model(x * keep_mask[:, :, None].to(x.dtype), d)

# --------------------------------------------------------------------------------------------------
# 1. PER-RUN ATTRIBUTION
# --------------------------------------------------------------------------------------------------
summary_rows, global_imp = [], {}
for RUN in RUNS:
    print("\n" + "-" * 100); print("RUN", RUN)
    rdir = ROOT / RUN; rdir.mkdir(exist_ok=True)
    done = rdir / "E10_RUN_COMPLETE.json"
    if done.exists():
        rc = json.loads(done.read_text()); summary_rows.append(rc["summary"])
        global_imp[RUN] = np.load(rdir / "E10_PAIR_PATHWAY_IG.npz")["global_importance"]
        print("    reused finished run"); continue
    src = find_run_dir(RUN)
    assert src is not None, f"{RUN}: locked PPG_DRN-3 run folder (RUN_COMPLETE.json + BEST_CHECKPOINT.pt) not found"
    rc3 = json.loads((src / "RUN_COMPLETE.json").read_text())
    ck = src / "BEST_CHECKPOINT.pt"
    g_ck = sha256_file(ck) == rc3["best_checkpoint_sha256"]
    gates[f"{RUN}_CHECKPOINT_SHA"] = g_ck
    assert g_ck, f"{RUN}: checkpoint SHA mismatch"
    fr = dns["load_run_frame"](PAIRS, RUN)
    train_cells = sorted(set(fr.loc[fr.SPLIT == "TRAIN", "PATHWAY_CELL_ROW"]))
    X, scaler = dns["build_cell_tensor"](*OMICS, train_cells)
    Xg = torch.as_tensor(X).to(DEV)
    te = fr[fr.SPLIT == "TEST"].reset_index(drop=True)
    tp = pd.read_csv(src / "TEST_PREDICTIONS.csv")
    te = te.merge(tp[["IMPLEMENTATION_PAIR_INDEX", "Y_PRED_FULL"]], on="IMPLEMENTATION_PAIR_INDEX", how="left", validate="one_to_one")
    gates[f"{RUN}_TEST_PAIRS_MATCH_LOCKED_PREDICTIONS"] = bool(te.Y_PRED_FULL.notna().all() and len(te) == len(tp))
    rng = np.random.default_rng(SAMPLE_SEED)
    sel = np.sort(rng.choice(len(te), size=min(MAX_PAIRS, len(te)), replace=False))
    te = te.iloc[sel].reset_index(drop=True)
    model = PPGDRN(G, FP, PRIOR, AVAIL, variant="FULL").to(DEV)
    model.load_state_dict(torch.load(ck, map_location=DEV)); model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    cells = torch.as_tensor(te.PATHWAY_CELL_ROW.to_numpy().copy()).to(DEV)
    drugs = torch.as_tensor(te.DRUG_PARENT_ROW.to_numpy().copy()).to(DEV)
    n = len(te); P = N_PW
    IGP = np.zeros((n, P), np.float32); IGS = np.zeros((n, P), np.float32); CH = np.zeros(6, np.float64)
    ATT = np.zeros((n, P), np.float32); FX = np.zeros(n); F0 = np.zeros(n); IGSUM = np.zeros(n)
    rows_f = []
    t0 = time.time()
    for i in range(0, n, PAIR_BS):
        j = min(i + PAIR_BS, n)
        x, d = Xg[cells[i:j]], drugs[i:j]
        ig, fx, f0 = integrated_gradients(model, x, d)
        with torch.no_grad():
            _, att = model(x, d, return_attention=True)
        a = ig.abs()
        IGP[i:j] = a.sum(-1).cpu().numpy(); IGS[i:j] = ig.sum(-1).cpu().numpy()
        CH += a.sum((0, 1)).double().cpu().numpy()
        ATT[i:j] = att.mean(1).cpu().numpy()
        FX[i:j] = fx.cpu().numpy(); F0[i:j] = f0.cpu().numpy(); IGSUM[i:j] = ig.sum((1, 2)).cpu().numpy()
        # faithfulness
        score = a.sum(-1)
        order = torch.argsort(score, dim=1, descending=True)
        B = j - i
        for k in KS:
            kk = max(1, int(round(k * P)))
            top = torch.zeros(B, P, dtype=torch.bool, device=DEV); top.scatter_(1, order[:, :kk], True)
            del_top = (fx - masked_eval(model, x, d, ~top)).abs()
            ins_top = (masked_eval(model, x, d, top) - f0).abs()
            del_r, ins_r = torch.zeros(B, device=DEV), torch.zeros(B, device=DEV)
            gen = torch.Generator(device=DEV).manual_seed(SAMPLE_SEED + i + int(k * 1000))
            for _ in range(N_RANDOM):
                rnd_order = torch.argsort(torch.rand(B, P, device=DEV, generator=gen), dim=1)
                rm = torch.zeros(B, P, dtype=torch.bool, device=DEV); rm.scatter_(1, rnd_order[:, :kk], True)
                del_r += (fx - masked_eval(model, x, d, ~rm)).abs() / N_RANDOM
                ins_r += (masked_eval(model, x, d, rm) - f0).abs() / N_RANDOM
            tot = (fx - f0).abs()
            for b in range(B):
                rows_f.append(dict(PAIR=i + b, K=k, DEL_TOP=float(del_top[b]), DEL_RANDOM=float(del_r[b]),
                                   INS_TOP=float(ins_top[b]), INS_RANDOM=float(ins_r[b]), TOTAL=float(tot[b])))
        if (i // PAIR_BS) % 25 == 0:
            print(f"    pairs {j}/{n} | {time.time()-t0:.0f}s")
    gates[f"{RUN}_PREDICTIONS_REPRODUCED"] = bool(np.allclose(FX, te.Y_PRED_FULL.to_numpy(), atol=1e-3))
    rel = np.abs(IGSUM - (FX - F0)) / np.maximum(np.abs(FX - F0), 1e-3)
    gates[f"{RUN}_IG_COMPLETENESS_MEDIAN_REL_ERR_LT_0.05"] = bool(np.median(rel) < 0.05)
    Ff = pd.DataFrame(rows_f)
    fa = Ff.groupby("K").apply(lambda t: pd.Series(dict(
        DEL_TOP_MEAN=t.DEL_TOP.mean(), DEL_RANDOM_MEAN=t.DEL_RANDOM.mean(), DEL_RATIO=t.DEL_TOP.mean() / max(t.DEL_RANDOM.mean(), 1e-9),
        DEL_TOP_GT_RANDOM=(t.DEL_TOP > t.DEL_RANDOM).mean(),
        INS_TOP_RECOVERY=np.median(t.INS_TOP / np.maximum(t.TOTAL, 1e-6)), INS_RANDOM_RECOVERY=np.median(t.INS_RANDOM / np.maximum(t.TOTAL, 1e-6)),
        INS_TOP_GT_RANDOM=(t.INS_TOP > t.INS_RANDOM).mean()))).reset_index()
    # global importance: each pair's |IG| pathway vector normalised to sum 1, then averaged
    norm = IGP / np.maximum(IGP.sum(1, keepdims=True), 1e-12)
    gimp = norm.mean(0)
    # IG vs attention agreement, prior enrichment
    agree = np.array([spearmanr(IGP[r], ATT[r])[0] for r in range(n)])
    kk5 = int(round(0.05 * P))
    dr = te.DRUG_PARENT_ROW.to_numpy()
    enr_ig, enr_att, prior_n = [], [], []
    for r in range(n):
        pr = PRIOR_NP[dr[r]] > 0
        if AVAIL_NP[dr[r]] < 0.5 or pr.sum() == 0:
            continue
        exp_ = pr.mean()
        enr_ig.append(pr[np.argsort(-IGP[r])[:kk5]].mean() / exp_)
        enr_att.append(pr[np.argsort(-ATT[r])[:kk5]].mean() / exp_)
        prior_n.append(int(pr.sum()))
    ch_share = CH / CH.sum()
    summ = dict(RUN=RUN, N_PAIRS=n, IG_COMPLETENESS_MEDIAN_REL_ERR=float(np.median(rel)),
                PRED_MAX_ABS_DIFF_VS_LOCKED=float(np.max(np.abs(FX - te.Y_PRED_FULL.to_numpy()))),
                IG_ATT_SPEARMAN_MEDIAN=float(np.nanmedian(agree)),
                PRIOR_PAIRS=len(enr_ig), PRIOR_ENRICH_IG_MEDIAN=float(np.median(enr_ig)) if enr_ig else np.nan,
                PRIOR_ENRICH_ATT_MEDIAN=float(np.median(enr_att)) if enr_att else np.nan,
                TOP_PATHWAY_MASS_TOP5PCT=float(np.sort(gimp)[::-1][:kk5].sum()),
                **{f"CH_{c}": float(s) for c, s in zip(CH_NAMES, ch_share)},
                **{f"DEL_RATIO_K{int(k*100)}": float(fa.loc[fa.K == k, "DEL_RATIO"].iloc[0]) for k in KS},
                **{f"DEL_TOP_GT_RANDOM_K{int(k*100)}": float(fa.loc[fa.K == k, "DEL_TOP_GT_RANDOM"].iloc[0]) for k in KS},
                **{f"INS_RECOVERY_TOP_K{int(k*100)}": float(fa.loc[fa.K == k, "INS_TOP_RECOVERY"].iloc[0]) for k in KS},
                **{f"INS_RECOVERY_RANDOM_K{int(k*100)}": float(fa.loc[fa.K == k, "INS_RANDOM_RECOVERY"].iloc[0]) for k in KS})
    top = np.argsort(-gimp)[:30]
    pd.DataFrame(dict(RANK=np.arange(1, 31), PATHWAY_MATRIX_INDEX=top, REACTOME_PATHWAY_ID=PW_ID[top], PATHWAY_NAME=PW_NAME[top],
                      GLOBAL_IMPORTANCE=gimp[top], MEAN_SIGNED_IG=IGS[:, top].mean(0))).to_csv(rdir / "E10_TOP30_PATHWAYS.csv", index=False)
    Ff.to_csv(rdir / "E10_FAITHFULNESS_PAIRS.csv", index=False); fa.to_csv(rdir / "E10_FAITHFULNESS_SUMMARY.csv", index=False)
    te[["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "Y_PRED_FULL"]].assign(
        DRUG_PARENT_INCHIKEY=drug_keys[dr], F_X=FX, F_BASELINE=F0, IG_SUM=IGSUM, IG_ATT_SPEARMAN=agree).to_csv(rdir / "E10_PAIRS.csv", index=False)
    np.savez_compressed(rdir / "E10_PAIR_PATHWAY_IG.npz", abs_ig=IGP.astype(np.float16), signed_ig=IGS.astype(np.float16),
                        attention=ATT.astype(np.float16), global_importance=gimp)
    global_imp[RUN] = gimp
    print(f"    reproduced locked predictions max|diff| {summ['PRED_MAX_ABS_DIFF_VS_LOCKED']:.2e} | IG completeness median rel err {summ['IG_COMPLETENESS_MEDIAN_REL_ERR']:.4f}")
    print(f"    deletion top/random |dpred| ratio k5/10/20: " + " / ".join(f"{summ[f'DEL_RATIO_K{int(k*100)}']:.2f}" for k in KS)
          + " | top>random: " + " / ".join(f"{summ[f'DEL_TOP_GT_RANDOM_K{int(k*100)}']:.2f}" for k in KS))
    print(f"    insertion recovery top vs random k5/10/20: " + " / ".join(f"{summ[f'INS_RECOVERY_TOP_K{int(k*100)}']:.2f} vs {summ[f'INS_RECOVERY_RANDOM_K{int(k*100)}']:.2f}" for k in KS))
    print(f"    IG-attention Spearman median {summ['IG_ATT_SPEARMAN_MEDIAN']:.3f} | prior enrichment (top 5%) IG {summ['PRIOR_ENRICH_IG_MEDIAN']:.2f}x, attention {summ['PRIOR_ENRICH_ATT_MEDIAN']:.2f}x (n={len(enr_ig)})")
    print("    channel share of |IG|: " + ", ".join(f"{c} {s:.3f}" for c, s in zip(CH_NAMES, ch_share)))
    (done).write_text(json.dumps(dict(summary=summ, checkpoint_sha256=rc3["best_checkpoint_sha256"], protocol_sha256=protocol["protocol_sha256"]), indent=2, default=float))
    summary_rows.append(summ)
    del model, Xg; torch.cuda.empty_cache()

# --------------------------------------------------------------------------------------------------
# 2. CROSS-RUN STABILITY + SUMMARY
# --------------------------------------------------------------------------------------------------
print("\n" + "=" * 100); print("[2] CROSS-RUN STABILITY OF GLOBAL PATHWAY IMPORTANCE")
stab = []
for a_ in range(len(RUNS)):
    for b_ in range(a_ + 1, len(RUNS)):
        A, Bv = global_imp[RUNS[a_]], global_imp[RUNS[b_]]
        ta, tb = set(np.argsort(-A)[:TOPN_STAB]), set(np.argsort(-Bv)[:TOPN_STAB])
        stab.append(dict(RUN_A=RUNS[a_], RUN_B=RUNS[b_], SPEARMAN=float(spearmanr(A, Bv)[0]),
                         TOP50_JACCARD=len(ta & tb) / len(ta | tb), TOP50_OVERLAP=len(ta & tb)))
S = pd.DataFrame(stab); S.to_csv(ROOT / "E10_STABILITY.csv", index=False)
print(S.round(3).to_string(index=False))
print(f"    random expectation top-50 Jaccard ~ {TOPN_STAB / (2 * N_PW - TOPN_STAB):.3f}")
consensus = np.mean([global_imp[r] for r in RUNS[:3]], axis=0)
ctop = np.argsort(-consensus)[:20]
ct = pd.DataFrame(dict(RANK=np.arange(1, 21), REACTOME_PATHWAY_ID=PW_ID[ctop], PATHWAY_NAME=PW_NAME[ctop],
                       STRICT_CONSENSUS_IMPORTANCE=consensus[ctop],
                       **{f"RANK_{r.replace('STRICT_DOUBLE_BLIND_', 'S').replace('SCAFFOLD_DRUG_BLIND_', 'SC').replace('CELL_BLIND_', 'C')}":
                          [int(np.where(np.argsort(-global_imp[r]) == p)[0][0]) + 1 for p in ctop] for r in RUNS}))
ct.to_csv(ROOT / "E10_STRICT_CONSENSUS_TOP20.csv", index=False)
print("\n    STRICT CONSENSUS TOP-20 PATHWAYS (rank in each run)")
with pd.option_context("display.width", 250, "display.max_colwidth", 60):
    print(ct.to_string(index=False))

SM = pd.DataFrame(summary_rows); SM.to_csv(ROOT / "E10_RUN_SUMMARY.csv", index=False)
print("\n[3] RUN SUMMARY")
with pd.option_context("display.width", 250, "display.max_columns", 50):
    print(SM.set_index("RUN").T.round(3).to_string())
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
zp = WORK / "NAFIZ_E10_EXPLAINABILITY.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ROOT.rglob("*")):
        if f.is_file():
            z.write(f, arcname=str(f.relative_to(ROOT)))
print("\n" + "=" * 100)
print("ZIP:", zp, f"| {zp.stat().st_size/2**20:.1f} MiB | runtime {(time.time()-T0)/60:.1f} min")
print("STATUS:", "E10_EXPLAINABILITY_COMPLETE" if not failed else "E10_REVIEW_REQUIRED -> " + ", ".join(failed))
print("=" * 100)
