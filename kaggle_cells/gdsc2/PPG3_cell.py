# ==================================================================================================
# NAFIZ — PPG_DRN-3
# PPG_DRN (FULL) — FIVE FROZEN RUNS: TRAIN -> VALIDATION-ONLY CHECKPOINT LOCK -> ONE LOCKED TEST
#
# GPU      : ON (T4)
# INTERNET : OFF
# ATTACH   : nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint,
#            nafiz-step16-final-biological-prior-checkpoints (+ PPG_DRN-1/2 files in /kaggle/working
#            or an attached dataset containing ppg_drn_model.py, ppg_drn_data.py, PPG1_* files)
#
# Protocol: Amendment 01 (Adam 1e-4, wd 1e-5, batch 256, max 30 epochs, patience 6, clip 5, MSE, no search).
# All five runs are trained in ONE cell with code frozen BEFORE any PPG_DRN TEST result exists,
# so no TEST result can influence a later run.
# Restart-safe: a completed run (RUN_COMPLETE.json) is never retrained or re-tested.
# A run interrupted BEFORE its TEST lock is restarted from scratch (TEST never touched).
# ==================================================================================================

import json, time, hashlib, math, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch

print("=" * 100)
print("NAFIZ — PPG_DRN-3 | FIVE-RUN TRAINING + LOCKED TEST (Amendment 01)")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
RUNS_DIR = ROOT / "PPG3_RUNS"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
BUDGET = dict(optimizer="Adam", lr=1e-4, weight_decay=1e-5, batch_size=256, max_epochs=30, patience=6,
              grad_clip=5.0, loss="MSE", modality_dropout_p=0.30, variant="FULL")
RUN_PLAN = [("STRICT_DOUBLE_BLIND_R1", 5101, (86464, 1345, 1357, 45940)),
            ("STRICT_DOUBLE_BLIND_R2", 5102, (86474, 1351, 1344, 45937)),
            ("STRICT_DOUBLE_BLIND_R3", 5103, (86464, 1350, 1374, 45918)),
            ("SCAFFOLD_DRUG_BLIND_R1", 5101, (108085, 13511, 13510, 0)),
            ("CELL_BLIND_R1",          5101, (108085, 13511, 13510, 0))]
PATTERNS = ("FULL", "NO_CNV", "NO_DAMAGING", "EXPRESSION_ONLY")   # E08, evaluated in the same single locked pass
# Matched-run reference values already recorded in this project (descriptive only; formal statistics later)
REF = {"STRICT_DOUBLE_BLIND_R1": dict(GLOBAL_MEAN=3.679987, XGBOOST=3.213307, GCNPath=3.040983, DeepFusionCDR=3.205895, HypergraphCDR=3.371859),
       "STRICT_DOUBLE_BLIND_R2": dict(GLOBAL_MEAN=2.755819, XGBOOST=2.517210, GCNPath=2.390912, DeepFusionCDR=2.997942, HypergraphCDR=2.531503),
       "STRICT_DOUBLE_BLIND_R3": dict(GLOBAL_MEAN=1.875940, XGBOOST=2.263865, GCNPath=2.065059, DeepFusionCDR=2.350789, HypergraphCDR=2.813453),
       "SCAFFOLD_DRUG_BLIND_R1": dict(GLOBAL_MEAN=3.710278, XGBOOST=3.178053, GCNPath=2.894065, DeepFusionCDR=3.487012, HypergraphCDR=3.287447),
       "CELL_BLIND_R1":          dict(GLOBAL_MEAN=2.768120, XGBOOST=1.310434, GCNPath=1.370437, DeepFusionCDR=1.473669, HypergraphCDR=1.262023)}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def locate(name, sha=None):
    for h in sorted(ROOT.rglob(name)) + sorted(INPUT.rglob(name)):
        if sha is None or sha256_file(h) == sha:
            return h
    raise FileNotFoundError(f"{name} (SHA {sha}) not found in /kaggle/working or /kaggle/input")

def find_one(name):
    hits = sorted(INPUT.rglob(name))
    if len({sha256_file(h) for h in hits}) != 1:
        raise FileNotFoundError(f"{name}: not exactly one distinct copy")
    return hits[0]

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    return dict(RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                R2=float(1 - np.sum(e**2) / np.sum((y - y.mean())**2)), PCC=float(np.corrcoef(y, p)[0, 1]),
                SCC=float(pd.Series(y).corr(pd.Series(p), method="spearman")), N=int(len(y)))

def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8"); tmp.replace(path)

# --------------------------------------------------------------------------------------------------
# 0. FROZEN CODE + INPUTS
# --------------------------------------------------------------------------------------------------
print("\n[0] FROZEN CODE AND INPUTS")
assert torch.cuda.is_available(), "Enable GPU (T4)."
DEV = torch.device("cuda:0")
model_path, data_path = locate("ppg_drn_model.py", MODEL_SHA), locate("ppg_drn_data.py", DATA_SHA)
rep1 = json.loads(locate("PPG1_REPORT.json").read_text())
graph_path = locate("PPG1_DRUG_GRAPHS_MORGAN.npz", rep1["graph_npz_sha256"])
prior_path = locate("PPG1_DRUG_PATHWAY_PRIOR.npz", rep1["prior_npz_sha256"])
mns, dns = {}, {}
exec(compile(model_path.read_text(), str(model_path), "exec"), mns)
exec(compile(data_path.read_text(), str(data_path), "exec"), dns)
PPGDRN, modality_dropout, apply_pattern = mns["PPGDRN"], mns["modality_dropout"], mns["apply_modality_pattern"]
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
assert dns["frozen_split_sha"](PAIRS) == EXPECTED_SPLIT_SHA, "FROZEN SPLIT SHA MISMATCH"
OMICS = [find_one(n) for n in ("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz",
                               "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz")]
g = np.load(graph_path, allow_pickle=False); pz = np.load(prior_path, allow_pickle=False)
G = {k: torch.as_tensor(g[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
FP = torch.as_tensor(g["morgan_fp"]).to(DEV)
PRIOR, AVAIL = torch.as_tensor(pz["prior"]).to(DEV), torch.as_tensor(pz["available"]).to(DEV)
print("    model SHA, data SHA, graph/prior SHA, frozen split SHA: ALL EXACT")
print("    budget:", BUDGET)

def predict(model, Xg, cell_t, drug_t, idx, pattern="FULL", bs=1024):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = torch.as_tensor(idx[i:i + bs]).to(DEV)
            out.append(model(apply_pattern(Xg[cell_t[b]], pattern), drug_t[b]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

# --------------------------------------------------------------------------------------------------
# 1. RUN LOOP
# --------------------------------------------------------------------------------------------------
summary = []
for RUN, SEED, EXP in RUN_PLAN:
    rd = RUNS_DIR / RUN
    done = rd / "RUN_COMPLETE.json"
    print("\n" + "-" * 100)
    print(f"RUN {RUN} | seed {SEED}")
    if done.exists():
        rc = json.loads(done.read_text())
        print(f"    ALREADY COMPLETE -> skipped (TEST RMSE {rc['test_metrics']['FULL']['RMSE']:.6f}); never retrained/re-tested")
        summary.append(rc); continue
    lock_file = rd / "TEST_LOCK.json"
    if lock_file.exists():
        raise RuntimeError(f"{RUN}: TEST lock exists but run not complete. STOP and send output (no automatic re-test).")
    if rd.exists():
        prev = len(list(rd.glob("ATTEMPT_*.json")))
        shutil.rmtree(rd)
        print(f"    Interrupted pre-lock attempt removed (TEST never accessed). Previous attempts: {prev}")
    rd.mkdir(parents=True)
    atomic_json(rd / f"ATTEMPT_{time.strftime('%Y%m%dT%H%M%S')}.json", dict(run=RUN, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))

    # ---- identities, isolation, TRAIN-only features, TRAIN+VAL labels
    fr = dns["load_run_frame"](PAIRS, RUN)
    vc = fr.SPLIT.value_counts()
    obs = tuple(int(vc.get(k, 0)) for k in ("TRAIN", "VALIDATION", "TEST", "UNUSED"))
    assert obs == EXP, f"{RUN}: counts {obs} != {EXP}"
    tr_m, ho_m = fr.SPLIT.eq("TRAIN"), fr.SPLIT.isin(["VALIDATION", "TEST"])
    d_ov = len(set(fr.loc[tr_m, "DRUG_PARENT_ROW"]) & set(fr.loc[ho_m, "DRUG_PARENT_ROW"]))
    c_ov = len(set(fr.loc[tr_m, "PATHWAY_CELL_ROW"]) & set(fr.loc[ho_m, "PATHWAY_CELL_ROW"]))
    if RUN.startswith("STRICT"):
        assert d_ov == 0 and c_ov == 0
    elif RUN.startswith("SCAFFOLD"):
        assert d_ov == 0
    else:
        assert c_ov == 0
    train_cells = sorted(set(fr.loc[tr_m, "PATHWAY_CELL_ROW"]))
    X, scaler = dns["build_cell_tensor"](*OMICS, train_cells)
    assert np.isfinite(X).all()
    lab = dns["load_labels"](PAIRS, RUN)
    assert set(lab.SPLIT.unique()) <= {"TRAIN", "VALIDATION"}
    fr = fr.merge(lab[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]], on="IMPLEMENTATION_PAIR_INDEX", how="left")
    assert fr.loc[fr.SPLIT == "TEST", "LN_IC50"].isna().all()
    tri = fr.index[fr.SPLIT == "TRAIN"].to_numpy(); vai = fr.index[fr.SPLIT == "VALIDATION"].to_numpy()
    tei = fr.index[fr.SPLIT == "TEST"].to_numpy()
    y_np = fr.LN_IC50.to_numpy(dtype=np.float64)
    ytr, yva = y_np[tri], y_np[vai]
    print(f"    counts {obs} | drug overlap {d_ov} cell overlap {c_ov} | scaler cells {scaler['n_train_cells']} | TEST labels in memory: NONE")

    Xg = torch.as_tensor(X).to(DEV)
    cell_t = torch.as_tensor(fr.PATHWAY_CELL_ROW.to_numpy().copy()).to(DEV)
    drug_t = torch.as_tensor(fr.DRUG_PARENT_ROW.to_numpy().copy()).to(DEV)
    y_t = torch.as_tensor(np.nan_to_num(y_np, nan=0.0), dtype=torch.float32).to(DEV)

    # ---- model + optimizer
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    model = PPGDRN(G, FP, PRIOR, AVAIL, variant=BUDGET["variant"]).to(DEV)
    with torch.no_grad():
        model.head[-1].bias.fill_(float(ytr.mean()))
    opt = torch.optim.Adam(model.parameters(), lr=BUDGET["lr"], weight_decay=BUDGET["weight_decay"])
    rng = np.random.default_rng(SEED); gen = torch.Generator().manual_seed(SEED)
    best_rmse, best_epoch, bad, hist = math.inf, 0, 0, []
    best_path = rd / "BEST_CHECKPOINT.pt"
    t_run = time.time()
    for ep in range(1, BUDGET["max_epochs"] + 1):
        model.train(); t0 = time.time(); perm = rng.permutation(tri); tot, n = 0.0, 0
        for i in range(0, len(perm), BUDGET["batch_size"]):
            b = torch.as_tensor(perm[i:i + BUDGET["batch_size"]]).to(DEV)
            xb = modality_dropout(Xg[cell_t[b]], p=BUDGET["modality_dropout_p"], generator=gen)
            loss = torch.nn.functional.mse_loss(model(xb, drug_t[b]), y_t[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), BUDGET["grad_clip"]); opt.step()
            tot += loss.item() * len(b); n += len(b)
        val_rmse = float(np.sqrt(np.mean((predict(model, Xg, cell_t, drug_t, vai) - yva) ** 2)))
        improved = val_rmse < best_rmse
        if improved:
            best_rmse, best_epoch, bad = val_rmse, ep, 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_path)
        else:
            bad += 1
        hist.append(dict(epoch=ep, train_mse=tot / n, val_rmse=val_rmse, best_val_rmse=best_rmse,
                         best_epoch=best_epoch, patience=bad, sec=time.time() - t0))
        print(f"    EPOCH {ep:02d} | train_MSE {tot/n:.4f} | val_RMSE {val_rmse:.4f} | best {best_rmse:.4f}@{best_epoch} "
              f"| patience {bad}/{BUDGET['patience']} | {time.time()-t0:.0f}s")
        if bad >= BUDGET["patience"]:
            break
    hist_df = pd.DataFrame(hist); hist_df.to_csv(rd / "TRAINING_HISTORY.csv", index=False)
    assert int(hist_df.val_rmse.idxmin()) + 1 == best_epoch

    # ---- durable lock BEFORE any TEST label access
    ck_sha = sha256_file(best_path)
    atomic_json(lock_file, dict(run=RUN, seed=SEED, best_checkpoint_locked=True, best_epoch=best_epoch,
                                best_val_rmse=best_rmse, best_checkpoint_sha256=ck_sha, epochs_run=len(hist),
                                selection="validation RMSE only", locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA, amendment_sha256=AMEND_SHA))
    print(f"    LOCKED best epoch {best_epoch} | val RMSE {best_rmse:.6f} | checkpoint SHA {ck_sha[:16]}...")

    # ---- single locked TEST evaluation (all E08 patterns in the same pass, model fixed)
    model.load_state_dict(torch.load(best_path, map_location=DEV))
    assert sha256_file(best_path) == ck_sha
    tl = dns["load_test_labels"](PAIRS, RUN, str(lock_file))
    assert set(tl.SPLIT.unique()) == {"TEST"} and len(tl) == EXP[2]
    yte = fr.loc[tei, ["IMPLEMENTATION_PAIR_INDEX"]].merge(tl[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]],
                                                          on="IMPLEMENTATION_PAIR_INDEX", how="left").LN_IC50.to_numpy()
    assert np.isfinite(yte).all()
    preds = {pat: predict(model, Xg, cell_t, drug_t, tei, pattern=pat) for pat in PATTERNS}
    pred_df = pd.DataFrame({"IMPLEMENTATION_PAIR_INDEX": fr.loc[tei, "IMPLEMENTATION_PAIR_INDEX"].to_numpy(),
                            "DRUG_PARENT_ROW": fr.loc[tei, "DRUG_PARENT_ROW"].to_numpy(),
                            "PATHWAY_CELL_ROW": fr.loc[tei, "PATHWAY_CELL_ROW"].to_numpy(),
                            "Y_TRUE_LN_IC50": yte, **{f"Y_PRED_{pat}": preds[pat] for pat in PATTERNS}})
    pred_df.to_csv(rd / "TEST_PREDICTIONS.csv", index=False)
    tm = {pat: metrics(yte, preds[pat]) for pat in PATTERNS}
    val_pred = predict(model, Xg, cell_t, drug_t, vai)
    rc = dict(stage="PPG_DRN-3", model="PPG_DRN", variant="FULL", run=RUN, seed=SEED, counts=dict(zip(("TRAIN", "VALIDATION", "TEST", "UNUSED"), EXP)),
              best_epoch=best_epoch, epochs_run=len(hist), hit_epoch_cap=len(hist) == BUDGET["max_epochs"] and bad < BUDGET["patience"],
              best_val_rmse=best_rmse, val_rmse_recomputed_from_locked_checkpoint=float(np.sqrt(np.mean((val_pred - yva) ** 2))),
              test_metrics=tm, test_evaluation_count=1, train_y_mean=float(ytr.mean()), scaler_train_cells=scaler["n_train_cells"],
              drug_overlap=d_ov, cell_overlap=c_ov, best_checkpoint_sha256=ck_sha, budget=BUDGET,
              model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA, amendment_sha256=AMEND_SHA,
              frozen_split_sha256=EXPECTED_SPLIT_SHA, minutes=(time.time() - t_run) / 60,
              cuda_nondeterminism="index_add_/scatter_reduce on CUDA are non-deterministic",
              files={p.name: sha256_file(p) for p in sorted(rd.iterdir()) if p.is_file()})
    assert abs(rc["val_rmse_recomputed_from_locked_checkpoint"] - best_rmse) < 1e-4, "locked checkpoint does not reproduce validation RMSE"
    atomic_json(done, rc)
    with zipfile.ZipFile(ROOT / f"NAFIZ_PPG_DRN_{RUN}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(rd.iterdir()):
            z.write(f, arcname=f"{RUN}/{f.name}")
        z.write(model_path, arcname="code/ppg_drn_model.py"); z.write(data_path, arcname="code/ppg_drn_data.py")
    f = tm["FULL"]
    print(f"    TEST (single locked pass) FULL: RMSE {f['RMSE']:.6f} | MAE {f['MAE']:.6f} | R2 {f['R2']:.6f} | PCC {f['PCC']:.6f} | SCC {f['SCC']:.6f}")
    print("    E08 RMSE: " + " | ".join(f"{p} {tm[p]['RMSE']:.4f}" for p in PATTERNS))
    summary.append(rc)
    del model, opt, Xg; torch.cuda.empty_cache()

# --------------------------------------------------------------------------------------------------
# 2. SUMMARY (descriptive; formal paired statistics come later)
# --------------------------------------------------------------------------------------------------
print("\n" + "=" * 100)
print("PPG_DRN FULL — FIVE-RUN SUMMARY")
print("=" * 100)
rows = []
for rc in summary:
    f = rc["test_metrics"]["FULL"]; ref = REF[rc["run"]]
    rows.append(dict(RUN=rc["run"], BEST_EPOCH=rc["best_epoch"], EPOCHS=rc["epochs_run"], CAP=rc["hit_epoch_cap"],
                     RMSE=round(f["RMSE"], 4), MAE=round(f["MAE"], 4), R2=round(f["R2"], 4), PCC=round(f["PCC"], 4), SCC=round(f["SCC"], 4),
                     **{f"{k}_RMSE": v for k, v in ref.items()}))
sm = pd.DataFrame(rows)
pd.set_option("display.width", 300)
print(sm.to_string(index=False))
e08 = pd.DataFrame([{"RUN": rc["run"], **{p: round(rc["test_metrics"][p]["RMSE"], 4) for p in PATTERNS}} for rc in summary])
print("\nE08 missing-modality TEST RMSE (same locked checkpoint, same single pass):")
print(e08.to_string(index=False))
sm.to_csv(ROOT / "PPG3_FIVE_RUN_SUMMARY.csv", index=False); e08.to_csv(ROOT / "PPG3_E08_MISSING_MODALITY.csv", index=False)
with zipfile.ZipFile(ROOT / "NAFIZ_PPG_DRN_3_SUMMARY_NO_WEIGHTS.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "PPG3_FIVE_RUN_SUMMARY.csv", arcname="PPG3_FIVE_RUN_SUMMARY.csv")
    z.write(ROOT / "PPG3_E08_MISSING_MODALITY.csv", arcname="PPG3_E08_MISSING_MODALITY.csv")
    for rc in summary:
        d = RUNS_DIR / rc["run"]
        for nm in ("RUN_COMPLETE.json", "TEST_LOCK.json", "TRAINING_HISTORY.csv", "TEST_PREDICTIONS.csv"):
            z.write(d / nm, arcname=f"{rc['run']}/{nm}")
complete = len(summary) == 5
print("\nPer-run ZIPs (with best checkpoint, ~3 MB each):")
for p in sorted(ROOT.glob("NAFIZ_PPG_DRN_*_R1.zip")) + sorted(ROOT.glob("NAFIZ_PPG_DRN_*_R2.zip")) + sorted(ROOT.glob("NAFIZ_PPG_DRN_*_R3.zip")):
    print(f"    {p.name} | {p.stat().st_size/2**20:.2f} MiB")
print("Summary ZIP (no weights):", ROOT / "NAFIZ_PPG_DRN_3_SUMMARY_NO_WEIGHTS.zip")
print("TEST EVALUATIONS PER RUN: 1 | HYPERPARAMETER SEARCH: NONE | SPLITS MODIFIED: FALSE")
print("STATUS:", "PPG_DRN_3_FIVE_RUNS_COMPLETE" if complete else "PPG_DRN_3_INCOMPLETE")
print("NEXT: PPG_DRN-3A independent audit of the five runs")
print("=" * 100)
