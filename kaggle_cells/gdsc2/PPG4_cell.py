# ==================================================================================================
# NAFIZ — PPG_DRN-4
# E07 MANDATORY ABLATIONS (STEP22A) — STRICT DOUBLE-BLIND R1-R3, SAME PROTOCOL AS PPG_DRN-3
#
# GPU      : ON (T4)
# INTERNET : OFF
# ATTACH   : same datasets as PPG_DRN-3 (+ PPG_DRN files in /kaggle/working or an attached dataset)
#
# Five ablations x three strict runs = 15 runs. FULL is NOT retrained (PPG_DRN-3 results are reused).
#   Input ablations (fixed channel removal at TRAIN, VALIDATION and TEST; no modality dropout):
#     EXPRESSION_ONLY            remove damaging and CNV
#     EXPRESSION_PLUS_DAMAGING   remove CNV
#   Architecture ablations (full inputs, same modality dropout as FULL):
#     NO_PATHWAY_MODULE          pathway attention -> matched pooled MLP
#     NO_DRUG_GRAPH              molecular GNN -> frozen Morgan fingerprint encoder
#     NO_TARGET_PRIOR            drug->target->pathway attention bias removed
# Budget = Amendment 01. Validation-only checkpoint lock. One locked TEST per run. Restart-safe.
# ==================================================================================================

import json, time, hashlib, math, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch

print("=" * 100)
print("NAFIZ — PPG_DRN-4 | E07 ABLATIONS (Strict R1-R3)")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
ABL_DIR = ROOT / "PPG4_ABLATIONS"
ABL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
BASE_BUDGET = dict(optimizer="Adam", lr=1e-4, weight_decay=1e-5, batch_size=256, max_epochs=30, patience=6,
                   grad_clip=5.0, loss="MSE")
ABLATIONS = {  # name: (model variant, fixed input pattern, modality dropout p)
    "EXPRESSION_ONLY":          ("FULL", "EXPRESSION_ONLY", 0.0),
    "EXPRESSION_PLUS_DAMAGING": ("FULL", "NO_CNV", 0.0),
    "NO_PATHWAY_MODULE":        ("NO_PATHWAY_MODULE", "FULL", 0.30),
    "NO_DRUG_GRAPH":            ("NO_DRUG_GRAPH", "FULL", 0.30),
    "NO_TARGET_PRIOR":          ("NO_TARGET_PRIOR", "FULL", 0.30),
}
RUN_PLAN = [("STRICT_DOUBLE_BLIND_R1", 5101, (86464, 1345, 1357, 45940)),
            ("STRICT_DOUBLE_BLIND_R2", 5102, (86474, 1351, 1344, 45937)),
            ("STRICT_DOUBLE_BLIND_R3", 5103, (86464, 1350, 1374, 45918))]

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
    raise FileNotFoundError(f"{name} (SHA {sha}) not found")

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

# FULL reference from PPG_DRN-3 (reused, never retrained)
FULL = {}
for run, _, _ in RUN_PLAN:
    rc_path = next((c for c in sorted(ROOT.rglob("RUN_COMPLETE.json")) + sorted(INPUT.rglob("RUN_COMPLETE.json"))
                    if c.parent.name == run and json.loads(c.read_text()).get("variant") == "FULL"
                    and json.loads(c.read_text()).get("stage") == "PPG_DRN-3"), None)
    assert rc_path is not None, f"PPG_DRN-3 FULL result for {run} not found"
    rc = json.loads(rc_path.read_text())
    FULL[run] = dict(rmse=rc["test_metrics"]["FULL"]["RMSE"], preds=pd.read_csv(rc_path.parent / "TEST_PREDICTIONS.csv"))
print("    code/graph/prior/split SHA exact | FULL reference loaded for R1-R3 (not retrained)")

def predict(model, Xg, cell_t, drug_t, idx, pattern, bs=1024):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = torch.as_tensor(np.array(idx[i:i + bs], dtype=np.int64)).to(DEV)
            out.append(model(apply_pattern(Xg[cell_t[b]], pattern), drug_t[b]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

# cache per-run TRAIN-only tensors and labels (identical preprocessing to PPG_DRN-3)
CACHE = {}
def run_data(RUN, EXP):
    if RUN in CACHE:
        return CACHE[RUN]
    fr = dns["load_run_frame"](PAIRS, RUN)
    vc = fr.SPLIT.value_counts()
    assert tuple(int(vc.get(k, 0)) for k in ("TRAIN", "VALIDATION", "TEST", "UNUSED")) == EXP
    tr_m, ho_m = fr.SPLIT.eq("TRAIN"), fr.SPLIT.isin(["VALIDATION", "TEST"])
    assert not (set(fr.loc[tr_m, "DRUG_PARENT_ROW"]) & set(fr.loc[ho_m, "DRUG_PARENT_ROW"]))
    assert not (set(fr.loc[tr_m, "PATHWAY_CELL_ROW"]) & set(fr.loc[ho_m, "PATHWAY_CELL_ROW"]))
    X, scaler = dns["build_cell_tensor"](*OMICS, sorted(set(fr.loc[tr_m, "PATHWAY_CELL_ROW"])))
    lab = dns["load_labels"](PAIRS, RUN)
    assert set(lab.SPLIT.unique()) <= {"TRAIN", "VALIDATION"}
    fr = fr.merge(lab[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]], on="IMPLEMENTATION_PAIR_INDEX", how="left")
    assert fr.loc[fr.SPLIT == "TEST", "LN_IC50"].isna().all()
    d = dict(fr=fr, X_sha=hashlib.sha256(X.tobytes()).hexdigest(), Xg=torch.as_tensor(X).to(DEV),
             tri=fr.index[fr.SPLIT == "TRAIN"].to_numpy(), vai=fr.index[fr.SPLIT == "VALIDATION"].to_numpy(),
             tei=fr.index[fr.SPLIT == "TEST"].to_numpy(), y=fr.LN_IC50.to_numpy(dtype=np.float64),
             cell_t=torch.as_tensor(fr.PATHWAY_CELL_ROW.to_numpy().copy()).to(DEV),
             drug_t=torch.as_tensor(fr.DRUG_PARENT_ROW.to_numpy().copy()).to(DEV), n_scaler=scaler["n_train_cells"])
    d["y_t"] = torch.as_tensor(np.nan_to_num(d["y"], nan=0.0), dtype=torch.float32).to(DEV)
    CACHE[RUN] = d
    return d

# --------------------------------------------------------------------------------------------------
# 1. ABLATION LOOP
# --------------------------------------------------------------------------------------------------
results = []
for ABL, (variant, pattern, mdrop) in ABLATIONS.items():
    for RUN, SEED, EXP in RUN_PLAN:
        rd = ABL_DIR / ABL / RUN
        done, lock_file = rd / "RUN_COMPLETE.json", rd / "TEST_LOCK.json"
        tag = f"{ABL} | {RUN}"
        if done.exists():
            rc = json.loads(done.read_text()); results.append(rc)
            print(f"\n{tag}: ALREADY COMPLETE (TEST RMSE {rc['test_metrics']['RMSE']:.6f}) -> skipped"); continue
        if lock_file.exists():
            raise RuntimeError(f"{tag}: TEST lock exists but run incomplete. STOP and send output.")
        if rd.exists():
            shutil.rmtree(rd); print(f"\n{tag}: interrupted pre-lock attempt removed (TEST never accessed)")
        rd.mkdir(parents=True)
        atomic_json(rd / f"ATTEMPT_{time.strftime('%Y%m%dT%H%M%S')}.json", dict(ablation=ABL, run=RUN))
        D = run_data(RUN, EXP)
        budget = dict(BASE_BUDGET, variant=variant, input_pattern=pattern, modality_dropout_p=mdrop, ablation=ABL)
        print("\n" + "-" * 100); print(f"{tag} | seed {SEED} | variant {variant} | input {pattern} | modality dropout {mdrop}")

        torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        model = PPGDRN(G, FP, PRIOR, AVAIL, variant=variant).to(DEV)
        ytr, yva = D["y"][D["tri"]], D["y"][D["vai"]]
        with torch.no_grad():
            model.head[-1].bias.fill_(float(ytr.mean()))
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.Adam(model.parameters(), lr=budget["lr"], weight_decay=budget["weight_decay"])
        rng = np.random.default_rng(SEED); gen = torch.Generator().manual_seed(SEED)
        best, best_ep, bad, hist = math.inf, 0, 0, []
        best_path = rd / "BEST_CHECKPOINT.pt"; t_run = time.time()
        for ep in range(1, budget["max_epochs"] + 1):
            model.train(); t0 = time.time(); perm = rng.permutation(D["tri"]); tot, n = 0.0, 0
            for i in range(0, len(perm), budget["batch_size"]):
                b = torch.as_tensor(perm[i:i + budget["batch_size"]]).to(DEV)
                xb = apply_pattern(D["Xg"][D["cell_t"][b]], pattern)
                if mdrop > 0:
                    xb = modality_dropout(xb, p=mdrop, generator=gen)
                loss = torch.nn.functional.mse_loss(model(xb, D["drug_t"][b]), D["y_t"][b])
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), budget["grad_clip"]); opt.step()
                tot += loss.item() * len(b); n += len(b)
            vr = float(np.sqrt(np.mean((predict(model, D["Xg"], D["cell_t"], D["drug_t"], D["vai"], pattern) - yva) ** 2)))
            if vr < best:
                best, best_ep, bad = vr, ep, 0
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_path)
            else:
                bad += 1
            hist.append(dict(epoch=ep, train_mse=tot / n, val_rmse=vr, best_val_rmse=best, best_epoch=best_ep, patience=bad, sec=time.time() - t0))
            print(f"    EPOCH {ep:02d} | train_MSE {tot/n:.4f} | val_RMSE {vr:.4f} | best {best:.4f}@{best_ep} | patience {bad}/{budget['patience']}")
            if bad >= budget["patience"]:
                break
        hd = pd.DataFrame(hist); hd.to_csv(rd / "TRAINING_HISTORY.csv", index=False)
        assert int(hd.val_rmse.idxmin()) + 1 == best_ep
        ck_sha = sha256_file(best_path)
        atomic_json(lock_file, dict(ablation=ABL, run=RUN, seed=SEED, best_checkpoint_locked=True, best_epoch=best_ep,
                                    best_val_rmse=best, best_checkpoint_sha256=ck_sha, selection="validation RMSE only",
                                    locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        model.load_state_dict(torch.load(best_path, map_location=DEV))
        tl = dns["load_test_labels"](PAIRS, RUN, str(lock_file))
        fr = D["fr"]
        yte = fr.loc[D["tei"], ["IMPLEMENTATION_PAIR_INDEX"]].merge(tl[["IMPLEMENTATION_PAIR_INDEX", "LN_IC50"]],
                                                                   on="IMPLEMENTATION_PAIR_INDEX", how="left").LN_IC50.to_numpy()
        assert np.isfinite(yte).all() and len(yte) == EXP[2]
        pte = predict(model, D["Xg"], D["cell_t"], D["drug_t"], D["tei"], pattern)
        pd.DataFrame({"IMPLEMENTATION_PAIR_INDEX": fr.loc[D["tei"], "IMPLEMENTATION_PAIR_INDEX"].to_numpy(),
                      "DRUG_PARENT_ROW": fr.loc[D["tei"], "DRUG_PARENT_ROW"].to_numpy(),
                      "PATHWAY_CELL_ROW": fr.loc[D["tei"], "PATHWAY_CELL_ROW"].to_numpy(),
                      "Y_TRUE_LN_IC50": yte, "Y_PRED": pte}).to_csv(rd / "TEST_PREDICTIONS.csv", index=False)
        tm = metrics(yte, pte)
        vrec = float(np.sqrt(np.mean((predict(model, D["Xg"], D["cell_t"], D["drug_t"], D["vai"], pattern) - yva) ** 2)))
        assert abs(vrec - best) < 1e-4
        rc = dict(stage="PPG_DRN-4", experiment="E07", ablation=ABL, model="PPG_DRN", variant=variant, input_pattern=pattern,
                  modality_dropout_p=mdrop, run=RUN, seed=SEED, n_params=n_params, best_epoch=best_ep, epochs_run=len(hist),
                  best_val_rmse=best, val_rmse_recomputed_from_locked_checkpoint=vrec, test_metrics=tm, test_evaluation_count=1,
                  full_reference_test_rmse=FULL[RUN]["rmse"], delta_rmse_vs_full=tm["RMSE"] - FULL[RUN]["rmse"],
                  cell_tensor_sha256=D["X_sha"], scaler_train_cells=D["n_scaler"], best_checkpoint_sha256=ck_sha, budget=budget,
                  model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA, amendment_sha256=AMEND_SHA,
                  frozen_split_sha256=EXPECTED_SPLIT_SHA, minutes=(time.time() - t_run) / 60,
                  files={p.name: sha256_file(p) for p in sorted(rd.iterdir()) if p.is_file()})
        atomic_json(done, rc); results.append(rc)
        print(f"    LOCKED epoch {best_ep} | TEST RMSE {tm['RMSE']:.6f} | R2 {tm['R2']:.4f} | PCC {tm['PCC']:.4f} | "
              f"FULL {FULL[RUN]['rmse']:.6f} | delta {rc['delta_rmse_vs_full']:+.4f}")
        del model, opt; torch.cuda.empty_cache()

# --------------------------------------------------------------------------------------------------
# 2. ABLATION TABLE (descriptive; paired bootstrap comes in the statistics stage)
# --------------------------------------------------------------------------------------------------
print("\n" + "=" * 100); print("E07 ABLATION TABLE — TEST RMSE (lower is better)"); print("=" * 100)
rows = [dict(ABLATION="FULL (PPG_DRN-3)", **{r: round(FULL[r]["rmse"], 4) for r, _, _ in RUN_PLAN},
             MEAN=round(np.mean([FULL[r]["rmse"] for r, _, _ in RUN_PLAN]), 4), MEAN_DELTA_VS_FULL=0.0, N_PARAMS=638025)]
for ABL in ABLATIONS:
    rr = {rc["run"]: rc for rc in results if rc["ablation"] == ABL}
    if len(rr) == 3:
        rows.append(dict(ABLATION=ABL, **{r: round(rr[r]["test_metrics"]["RMSE"], 4) for r, _, _ in RUN_PLAN},
                         MEAN=round(np.mean([rr[r]["test_metrics"]["RMSE"] for r, _, _ in RUN_PLAN]), 4),
                         MEAN_DELTA_VS_FULL=round(np.mean([rr[r]["delta_rmse_vs_full"] for r, _, _ in RUN_PLAN]), 4),
                         N_PARAMS=rr[RUN_PLAN[0][0]]["n_params"]))
tab = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(tab.to_string(index=False))
print("Positive MEAN_DELTA_VS_FULL = removing the component made TEST RMSE worse (component helped).")
tab.to_csv(ABL_DIR / "PPG4_E07_ABLATION_TABLE.csv", index=False)
long = pd.DataFrame([dict(ABLATION=rc["ablation"], RUN=rc["run"], BEST_EPOCH=rc["best_epoch"], EPOCHS=rc["epochs_run"],
                          **{k: rc["test_metrics"][k] for k in ("RMSE", "MAE", "R2", "PCC", "SCC")},
                          DELTA_RMSE_VS_FULL=rc["delta_rmse_vs_full"]) for rc in results])
long.to_csv(ABL_DIR / "PPG4_E07_ALL_RUNS.csv", index=False)
zp = ROOT / "NAFIZ_PPG_DRN_4_E07_ABLATIONS_NO_WEIGHTS.zip"
if zp.exists():
    zp = ROOT / f"NAFIZ_PPG_DRN_4_E07_ABLATIONS_NO_WEIGHTS_{time.strftime('%Y%m%dT%H%M%S')}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ABL_DIR.rglob("*")):
        if p.is_file() and p.suffix != ".pt":
            z.write(p, arcname=str(p.relative_to(ABL_DIR)))
    z.write(model_path, arcname="code/ppg_drn_model.py"); z.write(data_path, arcname="code/ppg_drn_data.py")
complete = len(results) == 15
print("\nZIP (all evidence, no weights):", zp, f"| {zp.stat().st_size/2**20:.2f} MiB")
print("Ablation checkpoints stay in", ABL_DIR, "(not needed for later stages)")
print("TEST EVALUATIONS PER RUN: 1 | HYPERPARAMETER SEARCH: NONE | FULL RETRAINED: NO")
print("STATUS:", "PPG_DRN_4_E07_COMPLETE_15_OF_15" if complete else f"PPG_DRN_4_INCOMPLETE_{len(results)}_OF_15")
print("NEXT: PPG_DRN-4A independent audit of the 15 ablation runs")
print("=" * 100)
