# ==================================================================================================
# NAFIZ — E09-1
# FINAL SOURCE-ONLY MODELS + EXTERNAL PREDICTIONS + PREDICTION LOCK (external labels NOT read)
#
# GPU      : ON (T4)
# INTERNET : ON (only to install RDKit / XGBoost if missing)
# ATTACH   : nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint (STEP11),
#            nafiz-step16-final-biological-prior-checkpoints, nafiz-ppg-drn-artifacts,
#            nafiz-step20-external-freeze
#
# Follows E09_EXTERNAL_PROTOCOL_V1 (SHA 5f3f50a6...):
#   PPG_DRN FULL trained on ALL 135,106 source pairs, scalers on all 713 cells, 3 epochs, seeds 5101/5102/5103.
#   GLOBAL_MEAN, CELL_MEAN, RIDGE (alpha 0.1), XGBOOST (frozen STEP23B params) on source only.
#   Every external pair predicted, predictions saved and SHA-locked. EXTERNAL_LN_IC50_uM is never read here.
# Restart-safe: finished seeds / finished prediction lock are reused, never recomputed.
# ==================================================================================================

import sys, subprocess, json, time, hashlib, math, zipfile, gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for pkg, mod in (("rdkit", "rdkit"), ("xgboost", "xgboost")):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
import xgboost, sklearn

print("=" * 100)
print("NAFIZ — E09-1 | FINAL SOURCE MODELS + EXTERNAL PREDICTIONS + LOCK (no external labels read)")
print("=" * 100)

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E09"
OUT = ROOT / "E09_1"
OUT.mkdir(parents=True, exist_ok=True)
PROTOCOL_SHA = "5f3f50a6996451c7628dbb4fa3d4b37ae29ff75eb076d9f9fbd02fe050121068"
MODEL_SHA = "0381f0ae7b981a87d388d010884d0c60761da1235d7fa67a42eecfe633d0a25c"
DATA_SHA = "f546077577618f934f832b81bcec37bca49c3132c04c6ed441c477bc982fca5d"
FINAL_EPOCHS, SEEDS = 3, (5101, 5102, 5103)
N_DRUGS, N_PW = 215, 2123
gates, notes = {}, {}
T0 = time.time()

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
    raise FileNotFoundError(f"{name} (SHA {sha}) not found")

def find_one(name):
    hits = sorted(INPUT.rglob(name))
    if len({sha256_file(h) for h in hits}) != 1:
        raise FileNotFoundError(f"{name}: not exactly one distinct copy")
    return hits[0]

def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8"); tmp.replace(path)

assert torch.cuda.is_available(), "Enable GPU (T4)."
DEV = torch.device("cuda:0")

# --------------------------------------------------------------------------------------------------
# 0. PROTOCOL + FROZEN CODE
# --------------------------------------------------------------------------------------------------
print("\n[0] PROTOCOL AND FROZEN CODE")
proto_path = next((p for p in sorted(WORK.rglob("E09_EXTERNAL_PROTOCOL_V1.json")) + sorted(INPUT.rglob("E09_EXTERNAL_PROTOCOL_V1.json"))
                   if json.loads(p.read_text()).get("protocol_sha256") == PROTOCOL_SHA), None)
assert proto_path is not None, "E09 protocol (SHA 5f3f50a6...) not found: attach/keep E09_0 output"
proto = json.loads(proto_path.read_text())
assert proto["models"]["PPG_DRN_FULL"]["epochs_value"] == FINAL_EPOCHS
model_path, data_path = locate("ppg_drn_model.py", MODEL_SHA), locate("ppg_drn_data.py", DATA_SHA)
rep1 = json.loads(locate("PPG1_REPORT.json").read_text())
src_graph_path = locate("PPG1_DRUG_GRAPHS_MORGAN.npz", rep1["graph_npz_sha256"])
src_prior_path = locate("PPG1_DRUG_PATHWAY_PRIOR.npz", rep1["prior_npz_sha256"])
mns, dns = {}, {}
exec(compile(model_path.read_text(), str(model_path), "exec"), mns)
exec(compile(data_path.read_text(), str(data_path), "exec"), dns)
PPGDRN, modality_dropout, apply_pattern = mns["PPGDRN"], mns["modality_dropout"], mns["apply_modality_pattern"]
print("    protocol SHA exact | model/data/graph/prior SHA exact | epochs", FINAL_EPOCHS, "| seeds", SEEDS)
notes.update(torch=torch.__version__, rdkit=Chem.rdBase.rdkitVersion, xgboost=xgboost.__version__, sklearn=sklearn.__version__)

# --------------------------------------------------------------------------------------------------
# 1. EXTERNAL FREEZE INTEGRITY (registry SHA set + per-step manifests)
# --------------------------------------------------------------------------------------------------
print("\n[1] STEP20 EXTERNAL FREEZE INTEGRITY")
EXT = {k: find_one(n) for k, n in {
    "LABELS": "20A5C2B_PRIMARY_EXTERNAL_LABELS_LOCKED.parquet",
    "GRAPH_AUDIT": "20A5D2_PARENT_GRAPH_READINESS_AUDIT.parquet",
    "GRAPH_POLICY": "20A5D3_FROZEN_PARENT_GRAPH_POLICY.parquet",
    "PRIOR_TRIPLETS": "20A5E2D_FROZEN_EXTERNAL_DIRECT_PARENT_GENE_PATHWAY.parquet",
    "PRIOR_AVAIL": "20A5E2D_FROZEN_EXTERNAL_BIOLOGICAL_PRIOR_AVAILABILITY.parquet"}.items()}
reg = pd.read_csv(find_one("20A5F1_AUTHORITATIVE_HASH_REGISTRY.csv"))
known = {str(s).lower(): str(m) for m, s in zip(reg.MARKER, reg.EXPECTED_SHA256)}
for mf in INPUT.rglob("*MANIFEST*.csv"):
    if "20A5" in mf.name:
        try:
            m = pd.read_csv(mf)
            for c in [c for c in m.columns if "SHA" in c.upper()]:
                for s in m[c].astype(str):
                    known.setdefault(s.lower(), f"manifest:{mf.name}")
        except Exception:
            pass
for k, p in EXT.items():
    s = sha256_file(p)
    gates[f"EXT_{k}_SHA_IN_FROZEN_RECORDS"] = s in known
    print(f"    {'PASS' if s in known else 'FAIL'} | {k:<15} {s[:16]}... -> {known.get(s, 'NOT FOUND')}")

# --------------------------------------------------------------------------------------------------
# 2. SOURCE DATA (all 135,106 pairs) + CELL TENSOR ON ALL 713 CELLS
# --------------------------------------------------------------------------------------------------
print("\n[2] SOURCE DATA (all pairs) AND SOURCE-ONLY PREPROCESSING")
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
src = pd.read_parquet(PAIRS, columns=["IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "LN_IC50"])
src = src.sort_values("IMPLEMENTATION_PAIR_INDEX", kind="mergesort").reset_index(drop=True)
gates["SOURCE_PAIRS_135106"] = len(src) == 135106 and np.isfinite(src.LN_IC50).all()
OMICS = [find_one(n) for n in ("18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz",
                               "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz", "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz")]
X, scaler = dns["build_cell_tensor"](*OMICS, list(range(713)))
gates["X_ALL_713_FINITE"] = X.shape == (713, N_PW, 6) and bool(np.isfinite(X).all())
cells = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_CELL_INDEX.csv")).sort_values("PATHWAY_CELL_INDEX").reset_index(drop=True)
cell_row = dict(zip(cells.CANONICAL_CELL_ID.astype(str), cells.PATHWAY_CELL_INDEX.astype(int)))
y_src = src.LN_IC50.to_numpy(np.float64)
print(f"    source pairs {len(src):,} | y mean {y_src.mean():.4f} sd {y_src.std():.4f} | scaler cells {scaler['n_train_cells']}")

# --------------------------------------------------------------------------------------------------
# 3. EXTERNAL COHORT IDENTITIES (no label column) + GRAPHS + PRIOR
# --------------------------------------------------------------------------------------------------
print("\n[3] EXTERNAL COHORT (identities only), MOLECULAR GRAPHS, PRIOR")
ext = pd.read_parquet(EXT["LABELS"], columns=["DRUG_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "N_MEASUREMENTS", "N_ASSAYS"])
gates["EXT_PAIRS_254141"] = len(ext) == 254141
ext["DRUG_PARENT_INCHIKEY"] = ext.DRUG_PARENT_INCHIKEY.astype(str).str.upper()
ext["CELL_ROW"] = ext.CANONICAL_CELL_ID.astype(str).map(cell_row)
gates["EXT_ALL_CELLS_MAPPED"] = bool(ext.CELL_ROW.notna().all())
ext["CELL_ROW"] = ext.CELL_ROW.astype(int)
pol = pd.read_parquet(EXT["GRAPH_POLICY"], columns=["DRUG_PARENT_INCHIKEY", "PRIMARY_GRAPH_READY"])
aud = pd.read_parquet(EXT["GRAPH_AUDIT"], columns=["DRUG_PARENT_INCHIKEY", "CANONICAL_SMILES", "RDKIT_CANONICAL_SMILES"])
ext_drugs = pd.DataFrame({"DRUG_PARENT_INCHIKEY": sorted(ext.DRUG_PARENT_INCHIKEY.unique())})
ext_drugs = ext_drugs.merge(pol, how="left").merge(aud, how="left")
ext_drugs.DRUG_PARENT_INCHIKEY = ext_drugs.DRUG_PARENT_INCHIKEY.astype(str).str.upper()
gates["EXT_ALL_DRUGS_PRIMARY_GRAPH_READY"] = bool(ext_drugs.PRIMARY_GRAPH_READY.fillna(False).astype(bool).all())
EXT_GRAPH_NPZ = OUT / "E09_EXTERNAL_DRUG_GRAPHS.npz"

CHI = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"]
HYB = ["UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP2D", "SP3D", "SP3D2", "OTHER"]
BT = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
ST = ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"]
def valence(a, kind):
    try:
        return a.GetValence(Chem.rdchem.ValenceType.IMPLICIT if kind == "i" else Chem.rdchem.ValenceType.EXPLICIT)
    except Exception:
        return a.GetImplicitValence() if kind == "i" else a.GetExplicitValence()
def onehot(v, ch):
    o = [0.0] * len(ch); o[ch.index(v) if v in ch else len(ch) - 1] = 1.0; return o
def atom_feat(a):   # identical to PPG_DRN-1
    return [a.GetAtomicNum() / 100, a.GetDegree() / 8, a.GetTotalDegree() / 8, a.GetFormalCharge() / 4,
            a.GetTotalNumHs() / 8, valence(a, "i") / 8, valence(a, "e") / 8, a.GetTotalValence() / 8,
            a.GetMass() / 250, float(a.GetIsAromatic()), float(a.IsInRing()), a.GetIsotope() / 250,
            a.GetNumRadicalElectrons() / 4] + onehot(str(a.GetChiralTag()), CHI) + onehot(str(a.GetHybridization()), HYB)
def bond_feat(b):
    bt = str(b.GetBondType())
    return [float(bt == t) for t in BT] + [float(b.GetIsConjugated()), float(b.IsInRing())] + onehot(str(b.GetStereo()), ST)
fpgen_cls = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)   # STEP23B recipe

if EXT_GRAPH_NPZ.exists():
    eg = dict(np.load(EXT_GRAPH_NPZ, allow_pickle=False)); print("    external graphs reused from", EXT_GRAPH_NPZ.name)
else:
    Xs, EIs, EAs, nptr, eptr, FPs, used, bad = [], [], [], [0], [0], [], [], 0
    for k, s1, s2 in zip(ext_drugs.DRUG_PARENT_INCHIKEY, ext_drugs.CANONICAL_SMILES, ext_drugs.RDKIT_CANONICAL_SMILES):
        m = Chem.MolFromSmiles(str(s1)) if isinstance(s1, str) else None
        src_used = "CHEMBL_CANONICAL"
        if m is None and isinstance(s2, str):
            m = Chem.MolFromSmiles(s2); src_used = "RDKIT_CANONICAL"
        if m is None or m.GetNumAtoms() == 0:
            bad += 1; m = Chem.MolFromSmiles("C"); src_used = "PARSE_FAILED_PLACEHOLDER"
        x = np.asarray([atom_feat(a) for a in m.GetAtoms()], np.float32)
        e, ea = [], []
        for b in m.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); f = bond_feat(b)
            e += [(u, v), (v, u)]; ea += [f, f]
        e = np.asarray(e, np.int64).reshape(-1, 2).T + nptr[-1]
        Xs.append(x); EIs.append(e); EAs.append(np.asarray(ea, np.float32).reshape(-1, 12))
        nptr.append(nptr[-1] + len(x)); eptr.append(eptr[-1] + e.shape[1])
        FPs.append(np.packbits(np.asarray(fpgen_cls.GetFingerprintAsNumPy(m), np.uint8)))
        used.append(src_used)
    eg = dict(x=np.concatenate(Xs), edge_index=np.concatenate(EIs, axis=1), edge_attr=np.concatenate(EAs),
              node_ptr=np.asarray(nptr, np.int64), edge_ptr=np.asarray(eptr, np.int64),
              fp1024_packed=np.stack(FPs), smiles_source=np.asarray(used), parent_inchikey=ext_drugs.DRUG_PARENT_INCHIKEY.to_numpy())
    np.savez_compressed(EXT_GRAPH_NPZ, **eg)
    notes["external_parse_failures"] = int(bad)
src_counts = pd.Series(eg["smiles_source"]).value_counts().to_dict()
notes["external_smiles_source_counts"] = src_counts
gates["EXT_NO_PARSE_FAILURE"] = src_counts.get("PARSE_FAILED_PLACEHOLDER", 0) == 0
gates["EXT_GRAPH_ORDER_MATCHES"] = bool(np.array_equal(eg["parent_inchikey"], ext_drugs.DRUG_PARENT_INCHIKEY.to_numpy()))
n_ext = len(ext_drugs)
print(f"    external drugs {n_ext:,} | SMILES source {src_counts} | total atoms {eg['x'].shape[0]:,}")

pidx = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv"))
pw_pos = dict(zip(pidx.REACTOME_PATHWAY_ID.astype(str), pidx.PATHWAY_MATRIX_INDEX.astype(int)))
tri = pd.read_parquet(EXT["PRIOR_TRIPLETS"], columns=["DRUG_PARENT_INCHIKEY", "REACTOME_PATHWAY_ID"]).drop_duplicates()
tri["DRUG_PARENT_INCHIKEY"] = tri.DRUG_PARENT_INCHIKEY.astype(str).str.upper()
tri["POS"] = tri.REACTOME_PATHWAY_ID.astype(str).map(pw_pos)
notes["prior_triplet_pathways_outside_universe"] = int(tri.POS.isna().sum())
tri = tri.dropna(subset=["POS"])
drow = {k: i for i, k in enumerate(ext_drugs.DRUG_PARENT_INCHIKEY)}
tri = tri[tri.DRUG_PARENT_INCHIKEY.isin(drow)]
prior_rows = tri.DRUG_PARENT_INCHIKEY.map(drow).to_numpy(np.int64); prior_cols = tri.POS.astype(int).to_numpy()
ext_avail = np.zeros(n_ext, np.float32); ext_avail[np.unique(prior_rows)] = 1.0
notes.update(external_drugs_with_prior=int(ext_avail.sum()), external_prior_edges=int(len(prior_rows)))
print(f"    external drugs with prior {int(ext_avail.sum()):,} / {n_ext:,} | drug-pathway edges {len(prior_rows):,} "
      f"| pathway IDs outside 2,123 universe (ignored) {notes['prior_triplet_pathways_outside_universe']}")
ext["DRUG_ROW"] = ext.DRUG_PARENT_INCHIKEY.map(drow).astype(int)

# --------------------------------------------------------------------------------------------------
# 4. PPG_DRN FINAL MODELS (all source pairs, 3 epochs, 3 seeds)
# --------------------------------------------------------------------------------------------------
print("\n[4] PPG_DRN FINAL SOURCE TRAINING")
g = np.load(src_graph_path, allow_pickle=False); pz = np.load(src_prior_path, allow_pickle=False)
assert np.array_equal(g["parent_inchikey"], pd.read_csv(find_one("23A_SOURCE_DRUG_INDEX.csv")).sort_values("DRUG_PARENT_ROW").STRICT_PARENT_INCHIKEY.str.upper().to_numpy())
G = {k: torch.as_tensor(g[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
FPt = torch.as_tensor(g["morgan_fp"]).to(DEV)
PR, AV = torch.as_tensor(pz["prior"]).to(DEV), torch.as_tensor(pz["available"]).to(DEV)
Xg = torch.as_tensor(X).to(DEV)
cell_t = torch.as_tensor(src.PATHWAY_CELL_ROW.to_numpy().copy()).to(DEV)
drug_t = torch.as_tensor(src.DRUG_PARENT_ROW.to_numpy().copy()).to(DEV)
y_t = torch.as_tensor(y_src, dtype=torch.float32).to(DEV)
BUFFER_KEYS = None
final_ck = {}
for seed in SEEDS:
    ck, done = OUT / f"PPG_DRN_FINAL_SEED{seed}.pt", OUT / f"PPG_DRN_FINAL_SEED{seed}.json"
    if done.exists() and ck.exists() and json.loads(done.read_text())["checkpoint_sha256"] == sha256_file(ck):
        final_ck[seed] = ck; print(f"    seed {seed}: reused finished checkpoint"); continue
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    model = PPGDRN(G, FPt, PR, AV, variant="FULL").to(DEV)
    with torch.no_grad():
        model.head[-1].bias.fill_(float(y_src.mean()))
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed)
    idx = np.arange(len(src)); hist = []
    for ep in range(1, FINAL_EPOCHS + 1):
        model.train(); t0 = time.time(); perm = rng.permutation(idx); tot = 0.0
        for i in range(0, len(perm), 256):
            b = torch.as_tensor(perm[i:i + 256]).to(DEV)
            xb = modality_dropout(Xg[cell_t[b]], p=0.30, generator=gen)
            loss = torch.nn.functional.mse_loss(model(xb, drug_t[b]), y_t[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item() * len(b)
        hist.append(dict(epoch=ep, train_mse=tot / len(perm), sec=time.time() - t0))
        print(f"    seed {seed} | epoch {ep}/{FINAL_EPOCHS} | train_MSE {tot/len(perm):.4f} | {time.time()-t0:.0f}s")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ck)
    atomic_json(done, dict(seed=seed, epochs=FINAL_EPOCHS, history=hist, checkpoint_sha256=sha256_file(ck),
                           source_pairs=len(src), scaler_cells=713, protocol_sha256=PROTOCOL_SHA,
                           model_source_sha256=MODEL_SHA, data_module_sha256=DATA_SHA))
    final_ck[seed] = ck
    del model, opt; torch.cuda.empty_cache()
gates["THREE_FINAL_CHECKPOINTS"] = len(final_ck) == 3

# --------------------------------------------------------------------------------------------------
# 5. PPG_DRN EXTERNAL PREDICTION (drug chunks; trained parameters copied into chunk models)
# --------------------------------------------------------------------------------------------------
print("\n[5] PPG_DRN EXTERNAL PREDICTION")
ext = ext.sort_values(["DRUG_ROW", "CELL_ROW"], kind="mergesort").reset_index(drop=True)
CHUNK = 2000
starts = list(range(0, n_ext, CHUNK))
preds = {s: np.zeros(len(ext), np.float32) for s in SEEDS}
dr = ext.DRUG_ROW.to_numpy(); cr = ext.CELL_ROW.to_numpy()
bounds = np.searchsorted(dr, [s for s in starts] + [n_ext])
state = {s: torch.load(final_ck[s], map_location=DEV) for s in SEEDS}
t0 = time.time()
for ci, s0 in enumerate(starts):
    s1 = min(s0 + CHUNK, n_ext)
    a0, a1 = eg["node_ptr"][s0], eg["node_ptr"][s1]
    e0, e1 = eg["edge_ptr"][s0], eg["edge_ptr"][s1]
    cg = {"x": torch.as_tensor(eg["x"][a0:a1]).to(DEV),
          "edge_index": torch.as_tensor(eg["edge_index"][:, e0:e1] - a0).to(DEV),
          "edge_attr": torch.as_tensor(eg["edge_attr"][e0:e1]).to(DEV),
          "node_ptr": torch.as_tensor(eg["node_ptr"][s0:s1 + 1] - a0).to(DEV)}
    m = (prior_rows >= s0) & (prior_rows < s1)
    cprior = torch.zeros((s1 - s0, N_PW), device=DEV)
    cprior[torch.as_tensor(prior_rows[m] - s0).to(DEV), torch.as_tensor(prior_cols[m]).to(DEV)] = 1.0
    cav = torch.as_tensor(ext_avail[s0:s1]).to(DEV)
    cm = PPGDRN(cg, torch.zeros((s1 - s0, 2048), device=DEV), cprior, cav, variant="FULL").to(DEV)
    if BUFFER_KEYS is None:
        BUFFER_KEYS = {k for k, _ in cm.named_buffers()}
    p0, p1 = bounds[ci], bounds[ci + 1]
    for s in SEEDS:
        missing, unexpected = cm.load_state_dict({k: v for k, v in state[s].items() if k not in BUFFER_KEYS}, strict=False)
        assert set(missing) <= BUFFER_KEYS and not unexpected
        cm.eval()
        with torch.no_grad():
            for i in range(p0, p1, 2048):
                j = min(i + 2048, p1)
                xb = apply_pattern(Xg[torch.as_tensor(cr[i:j]).to(DEV)], "FULL")
                preds[s][i:j] = cm(xb, torch.as_tensor(dr[i:j] - s0).to(DEV)).float().cpu().numpy()
    del cm, cg, cprior; torch.cuda.empty_cache()
    if ci % 10 == 0 or ci == len(starts) - 1:
        print(f"    chunk {ci+1}/{len(starts)} | pairs {p1:,}/{len(ext):,} | {time.time()-t0:.0f}s")
for s in SEEDS:
    ext[f"PRED_PPG_DRN_SEED{s}"] = preds[s]
ext["PRED_PPG_DRN_ENSEMBLE"] = np.mean([preds[s] for s in SEEDS], axis=0)
gates["PPG_DRN_PREDICTIONS_FINITE"] = bool(np.isfinite(ext[[f"PRED_PPG_DRN_SEED{s}" for s in SEEDS]].to_numpy()).all())

# sanity: the chunked path reproduces the source model on source pairs (seed 5101, first 4096 source pairs)
chk_m = PPGDRN(G, FPt, PR, AV, variant="FULL").to(DEV); chk_m.load_state_dict(state[SEEDS[0]]); chk_m.eval()
with torch.no_grad():
    b = torch.arange(4096, device=DEV)
    p_full = chk_m(apply_pattern(Xg[cell_t[b]], "FULL"), drug_t[b]).cpu().numpy()
    cm2 = PPGDRN(G, FPt, PR, AV, variant="FULL").to(DEV)
    cm2.load_state_dict({k: v for k, v in state[SEEDS[0]].items() if k not in BUFFER_KEYS}, strict=False); cm2.eval()
    p_chunk = cm2(apply_pattern(Xg[cell_t[b]], "FULL"), drug_t[b]).cpu().numpy()
gates["PARAMETER_TRANSFER_EXACT"] = bool(np.allclose(p_full, p_chunk, atol=1e-5))
del chk_m, cm2; torch.cuda.empty_cache()

# --------------------------------------------------------------------------------------------------
# 6. CLASSICAL BASELINES (STEP23B recipe, source only)
# --------------------------------------------------------------------------------------------------
print("\n[6] CLASSICAL BASELINES (source only)")
ext["PRED_GLOBAL_MEAN"] = np.float32(y_src.mean())
cmean = src.groupby("PATHWAY_CELL_ROW").LN_IC50.mean()
ext["PRED_CELL_MEAN"] = ext.CELL_ROW.map(cmean).astype(np.float32)
gates["CELL_MEAN_COVERS_ALL_EXTERNAL_CELLS"] = bool(ext.PRED_CELL_MEAN.notna().all())
expr = dns["_one"](np.load(OMICS[0])).astype(np.float64); dmg = dns["_one"](np.load(OMICS[1])).astype(np.float64)
cnv = dns["_one"](np.load(OMICS[2])).astype(np.float64); mk = np.load(OMICS[3])
frac, cprof = mk["finite_member_fraction"].astype(np.float32), mk["cnv_profile_observed"].astype(np.float32)
ez = (expr - expr.mean(0)) / np.where(expr.std(0) < 1e-8, 1.0, expr.std(0))
with np.errstate(all="ignore"):
    cm_, cs_ = np.nanmean(cnv, 0), np.nanstd(cnv, 0)
cm_ = np.where(np.isfinite(cm_), cm_, 0.0); cs_ = np.where(np.isfinite(cs_) & (cs_ >= 1e-8), cs_, 1.0)
cz = np.where(np.isfinite((cnv - cm_) / cs_), (cnv - cm_) / cs_, 0.0)
pcs = [PCA(n_components=48, svd_solver="full").fit(a).transform(a).astype(np.float32) for a in (ez, dmg, cz)]
sample_feat = np.concatenate(pcs + [cprof[:, None], frac.mean(axis=1, keepdims=True)], axis=1).astype(np.float32)
s11 = pd.read_csv(find_one("11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"))
s11["_P"] = s11.frozen_parent_inchikey.astype(str).str.upper()
smap = s11.dropna(subset=["pubchem_parent_smiles_isomeric"]).groupby("_P").pubchem_parent_smiles_isomeric.first()
src_fp = np.zeros((N_DRUGS, 1024), np.float32)
for i, k in enumerate(g["parent_inchikey"]):
    mol = Chem.MolFromSmiles(smap[k]); assert Chem.MolToInchiKey(mol) == k, f"identity mismatch {k}"
    src_fp[i] = fpgen_cls.GetFingerprintAsNumPy(mol)
def feats(drug_fp_rows, cell_rows):
    return np.concatenate([drug_fp_rows, sample_feat[cell_rows]], axis=1).astype(np.float32)
Xs_src = feats(src_fp[src.DRUG_PARENT_ROW.to_numpy()], src.PATHWAY_CELL_ROW.to_numpy())
gates["CLASSICAL_FEATURE_DIM_1170"] = Xs_src.shape[1] == 1170
sc = StandardScaler().fit(Xs_src)
Xs_src_s = sc.transform(Xs_src).astype(np.float32)
ridge = Ridge(alpha=0.1).fit(Xs_src_s, y_src)
xgb = XGBRegressor(objective="reg:squarederror", n_estimators=250, learning_rate=0.05, max_depth=6, min_child_weight=1,
                   subsample=0.80, colsample_bytree=0.80, reg_lambda=1.0, reg_alpha=0.0, tree_method="hist",
                   random_state=1001, n_jobs=-1)
t0 = time.time(); xgb.fit(Xs_src_s, y_src, verbose=False); print(f"    XGBoost fit {time.time()-t0:.0f}s | Ridge alpha 0.1")
ext_fp = np.unpackbits(eg["fp1024_packed"], axis=1)[:, :1024].astype(np.float32)
pr_r, pr_x = np.zeros(len(ext), np.float32), np.zeros(len(ext), np.float32)
for i in range(0, len(ext), 50000):
    j = min(i + 50000, len(ext))
    Xe = sc.transform(feats(ext_fp[dr[i:j]], cr[i:j])).astype(np.float32)
    pr_r[i:j] = ridge.predict(Xe); pr_x[i:j] = xgb.predict(Xe)
ext["PRED_RIDGE"], ext["PRED_XGBOOST"] = pr_r, pr_x
del Xs_src, Xs_src_s; gc.collect()
pcols = [c for c in ext.columns if c.startswith("PRED_")]
gates["ALL_PREDICTIONS_FINITE"] = bool(np.isfinite(ext[pcols].to_numpy()).all())
ext["HAS_EXTERNAL_PRIOR"] = ext_avail[dr].astype(np.int8)

# --------------------------------------------------------------------------------------------------
# 7. PREDICTION LOCK (before any external label access)
# --------------------------------------------------------------------------------------------------
print("\n[7] PREDICTION LOCK")
pred_path = OUT / "E09_EXTERNAL_PREDICTIONS.parquet"
lock_path = OUT / "EXTERNAL_PREDICTION_LOCK.json"
if lock_path.exists():
    raise RuntimeError("EXTERNAL_PREDICTION_LOCK.json already exists: predictions are frozen. Do not recompute; send output.")
keep = ["DRUG_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "DRUG_ROW", "CELL_ROW", "N_MEASUREMENTS", "N_ASSAYS", "HAS_EXTERNAL_PRIOR"] + pcols
ext[keep].to_parquet(pred_path, index=False)
summ = ext[pcols].describe().T[["mean", "std", "min", "max"]].round(4)
print(summ.to_string())
lock = dict(stage="E09-1", locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            external_label_values_read=False, protocol_sha256=PROTOCOL_SHA,
            predictions_file=pred_path.name, predictions_sha256=sha256_file(pred_path), n_pairs=len(ext),
            prediction_columns=pcols, primary_prediction="PRED_PPG_DRN_ENSEMBLE",
            final_checkpoints={str(s): sha256_file(final_ck[s]) for s in SEEDS},
            external_graphs_sha256=sha256_file(EXT_GRAPH_NPZ), external_freeze_file_sha256={k: sha256_file(p) for k, p in EXT.items()},
            gates=gates, notes=notes)
atomic_json(lock_path, lock)
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
zp = ROOT / "NAFIZ_E09_1_FINAL_MODELS_AND_LOCK.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [lock_path, proto_path] + sorted(OUT.glob("PPG_DRN_FINAL_SEED*")):
        z.write(f, arcname=f.name)
print("\n" + "=" * 100)
print("PREDICTIONS:", pred_path, f"| {pred_path.stat().st_size/2**20:.1f} MiB | SHA {lock['predictions_sha256'][:16]}...")
print("LOCK + FINAL CHECKPOINTS ZIP:", zp, f"| {zp.stat().st_size/2**20:.2f} MiB")
print(f"EXTERNAL LABEL VALUES READ: FALSE | runtime {(time.time()-T0)/60:.1f} min")
print("STATUS:", "E09_1_PREDICTIONS_LOCKED" if not failed else "E09_1_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: E09-2 single locked external evaluation (first and only read of EXTERNAL_LN_IC50_uM)")
print("=" * 100)
