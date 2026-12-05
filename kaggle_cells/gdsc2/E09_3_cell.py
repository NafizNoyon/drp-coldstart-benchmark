# ==================================================================================================
# NAFIZ — E09-3
# EXTERNAL AUDIT — POST-HOC, EXPLORATORY (does NOT change the locked E09-2 primary result)
#
# GPU      : not needed
# INTERNET : ON only if RDKit is missing
# ATTACH   : same as E09-2 (+ nafiz-step23d1-gcnpath-full-resume, nafiz-step20a5c2a-resume-checkpoint for STEP11 SMILES)
# Needs in /kaggle/working (same session) or attached: E09_2_EVALUATED_PAIRS.parquet, E09_EXTERNAL_DRUG_GRAPHS.npz
#
# Questions (all descriptive; no model is retrained, no prediction is changed):
#   A. Label shift: how different is the external LN_IC50 distribution from the source?
#   B. Calibration vs ranking: how much of the RMSE is a constant offset (mean bias)?
#   C. Applicability domain: does performance depend on chemical similarity to the 215 training drugs?
#   D. Drug-level potency ranking: can models rank NEW drugs by mean potency across cells?
# ==================================================================================================

import sys, subprocess, json, time, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
try:
    import rdkit  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

print("=" * 100)
print("NAFIZ — E09-3 | EXTERNAL AUDIT (POST-HOC, EXPLORATORY)")
print("=" * 100)
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
ROOT = WORK / "NAFIZ_E09"; OUT = ROOT / "E09_3"; OUT.mkdir(parents=True, exist_ok=True)
LABEL = "EXTERNAL_LN_IC50_uM"
T0 = time.time(); gates = {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def first(name):
    hits = sorted(WORK.rglob(name)) + sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]

res2 = json.loads(first("E09_2_RESULTS.json").read_text())
ev_path = first("E09_2_EVALUATED_PAIRS.parquet")
gates["EVALUATED_PAIRS_SHA_MATCHES_E09_2"] = sha256_file(ev_path) == res2["evaluated_pairs_sha256"]
lock = json.loads(first("EXTERNAL_PREDICTION_LOCK.json").read_text())
eg_path = first("E09_EXTERNAL_DRUG_GRAPHS.npz")
gates["EXTERNAL_GRAPHS_SHA_MATCHES_LOCK"] = sha256_file(eg_path) == lock["external_graphs_sha256"]
assert all(gates.values()), gates
df = pd.read_parquet(ev_path)
PCOLS = lock["prediction_columns"]; MODELS = [c.replace("PRED_", "") for c in PCOLS]
y = df[LABEL].to_numpy(np.float64)

# --------------------------------------------------------------------------------------------------
# A. LABEL SHIFT
# --------------------------------------------------------------------------------------------------
print("\n[A] LABEL DISTRIBUTION: SOURCE (GDSC, train) vs EXTERNAL (ChEMBL)")
src = pd.read_parquet(first("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet"), columns=["DRUG_PARENT_ROW", "STRICT_PARENT_INCHIKEY", "LN_IC50"])
ys = src.LN_IC50.to_numpy(np.float64)
qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
shift = pd.DataFrame({"SOURCE": np.r_[ys.mean(), ys.std(), np.quantile(ys, qs), ys.min(), ys.max()],
                      "EXTERNAL": np.r_[y.mean(), y.std(), np.quantile(y, qs), y.min(), y.max()]},
                     index=["mean", "sd"] + [f"q{int(q*100):02d}" for q in qs] + ["min", "max"])
shift["DIFF"] = shift.EXTERNAL - shift.SOURCE
print(shift.round(3).to_string())
frac = dict(ext_below_source_q01=float((y < np.quantile(ys, 0.01)).mean()),
            ext_above_source_q99=float((y > np.quantile(ys, 0.99)).mean()),
            ext_above_ln_uM_5=float((y > 5.0).mean()), source_above_ln_uM_5=float((ys > 5.0).mean()))
print("   ", {k: round(v, 4) for k, v in frac.items()})
print(f"    median potency: source {np.exp(np.median(ys)):.2f} uM | external {np.exp(np.median(y)):.2f} uM")
shift.to_csv(OUT / "E09_3_A_LABEL_SHIFT.csv")

# --------------------------------------------------------------------------------------------------
# B. CALIBRATION vs RANKING (offset-removed error = SD of residual)
# --------------------------------------------------------------------------------------------------
print("\n[B] RMSE DECOMPOSITION: RMSE^2 = MEAN_BIAS^2 + SD(error)^2   (SD(error) = RMSE after removing a constant offset)")
rowsB = []
for c, m in zip(PCOLS, MODELS):
    e = df[c].to_numpy(np.float64) - y
    rowsB.append(dict(MODEL=m, RMSE=np.sqrt(np.mean(e ** 2)), MEAN_BIAS=e.mean(), OFFSET_REMOVED_RMSE=e.std(),
                      BIAS_SHARE_OF_MSE=e.mean() ** 2 / np.mean(e ** 2), PRED_SD=df[c].std(), LABEL_SD=y.std()))
B = pd.DataFrame(rowsB).sort_values("OFFSET_REMOVED_RMSE")
print(B.round(4).to_string(index=False))
B.to_csv(OUT / "E09_3_B_RMSE_DECOMPOSITION.csv", index=False)

# --------------------------------------------------------------------------------------------------
# C. APPLICABILITY DOMAIN (max Tanimoto of each external drug to the 215 source drugs)
# --------------------------------------------------------------------------------------------------
print("\n[C] APPLICABILITY DOMAIN: max Tanimoto (Morgan r2, 1024, chirality) to the 215 training drugs")
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
s11 = pd.read_csv(first("11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"))
s11["_P"] = s11.frozen_parent_inchikey.astype(str).str.upper()
smap = s11.dropna(subset=["pubchem_parent_smiles_isomeric"]).groupby("_P").pubchem_parent_smiles_isomeric.first()
src_keys = src.drop_duplicates("DRUG_PARENT_ROW").sort_values("DRUG_PARENT_ROW").STRICT_PARENT_INCHIKEY.str.upper().to_numpy()
S = np.stack([fpgen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smap[k])) for k in src_keys]).astype(np.float32)
gates["SOURCE_215_FP"] = S.shape == (215, 1024)
eg = np.load(eg_path, allow_pickle=False)
E_packed = eg["fp1024_packed"]
gates["EXT_FP_ROWS_MATCH"] = E_packed.shape[0] == int(df.DRUG_ROW.max()) + 1 or E_packed.shape[0] >= int(df.DRUG_ROW.max()) + 1
s_cnt = S.sum(1)
maxsim = np.zeros(E_packed.shape[0], np.float32); nn_src = np.zeros(E_packed.shape[0], np.int32)
for i in range(0, E_packed.shape[0], 20000):
    E = np.unpackbits(E_packed[i:i + 20000], axis=1)[:, :1024].astype(np.float32)
    inter = E @ S.T
    sim = inter / (E.sum(1, keepdims=True) + s_cnt[None, :] - inter + 1e-9)
    maxsim[i:i + 20000] = sim.max(1); nn_src[i:i + 20000] = sim.argmax(1)
print("    max-Tanimoto quantiles over external drugs:",
      {f"q{int(q*100)}": round(float(np.quantile(maxsim, q)), 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
      "| drugs with sim >= 0.99:", int((maxsim >= 0.99).sum()))
df["MAX_TANIMOTO_TO_SOURCE"] = maxsim[df.DRUG_ROW.to_numpy()]
BINS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0001]
LAB = ["<0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.7", ">=0.7"]
df["SIM_BIN"] = pd.cut(df.MAX_TANIMOTO_TO_SOURCE, BINS, labels=LAB, right=False)

def per_drug_median_scc(d, c):
    sz = d.groupby("DRUG_ROW").DRUG_ROW.transform("size")
    s = d[sz >= 10]
    if s.empty:
        return np.nan, 0
    r = s.groupby("DRUG_ROW").apply(lambda g: spearmanr(g[LABEL], g[c])[0] if g[c].std() > 1e-9 and g[LABEL].std() > 1e-9 else np.nan)
    return float(r.median()), int(r.notna().sum())

rowsC = []
for b in LAB:
    d = df[df.SIM_BIN == b]
    for c, m in zip(PCOLS, MODELS):
        e = d[c].to_numpy(np.float64) - d[LABEL].to_numpy(np.float64)
        const = d[c].std() < 1e-9
        med, nv = per_drug_median_scc(d, c) if m in ("PPG_DRN_ENSEMBLE", "XGBOOST", "RIDGE", "CELL_MEAN") else (np.nan, 0)
        rowsC.append(dict(SIM_BIN=b, MODEL=m, N_PAIRS=len(d), N_DRUGS=d.DRUG_ROW.nunique(),
                          LABEL_MEAN=d[LABEL].mean(), RMSE=np.sqrt(np.mean(e ** 2)), OFFSET_REMOVED_RMSE=e.std(),
                          SCC=np.nan if const or len(d) < 3 else spearmanr(d[LABEL], d[c])[0],
                          PER_DRUG_SCC_MEDIAN=med, PER_DRUG_VALID=nv))
C = pd.DataFrame(rowsC)
C.to_csv(OUT / "E09_3_C_APPLICABILITY_DOMAIN.csv", index=False)
show = ["PPG_DRN_ENSEMBLE", "XGBOOST", "RIDGE", "CELL_MEAN", "GLOBAL_MEAN"]
cnt = C[C.MODEL == "GLOBAL_MEAN"].set_index("SIM_BIN")[["N_PAIRS", "N_DRUGS", "LABEL_MEAN"]]
print(cnt.round(3).to_string())
for metric in ("SCC", "OFFSET_REMOVED_RMSE", "PER_DRUG_SCC_MEDIAN"):
    print(f"\n    {metric} by similarity bin")
    print(C[C.MODEL.isin(show)].pivot(index="MODEL", columns="SIM_BIN", values=metric)[LAB].round(4).to_string())

# --------------------------------------------------------------------------------------------------
# D. DRUG-LEVEL POTENCY RANKING (mean over each drug's cells; drugs with >= 3 cells)
# --------------------------------------------------------------------------------------------------
print("\n[D] DRUG-LEVEL POTENCY RANKING (Spearman of per-drug mean label vs per-drug mean prediction)")
g = df.groupby("DRUG_ROW")
n_c = g.size()
rowsD = []
for min_c in (1, 3, 10):
    keep = n_c[n_c >= min_c].index
    gm = g[[LABEL] + PCOLS].mean().loc[keep]
    for c, m in zip(PCOLS, MODELS):
        rowsD.append(dict(MIN_CELLS=min_c, MODEL=m, N_DRUGS=len(gm),
                          SCC=np.nan if gm[c].std() < 1e-9 else spearmanr(gm[LABEL], gm[c])[0]))
D = pd.DataFrame(rowsD)
D.to_csv(OUT / "E09_3_D_DRUG_LEVEL_RANKING.csv", index=False)
print(D.pivot(index="MODEL", columns="MIN_CELLS", values="SCC").round(4).to_string())
print("    drugs per min-cells:", D.groupby("MIN_CELLS").N_DRUGS.first().to_dict())

# --------------------------------------------------------------------------------------------------
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
df[["DRUG_PARENT_INCHIKEY", "DRUG_ROW", "MAX_TANIMOTO_TO_SOURCE"]].drop_duplicates("DRUG_ROW").assign(
    NEAREST_SOURCE_INCHIKEY=lambda t: src_keys[nn_src[t.DRUG_ROW.to_numpy()]]).to_csv(OUT / "E09_3_EXTERNAL_DRUG_SIMILARITY.csv", index=False)
json.dump(dict(stage="E09-3", label="POST-HOC EXPLORATORY; locked E09-2 primary result unchanged", label_shift=frac,
               gates=gates, inputs=dict(evaluated_pairs_sha256=res2["evaluated_pairs_sha256"], external_graphs_sha256=lock["external_graphs_sha256"])),
          open(OUT / "E09_3_SUMMARY.json", "w"), indent=2, default=float)
zp = ROOT / "NAFIZ_E09_3_EXTERNAL_AUDIT.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        z.write(f, arcname=f.name)
print("\n" + "=" * 100)
print("ZIP:", zp, f"| {zp.stat().st_size/2**20:.1f} MiB | runtime {(time.time()-T0)/60:.1f} min")
print("STATUS:", "E09_3_AUDIT_COMPLETE" if all(gates.values()) else "E09_3_REVIEW_REQUIRED")
print("=" * 100)
