"""Review 1, Q1-015 (post hoc, archived locked external predictions; no new label read): how much of the external error is
attributable to (i) a constant offset, (ii) the different censoring of the two label sources and (iii) chemical distance.

Steps, applied cumulatively to each model's squared error on the 254,141 ChEMBL 33 pairs:
  0  raw RMSE
  1  offset removed: each model's mean bias subtracted
  2  common censoring limit: labels and predictions clipped at ln(100 uM) = 4.605, the upper limit of the external labels
     (99.9th percentile; maximum 5.48), then offset removed again.  Without refitting the models this is a lower bound on
     what censoring-harmonised training could achieve; the refit is done in the Kaggle cell P9 (classical models).
  3  similarity re-weighting: external compounds re-weighted so that their distribution of maximum Tanimoto similarity to the
     215 training drugs matches the leave-one-out distribution among the training drugs themselves (bins of E09_3).
Share of MSE explained by a step = (MSE before - MSE after) / raw MSE.  Pair-level weights; drug-clustered bootstrap CIs
(B = 1000, seed 20261214) for the step-3 RMSE.
"""
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
E = pd.read_parquet(REPO / "data/external/E09_2/E09_2_EVALUATED_PAIRS.parquet")
S = pd.read_csv(REPO / "data/external/E09_3/E09_3_EXTERNAL_DRUG_SIMILARITY.csv")[["DRUG_PARENT_INCHIKEY", "MAX_TANIMOTO_TO_SOURCE"]]
E = E.merge(S, on="DRUG_PARENT_INCHIKEY", how="left", validate="many_to_one"); assert E.MAX_TANIMOTO_TO_SOURCE.notna().all()
MODELS = {"Global mean": "PRED_GLOBAL_MEAN", "Cell-line mean": "PRED_CELL_MEAN", "Ridge": "PRED_RIDGE", "XGBoost": "PRED_XGBOOST",
          "PPG-DRN (ensemble)": "PRED_PPG_DRN_ENSEMBLE"}
CAP = float(np.log(100.0))
BINS = [(-1, 0.2, "<0.2"), (0.2, 0.3, "0.2-0.3"), (0.3, 0.4, "0.3-0.4"), (0.4, 0.5, "0.4-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 2, ">0.7")]


def binof(x):
    lab = np.empty(len(x), dtype=object)
    for lo, hi, b in BINS:
        m = (x >= lo) & (x < hi) if b != "0.5-0.7" else (x >= lo) & (x <= hi)
        if b == ">0.7": m = x > 0.7
        lab[m] = b
    return lab


# leave-one-out similarity among the 215 training drugs
D = pd.read_csv(REPO / "data/gdsc2/11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv")
D = D[D.graph_eligible.astype(bool) & D.strict_identity_ready.astype(bool)].drop_duplicates("frozen_parent_inchikey")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in D.representative_parent_smiles]
loo = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps[:i] + fps[i + 1:])) for i, f in enumerate(fps)])
print("training drugs:", len(fps))
src = pd.Series(binof(loo)).value_counts(normalize=True)
E["BIN"] = binof(E.MAX_TANIMOTO_TO_SOURCE.to_numpy())
ext = E.drop_duplicates("DRUG_PARENT_INCHIKEY").BIN.value_counts(normalize=True)
wbin = (src / ext).reindex([b for *_, b in BINS]).fillna(0.0)
E["W"] = E.BIN.map(wbin).astype(float)
y = E.EXTERNAL_LN_IC50_uM.to_numpy(); w = E.W.to_numpy()
drug_codes, drug_idx = np.unique(E.DRUG_PARENT_INCHIKEY, return_inverse=True)
rng = np.random.default_rng(20261214); BW = rng.multinomial(len(drug_codes), np.ones(len(drug_codes)) / len(drug_codes), size=1000)

rows = []
for name, col in MODELS.items():
    p = E[col].to_numpy()
    e0 = p - y; mse0 = np.mean(e0 ** 2)
    e1 = e0 - e0.mean(); mse1 = np.mean(e1 ** 2)
    yc, pc = np.minimum(y, CAP), np.minimum(p, CAP); e2 = (pc - yc) - (pc - yc).mean(); mse2 = np.mean(e2 ** 2)
    e3 = (pc - yc) - np.average(pc - yc, weights=w); mse3 = np.average(e3 ** 2, weights=w)
    num = np.bincount(drug_idx, weights=w * e3 ** 2, minlength=len(drug_codes)); den = np.bincount(drug_idx, weights=w, minlength=len(drug_codes))
    boot = np.sqrt((BW @ num) / (BW @ den))
    rows.append(dict(MODEL=name, RMSE_RAW=np.sqrt(mse0), RMSE_OFFSET_REMOVED=np.sqrt(mse1), RMSE_COMMON_CENSORING=np.sqrt(mse2),
                     RMSE_SIMILARITY_REWEIGHTED=np.sqrt(mse3), RW_CI_LO=np.percentile(boot, 2.5), RW_CI_HI=np.percentile(boot, 97.5),
                     SHARE_OFFSET=(mse0 - mse1) / mse0, SHARE_CENSORING=(mse1 - mse2) / mse0, SHARE_SIMILARITY=(mse2 - mse3) / mse0,
                     SHARE_REMAINING=mse3 / mse0))
T = pd.DataFrame(rows)
T.to_csv(OUT / "EXTERNAL_DECOMPOSITION.csv", index=False)
pd.DataFrame(dict(BIN=wbin.index, SOURCE_LOO_SHARE=src.reindex(wbin.index).fillna(0).values, EXTERNAL_SHARE=ext.reindex(wbin.index).fillna(0).values,
                  WEIGHT=wbin.values)).to_csv(OUT / "EXTERNAL_DECOMPOSITION_WEIGHTS.csv", index=False)
pd.set_option("display.width", 220)
print(pd.read_csv(OUT / "EXTERNAL_DECOMPOSITION_WEIGHTS.csv").round(3).to_string(index=False))
print(T.round(3).to_string(index=False))
