"""Review 1, Q1-029: numeric ablation and modality-masking table for PPG-DRN with two-way cluster-bootstrap CIs.

Inputs are the archived locked test predictions (no retraining, no new test reads):
  data/ppg_drn/full/<RUN>/TEST_PREDICTIONS.csv      (full model + test-time masking columns)
  data/ppg_drn/ablations/<VARIANT>/<RUN>/TEST_PREDICTIONS.csv
Difference = RMSE(variant) - RMSE(full model) under identical bootstrap weights (positive = variant worse).
Per run: dcboot.compare (percentile CI). Strict mean: dcboot.compare_pooled (joint resampling across replicates).
Post hoc and exploratory: CIs are unadjusted.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dcboot" / "src"))
import dcboot as dc  # noqa: E402

SEED, B = 20261212, 2000
D = ROOT / "data" / "ppg_drn"
OUT = ROOT / "analysis" / "review1" / "out"
OUT.mkdir(parents=True, exist_ok=True)
STRICT = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3"]
ALL5 = STRICT + ["SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
VARIANTS = ["EXPRESSION_ONLY", "EXPRESSION_PLUS_DAMAGING", "NO_TARGET_PRIOR", "NO_PATHWAY_MODULE", "NO_DRUG_GRAPH"]
MASKS = {"Y_PRED_NO_CNV": "CNV masked", "Y_PRED_NO_DAMAGING": "Mutation masked", "Y_PRED_EXPRESSION_ONLY": "CNV and mutation masked"}


def load_full(run):
    f = pd.read_csv(D / "full" / run / "TEST_PREDICTIONS.csv")
    return f.rename(columns={"Y_TRUE_LN_IC50": "y", "DRUG_PARENT_ROW": "drug", "PATHWAY_CELL_ROW": "cell", "Y_PRED_FULL": "full"})


def row(kind, name, run, r):
    return dict(kind=kind, variant=name, run=run, delta=r["delta"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_boot=r["p_boot"],
                n_drugs=r["n_drugs"], n_cells=r["n_cells"])


rows = []
# training-time ablations (strict replicates 1-3)
for v in VARIANTS:
    frames = []
    for i, run in enumerate(STRICT):
        f = load_full(run)
        a = pd.read_csv(D / "ablations" / v / run / "TEST_PREDICTIONS.csv")[["IMPLEMENTATION_PAIR_INDEX", "Y_PRED"]]
        m = f.merge(a, on="IMPLEMENTATION_PAIR_INDEX", validate="one_to_one")
        assert len(m) == len(f), (v, run)
        frames.append(m[["y", "drug", "cell", "full", "Y_PRED"]].rename(columns={"Y_PRED": "variant"}))
        r = dc.compare(m.y, m.Y_PRED, m.full, m.drug, m.cell, B=B, seed=SEED + i)
        rows.append(row("training ablation", v, run, r))
    r = dc.compare_pooled(frames, "variant", "full", B=B, seed=SEED + 10)
    rows.append(row("training ablation", v, "STRICT_MEAN", r))

# test-time masking (same locked full model, all five runs)
for col, name in MASKS.items():
    frames = []
    for i, run in enumerate(ALL5):
        f = load_full(run)
        r = dc.compare(f.y, f[col], f.full, f.drug, f.cell, B=B, seed=SEED + 20 + i)
        rows.append(row("test-time masking", name, run, r))
        if run in STRICT:
            frames.append(f[["y", "drug", "cell", "full"]].assign(variant=f[col]))
    r = dc.compare_pooled(frames, "variant", "full", B=B, seed=SEED + 30)
    rows.append(row("test-time masking", name, "STRICT_MEAN", r))

T = pd.DataFrame(rows)
T.to_csv(OUT / "S10_PPG_ABLATION_MASKING_CI.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string(index=False))

# check against the archived point estimates
abl = pd.read_csv(D / "ablations" / "PPG4_E07_ALL_RUNS.csv")
chk = T[(T.kind == "training ablation") & (T.run != "STRICT_MEAN")].merge(
    abl, left_on=["variant", "run"], right_on=["ABLATION", "RUN"])
mx = (chk.delta - chk.DELTA_RMSE_VS_FULL).abs().max()
print("max |delta - archived DELTA_RMSE_VS_FULL| =", mx)
assert mx < 1e-4
