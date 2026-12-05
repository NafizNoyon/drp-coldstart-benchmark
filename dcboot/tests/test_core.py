import numpy as np, pandas as pd, pytest
from pathlib import Path
import dcboot as dc

def test_holm_known_values():
    assert np.allclose(dc.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

def test_weights_shape_and_totals():
    drug = np.repeat(np.arange(5), 4); cell = np.tile(np.arange(4), 5)
    w = dc.two_way_weights(drug, cell, B=50, rng=1)
    assert w.shape == (50, 20) and np.all(w >= 0)

def test_compare_identical_models_is_zero():
    rng = np.random.default_rng(0); drug = np.repeat(np.arange(21), 10); cell = np.tile(np.arange(10), 21)
    y = rng.normal(size=210); p = y + rng.normal(size=210)
    r = dc.compare(y, p, p, drug, cell, B=200, seed=1)
    assert r["delta"] == 0 and r["se"] == 0

def test_t_interval_wider_than_percentile_on_average():
    rng = np.random.default_rng(2); drug = np.repeat(np.arange(21), 30); cell = np.tile(np.arange(30), 21)
    eff = rng.normal(size=21)[drug]; y = rng.normal(size=630)
    a = y + eff + rng.normal(size=630); b = y + 0.8 * eff + rng.normal(size=630)
    p = dc.compare(y, a, b, drug, cell, B=500, seed=3, ci="percentile"); t = dc.compare(y, a, b, drug, cell, B=500, seed=3, ci="t")
    assert (t["ci_hi"] - t["ci_lo"]) >= 0.95 * (p["ci_hi"] - p["ci_lo"])

DATA = Path(__file__).resolve().parents[2] / "data" / "gdsc2"

@pytest.mark.skipif(not (DATA / "E11_MATCHED_TEST_PREDICTIONS.parquet").exists(), reason="paper data not present")
def test_reproduces_paper_strict_mean_interval():
    """Strict-mean PPG-DRN minus global mean: -0.234 (-0.627 to 0.179), seed 20261101, B=2000 (Table S6)."""
    u = pd.read_parquet(DATA / "E11_MATCHED_TEST_PREDICTIONS.parquet"); c = pd.read_parquet(DATA / "23B2_HELDOUT_TEST_PREDICTIONS.parquet")
    c["RUN"] = c.SETTING.str.upper() + "_R" + c.REPLICATE.astype(str)
    runs = ["STRICT_DOUBLE_BLIND_R1", "STRICT_DOUBLE_BLIND_R2", "STRICT_DOUBLE_BLIND_R3", "SCAFFOLD_DRUG_BLIND_R1", "CELL_BLIND_R1"]
    W = u[u.MODEL == "PPG_DRN"][["RUN", "IMPLEMENTATION_PAIR_INDEX", "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "Y_TRUE", "Y_PRED"]]
    W = W.merge(c[["RUN", "IMPLEMENTATION_PAIR_INDEX", "PRED_GLOBAL_MEAN"]], on=["RUN", "IMPLEMENTATION_PAIR_INDEX"])
    rng = np.random.default_rng(20261101); diffs = []; pts = []
    for r in runs:
        d = W[W.RUN == r]; w = dc.two_way_weights(d.DRUG_PARENT_ROW, d.PATHWAY_CELL_ROW, 2000, rng)
        da = np.sqrt((w * (d.Y_PRED.to_numpy() - d.Y_TRUE.to_numpy()) ** 2).sum(1) / w.sum(1))
        db = np.sqrt((w * (d.PRED_GLOBAL_MEAN.to_numpy() - d.Y_TRUE.to_numpy()) ** 2).sum(1) / w.sum(1))
        if r.startswith("STRICT"):
            diffs.append(da - db); pts.append(np.sqrt(np.mean((d.Y_PRED - d.Y_TRUE) ** 2)) - np.sqrt(np.mean((d.PRED_GLOBAL_MEAN - d.Y_TRUE) ** 2)))
    lo, hi = np.percentile(np.mean(diffs, axis=0), [2.5, 97.5])
    assert round(np.mean(pts), 3) == -0.234 and round(lo, 3) == -0.627 and round(hi, 3) == 0.179
