# ==================================================================================================
# NAFIZ | CTRP-C1 | LOCKED PROTOCOL + FROZEN STRICT DOUBLE-BLIND SPLITS (label-free)
# Input : /kaggle/working/NAFIZ_CTRP/C0/CTRP_C0_PAIRS.parquet (ids + flags only, from C0b)
# Output: /kaggle/working/NAFIZ_CTRP/C1/ CTRP_C1_PROTOCOL.json (+sha256) | CTRP_C1_SPLITS.parquet
#         CTRP_C1_SPLIT_SUMMARY.csv | CTRP_C1_REPORT.json  -> NAFIZ_CTRP_C1.zip
# No response value is read in this cell. Protocol is written and hashed BEFORE any label is opened.
# ==================================================================================================
import json, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/kaggle/working"); C0 = ROOT / "NAFIZ_CTRP" / "C0"
OUT = ROOT / "NAFIZ_CTRP" / "C1"; OUT.mkdir(parents=True, exist_ok=True)
sha_b = lambda b: hashlib.sha256(b).hexdigest()
sha_f = lambda p: sha_b(Path(p).read_bytes())

rep0 = json.loads((C0 / "CTRP_C0_REPORT.json").read_text())
assert sha_f(C0 / "CTRP_C0_PAIRS.parquet") == rep0["pairs_sha256"], "C0 pairs changed"
pairs = pd.read_parquet(C0 / "CTRP_C0_PAIRS.parquet")
assert not any("curvecurator" in c or c == "area_under_curve" for c in pairs.columns), "label column present"

# --------------------------------------------------------------------------------------------------
# 1. PROTOCOL (fixed now; every later stage asserts this hash)
# --------------------------------------------------------------------------------------------------
P = dict(
    stage="CTRP-C1", purpose="External replication of the GDSC2 cold-start benchmark and empirical test of the "
                             "drug-count power law, classical models only",
    data=dict(source="DrEval CTRPv2 (Zenodo record 23159774, CC BY 4.0)", c0_pairs_sha256=rep0["pairs_sha256"],
              unit="(parent InChIKey, PATHWAY_CELL_ROW); replicate rows averaged"),
    labels=dict(primary="AUC_curvecurator", secondary="ln(IC50_curvecurator), finite pairs only, units as provided",
                sensitivity="area_under_curve (CTRP native)"),
    split=dict(design="strict double-blind: TRAIN = train drugs x train cells, VALIDATION = val drugs x val cells, "
                      "TEST = test drugs x test cells, mixed pairs UNUSED",
               drug_grouping="Bemis-Murcko scaffold (whole scaffold group in one partition)",
               eligibility="held-out drugs: >=200 measured cells; held-out cells: >=100 measured drugs "
                           "(measurement counts only, label-free); ineligible units always TRAIN",
               n_test_drugs=96, nested_test_drugs=[21, 48, 96], n_val_drugs=48, n_test_cells=72, n_val_cells=72,
               replicates=5, seeds=[20261102 + r for r in range(1, 6)]),
    features=dict(drug="Morgan r2 1024 bits, chirality (RDKit) from standardised parent SMILES",
                  cell="identical to GDSC2 E09-1: PCA48 each of expression z, damaging fraction, CNV z (fit on all 713 "
                       "cells, label-free, transductive) + CNV-profile flag + mean CNV coverage = 146",
                  scaler="StandardScaler fit on TRAIN pairs", dim=1170),
    models=dict(GLOBAL_MEAN="TRAIN label mean",
                RIDGE="alpha 0.1",
                XGB_FIXED="n_estimators 250, lr 0.05, max_depth 6, min_child_weight 1, subsample 0.8, "
                          "colsample_bytree 0.8, lambda 1, alpha 0, hist, seed 1001 (same as GDSC2)",
                XGB_TUNED="grid max_depth {4,6,8} x min_child_weight {1,10} x colsample_bytree {0.5,0.8}; lr 0.05, "
                          "subsample 0.8, up to 2000 trees, early stopping 50 on VALIDATION RMSE; "
                          "select by VALIDATION RMSE; refit not done (best iteration used)"),
    secondary_label_models=["GLOBAL_MEAN", "RIDGE", "XGB_FIXED"],
    test_rule="TEST labels read once, after all predictions are written and locked; no tuning on TEST",
    metrics=dict(primary="RMSE", others=["MAE", "PCC", "SCC", "within-drug SCC", "within-cell SCC", "drug-level SCC"]),
    inference=dict(bootstrap="two-way drug x cell multinomial weights, paired across models", B=2000, seed=20261101,
                   multiplicity="Holm over the 6 model pairs per replicate and label",
                   claim_rule="Holm p < 0.05 AND 95% CI excludes 0", MDE="2.80 x bootstrap SE",
                   effect_scale="also reported in units of TRAIN label SD"),
    power_law_test=dict(prediction="SE(n drugs) = SE(21) * sqrt(21/n)",
                        rule="consistent if observed SE at 48 and 96 drugs lies within +-25% of the prediction, "
                             "for the RIDGE vs XGB_FIXED RMSE difference, per replicate; reported for all pairs"),
)
pbytes = json.dumps(P, sort_keys=True, separators=(",", ":")).encode()
PH = sha_b(pbytes)
(OUT / "CTRP_C1_PROTOCOL.json").write_text(json.dumps(P, indent=2, sort_keys=True))
(OUT / "CTRP_C1_PROTOCOL.sha256").write_text(PH + "\n")
print(f"[1] PROTOCOL hashed: {PH}")

# --------------------------------------------------------------------------------------------------
# 2. ELIGIBILITY (measurement counts only)
# --------------------------------------------------------------------------------------------------
S = P["split"]
drug_n = pairs.groupby("PARENT_INCHIKEY").size(); cell_n = pairs.groupby("PATHWAY_CELL_ROW").size()
scaf = pairs.drop_duplicates("PARENT_INCHIKEY").set_index("PARENT_INCHIKEY").SCAFFOLD
groups = {s: sorted(d) for s, d in scaf.groupby(scaf).groups.items()}
elig_groups = sorted(s for s, ds in groups.items() if all(drug_n[d] >= 200 for d in ds))
elig_cells = sorted(int(c) for c in cell_n.index[cell_n >= 100])
print(f"[2] drugs {len(drug_n)} | eligible scaffold groups {len(elig_groups)} "
      f"({sum(len(groups[s]) for s in elig_groups)} drugs) | cells {len(cell_n)} | eligible cells {len(elig_cells)}")

def take(order, used, target):
    got = []
    for s in order:
        if s in used: continue
        if len(got) + len(groups[s]) <= target:
            got += groups[s]; used.add(s)
        if len(got) == target: return got
    raise RuntimeError(f"cannot reach exactly {target} drugs")

# --------------------------------------------------------------------------------------------------
# 3. SPLITS
# --------------------------------------------------------------------------------------------------
sp = pairs[["CTRP_PAIR_INDEX", "PARENT_INCHIKEY", "PATHWAY_CELL_ROW", "SCAFFOLD"]].copy()
rows, gates = [], {}
for r, seed in enumerate(S["seeds"], 1):
    rng = np.random.default_rng(seed)
    order = [elig_groups[i] for i in rng.permutation(len(elig_groups))]
    used = set()
    n21 = take(order, used, 21); n48 = n21 + take(order, used, 27); n96 = n48 + take(order, used, 48)
    val = take(order, used, S["n_val_drugs"])
    cperm = [elig_cells[i] for i in rng.permutation(len(elig_cells))]
    c_te, c_va = set(cperm[:S["n_test_cells"]]), set(cperm[S["n_test_cells"]:S["n_test_cells"] + S["n_val_cells"]])
    d_te, d_va = set(n96), set(val)
    dpart = np.where(sp.PARENT_INCHIKEY.isin(d_te), "T", np.where(sp.PARENT_INCHIKEY.isin(d_va), "V", "R"))
    cpart = np.where(sp.PATHWAY_CELL_ROW.isin(c_te), "T", np.where(sp.PATHWAY_CELL_ROW.isin(c_va), "V", "R"))
    lab = np.full(len(sp), "UNUSED", object)
    lab[(dpart == "R") & (cpart == "R")] = "TRAIN"
    lab[(dpart == "V") & (cpart == "V")] = "VALIDATION"
    lab[(dpart == "T") & (cpart == "T")] = "TEST"
    sp[f"STRICT_R{r}"] = lab
    nest = np.zeros(len(sp), np.int16)
    for k, ds in ((96, n96), (48, n48), (21, n21)):
        nest[(lab == "TEST") & sp.PARENT_INCHIKEY.isin(set(ds)).to_numpy()] = k
    sp[f"NEST_R{r}"] = nest          # 21 = in all subsets, 48 = in 48 and 96, 96 = only in 96
    # gates
    tr, va, te = (sp[lab == x] for x in ("TRAIN", "VALIDATION", "TEST"))
    sc_tr = set(tr.SCAFFOLD)
    g = {f"R{r}_NO_DRUG_OVERLAP": not (set(tr.PARENT_INCHIKEY) & (d_te | d_va)) and not (d_te & d_va),
         f"R{r}_NO_SCAFFOLD_OVERLAP": not (sc_tr & set(te.SCAFFOLD)) and not (sc_tr & set(va.SCAFFOLD))
                                      and not (set(va.SCAFFOLD) & set(te.SCAFFOLD)),
         f"R{r}_NO_CELL_OVERLAP": not (set(tr.PATHWAY_CELL_ROW) & (c_te | c_va)) and not (c_te & c_va),
         f"R{r}_TEST_96x72": te.PARENT_INCHIKEY.nunique() == 96 and te.PATHWAY_CELL_ROW.nunique() == 72,
         f"R{r}_NEST_21_48": len(set(n21)) == 21 and len(set(n48)) == 48,
         f"R{r}_EVERY_TEST_DRUG_>=10_PAIRS": int(te.groupby("PARENT_INCHIKEY").size().min()) >= 10}
    gates.update(g)
    pc = te.groupby("PARENT_INCHIKEY").size()
    rows.append(dict(REPLICATE=r, SEED=seed, TRAIN=len(tr), VALIDATION=len(va), TEST=len(te),
                     UNUSED=int((lab == "UNUSED").sum()), TRAIN_DRUGS=tr.PARENT_INCHIKEY.nunique(),
                     TRAIN_CELLS=tr.PATHWAY_CELL_ROW.nunique(), VAL_DRUGS=va.PARENT_INCHIKEY.nunique(),
                     VAL_CELLS=va.PATHWAY_CELL_ROW.nunique(), TEST_DRUGS=te.PARENT_INCHIKEY.nunique(),
                     TEST_CELLS=te.PATHWAY_CELL_ROW.nunique(), TEST_PAIRS_21=int((te.index.isin(te.index) & (sp.loc[te.index, f"NEST_R{r}"] == 21)).sum()),
                     TEST_PAIRS_48=int(sp.loc[te.index, f"NEST_R{r}"].isin([21, 48]).sum()),
                     TEST_PAIRS_PER_DRUG_MIN=int(pc.min()), TEST_PAIRS_PER_DRUG_MEDIAN=float(pc.median()),
                     TEST_DRUGS_IN_GDSC2=int(pairs.drop_duplicates("PARENT_INCHIKEY").set_index("PARENT_INCHIKEY")
                                             .DRUG_IN_GDSC2.reindex(list(d_te)).sum())))
summ = pd.DataFrame(rows)
print("\n[3] SPLIT SUMMARY"); print(summ.to_string(index=False))

# --------------------------------------------------------------------------------------------------
# 4. SAVE + HASH
# --------------------------------------------------------------------------------------------------
keep = ["CTRP_PAIR_INDEX"] + [f"STRICT_R{r}" for r in range(1, 6)] + [f"NEST_R{r}" for r in range(1, 6)]
sp_out = sp[keep].sort_values("CTRP_PAIR_INDEX", kind="mergesort").reset_index(drop=True)
SPLIT_SHA = sha_b(sp_out.to_csv(index=False, lineterminator="\n").encode())
sp_out.to_parquet(OUT / "CTRP_C1_SPLITS.parquet", index=False)
summ.to_csv(OUT / "CTRP_C1_SPLIT_SUMMARY.csv", index=False)
gates["PROTOCOL_WRITTEN_BEFORE_LABELS"] = True
rep = dict(stage="CTRP-C1", protocol_sha256=PH, split_sha256=SPLIT_SHA, c0_pairs_sha256=rep0["pairs_sha256"],
           gates={k: bool(v) for k, v in gates.items()})
(OUT / "CTRP_C1_REPORT.json").write_text(json.dumps(rep, indent=2))
with zipfile.ZipFile(ROOT / "NAFIZ_CTRP_C1.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()): z.write(p, p.relative_to(ROOT))
print("\n[4] GATES")
bad = [k for k, v in gates.items() if not v]
print(f"    {len(gates) - len(bad)}/{len(gates)} PASS" + (f" | FAIL: {bad}" if bad else ""))
print(f"    PROTOCOL SHA {PH}\n    SPLIT SHA    {SPLIT_SHA}\n    saved {ROOT / 'NAFIZ_CTRP_C1.zip'}")
