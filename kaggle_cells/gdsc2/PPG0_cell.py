# ==================================================================================================
# NAFIZ — PPG_DRN-0
# (A) PROTOCOL AMENDMENT RECORD: MATCHED TRAINING BUDGET (declared BEFORE any PPG_DRN training)
# (B) FROZEN INPUT DISCOVERY + READINESS AUDIT FOR THE PROPOSED MODEL
#
# GPU      : OFF
# INTERNET : OFF
# ATTACH   : nafiz-step23d1-gcnpath-full-resume        (STEP23A pair interface, STEP18B, STEP23C4)
#            nafiz-step20a5c2a-resume-checkpoint       (STEP11 parent structures / SMILES)
#            nafiz-step16-final-biological-prior-checkpoints (STEP16E2B drug->gene->pathway prior)
#
# NO training, NO model, NO LN_IC50 values loaded, NO split change, NO TEST access.
# ==================================================================================================

import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

print("=" * 100)
print("NAFIZ — PPG_DRN-0 | AMENDMENT RECORD + FROZEN INPUT READINESS")
print("=" * 100)

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/NAFIZ_PPG_DRN/PPG0")
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_SPLIT_SHA = "a64c591c196775c405ef23dfaf6cac139e77dd3643bd3dec3c4a70369ff1aca3"
STEP22A_CONTRACT_SHA = "39bf503cc5f9c9d3ed9d4abcf49d64cc44de355ba7490913a1bfdae6b9e22f17"
PAIR_INDEX_COL = "IMPLEMENTATION_PAIR_INDEX"
SPLIT_COLS = ([f"SCAFFOLD_DRUG_BLIND_R{r}" for r in range(1, 6)]
              + [f"CELL_BLIND_R{r}" for r in range(1, 6)]
              + [f"STRICT_DOUBLE_BLIND_R{r}" for r in range(1, 6)])
RUNS = {"STRICT_DOUBLE_BLIND_R1": 5101, "STRICT_DOUBLE_BLIND_R2": 5102, "STRICT_DOUBLE_BLIND_R3": 5103,
        "SCAFFOLD_DRUG_BLIND_R1": 5101, "CELL_BLIND_R1": 5101}
EXPECTED_COUNTS = {"STRICT_DOUBLE_BLIND_R1": (86464, 1345, 1357, 45940),
                   "STRICT_DOUBLE_BLIND_R2": (86474, 1351, 1344, 45937),
                   "STRICT_DOUBLE_BLIND_R3": (86464, 1350, 1374, 45918),
                   "SCAFFOLD_DRUG_BLIND_R1": (108085, 13511, 13510, 0),
                   "CELL_BLIND_R1": (108085, 13511, 13510, 0)}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

gates, notes = {}, {}

# --------------------------------------------------------------------------------------------------
# A. PROTOCOL AMENDMENT (written before any PPG_DRN code, training or result exists)
# --------------------------------------------------------------------------------------------------
print("\n[A] PROTOCOL AMENDMENT — PPG_DRN MATCHED TRAINING BUDGET")
amend_path = OUT / "PPG_DRN_PROTOCOL_AMENDMENT_01.json"
amendment = {
    "amendment_id": "PPG_DRN_AMENDMENT_01_MATCHED_BUDGET",
    "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "amends_contract": "STEP22A", "amends_contract_sha256": STEP22A_CONTRACT_SHA,
    "declared_before_any_ppg_drn_training": True,
    "ppg_drn_results_seen_before_decision": False,
    "test_labels_consulted": False,
    "reason": ("Fair comparison. The three deep baselines were trained under the resource-constrained "
               "budget (amendment 8467d49b...). Giving the proposed model a larger budget and a "
               "hyperparameter search would confound architecture with training effort."),
    "primary_training_budget": {
        "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 1e-5, "batch_size": 256,
        "max_epochs": 30, "early_stopping_patience": 6, "gradient_clip_norm": 5.0,
        "checkpoint_selection": "validation RMSE only", "test_evaluation": "once, after checkpoint lock",
        "hyperparameter_search": False, "loss": "MSE",
    },
    "architecture": "unchanged from STEP22A model_spec (hidden 128, drug GIN/GINE 4 layers, mean+max pooling, "
                    "per-pathway projection 64, drug-conditioned gated pathway attention with soft "
                    "drug->target->pathway prior bias, fusion MLP [256,128], dropout 0.20, "
                    "training-time modality dropout as specified)",
    "runs_and_seeds": RUNS,
    "matches_baseline_runs": "Strict R1-R3, Scaffold R1, Cell R1 (same 5 frozen runs as all deep baselines)",
    "secondary_sensitivity_optional": ("STEP22A budget (AdamW 1e-3, 200 epochs, patience 20, 4-config "
                                       "validation search) on Strict R1-R3 ONLY if GPU quota allows. "
                                       "Reported as sensitivity, never used to choose primary results."),
    "unchanged_from_STEP22A": ["E07 six ablations", "E08 missing-modality tests", "E09 ChEMBL33 external",
                               "E10 explanation faithfulness and stability", "E11 CI + paired statistics"],
}
payload = json.dumps(amendment, sort_keys=True, separators=(",", ":")).encode()
amendment["amendment_sha256"] = hashlib.sha256(payload).hexdigest()
if amend_path.exists():
    old = json.loads(amend_path.read_text())
    print("    Existing amendment kept (never overwritten). SHA:", old.get("amendment_sha256"))
    amendment = old
else:
    amend_path.write_text(json.dumps(amendment, indent=2, sort_keys=True), encoding="utf-8")
    print("    Written:", amend_path.name)
print("    Amendment SHA256:", amendment["amendment_sha256"])
print("    Budget: Adam 1e-4 | wd 1e-5 | batch 256 | max 30 | patience 6 | clip 5 | no search")

# --------------------------------------------------------------------------------------------------
# B1. FILE DISCOVERY (exactly one distinct file content per name)
# --------------------------------------------------------------------------------------------------
print("\n[B1] FROZEN FILE DISCOVERY")
WANT = {
    "PAIRS": "23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet",
    "DRUG_INDEX": "23A_SOURCE_DRUG_INDEX.csv",
    "CELL_INDEX": "18B_PRIMARY_PATHWAY_CELL_INDEX.csv",
    "PATHWAY_INDEX": "18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv",
    "EXPR": "18B_PRIMARY_PATHWAY_EXPRESSION_MEAN_FLOAT32.npz",
    "DAMAGING": "18B_PRIMARY_PATHWAY_DAMAGING_FRACTION_FLOAT32.npz",
    "CNV": "18B_PRIMARY_PATHWAY_CNV_FINITE_MEAN_FLOAT32.npz",
    "CNV_MASKS": "18B_PRIMARY_PATHWAY_CNV_COVERAGE_MASKS.npz",
    "STEP11_DRUGS": "11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv",
    "PRIOR_DIRECT": "16E2B_DIRECT_GRAPH_PARENT_GENE_PATHWAY.parquet",
}
P, found_rows = {}, []
for key, name in WANT.items():
    hits = sorted(INPUT.rglob(name))
    shas = {}
    for h in hits:
        shas.setdefault(sha256_file(h), []).append(h)
    status = "MISSING" if not hits else ("OK" if len(shas) == 1 else "CONFLICTING_COPIES")
    if status == "OK":
        P[key] = hits[0]
    found_rows.append(dict(KEY=key, FILE=name, N_COPIES=len(hits), N_DISTINCT=len(shas), STATUS=status,
                           SHA256=(next(iter(shas)) if len(shas) == 1 else ""), PATH=str(hits[0]) if hits else ""))
    gates[f"FILE_{key}"] = status == "OK"
    print(f"    {status:<18} {key:<13} copies={len(hits)} distinct={len(shas)} | {hits[0] if hits else name}")
found_df = pd.DataFrame(found_rows)
found_df.to_csv(OUT / "PPG0_FILE_DISCOVERY.csv", index=False)
missing_keys = [k for k in WANT if k not in P]
if missing_keys:
    print("\n    MISSING/CONFLICTING:", missing_keys, "-> attach the dataset(s) listed in the header and rerun.")

# --------------------------------------------------------------------------------------------------
# B2. PAIR INTERFACE + EXACT FROZEN SPLIT SHA (split columns only; LN_IC50 NOT loaded)
# --------------------------------------------------------------------------------------------------
if "PAIRS" in P:
    print("\n[B2] PAIR INTERFACE + FROZEN SPLIT SHA (no response values read)")
    schema = pq.read_schema(P["PAIRS"]).names
    cols = [PAIR_INDEX_COL, "DRUG_PARENT_ROW", "PATHWAY_CELL_ROW", "STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", *SPLIT_COLS]
    pairs = pd.read_parquet(P["PAIRS"], columns=cols)
    gates["PAIRS_135106"] = len(pairs) == 135106
    gates["PAIR_INDEX_UNIQUE"] = bool(pairs[PAIR_INDEX_COL].is_unique)
    gates["LN_IC50_PRESENT_NOT_LOADED"] = "LN_IC50" in schema
    split_df = pairs[[PAIR_INDEX_COL, *SPLIT_COLS]].sort_values(PAIR_INDEX_COL, kind="mergesort").reset_index(drop=True)
    split_sha = hashlib.sha256(split_df.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    gates["FROZEN_SPLIT_SHA_EXACT"] = split_sha == EXPECTED_SPLIT_SHA
    print("    Rows:", len(pairs), "| split SHA:", split_sha, "| match:", gates["FROZEN_SPLIT_SHA_EXACT"])
    for run, exp in EXPECTED_COUNTS.items():
        vc = pairs[run].value_counts()
        obs = tuple(int(vc.get(k, 0)) for k in ("TRAIN", "VALIDATION", "TEST", "UNUSED"))
        tr = pairs[run] == "TRAIN"
        ho = pairs[run].isin(["VALIDATION", "TEST"])
        d_ov = len(set(pairs.loc[tr, "DRUG_PARENT_ROW"]) & set(pairs.loc[ho, "DRUG_PARENT_ROW"]))
        c_ov = len(set(pairs.loc[tr, "PATHWAY_CELL_ROW"]) & set(pairs.loc[ho, "PATHWAY_CELL_ROW"]))
        gates[f"{run}_COUNTS"] = obs == exp
        if run.startswith("STRICT"):
            gates[f"{run}_ZERO_DRUG_AND_CELL_OVERLAP"] = d_ov == 0 and c_ov == 0
        elif run.startswith("SCAFFOLD"):
            gates[f"{run}_ZERO_DRUG_OVERLAP"] = d_ov == 0
        else:
            gates[f"{run}_ZERO_CELL_OVERLAP"] = c_ov == 0
        print(f"    {run:<24} {obs} | train/held-out drug overlap={d_ov} cell overlap={c_ov}")

# --------------------------------------------------------------------------------------------------
# B3. ENTITY INDICES + STEP18B FIVE INPUT CHANNELS
# --------------------------------------------------------------------------------------------------
def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

if all(k in P for k in ("DRUG_INDEX", "CELL_INDEX", "EXPR", "DAMAGING", "CNV", "CNV_MASKS")):
    print("\n[B3] ENTITY INDICES + STEP18B CHANNELS")
    drugs = pd.read_csv(P["DRUG_INDEX"]).sort_values("DRUG_PARENT_ROW").reset_index(drop=True)
    cells = pd.read_csv(P["CELL_INDEX"]).sort_values("PATHWAY_CELL_INDEX").reset_index(drop=True)
    gates["DRUGS_215_ORDERED"] = len(drugs) == 215 and np.array_equal(drugs.DRUG_PARENT_ROW.values, np.arange(215))
    gates["CELLS_713_ORDERED"] = len(cells) == 713 and np.array_equal(cells.PATHWAY_CELL_INDEX.values, np.arange(713))
    if "PAIRS" in P:
        gates["PAIR_DRUG_KEYS_ALIGN"] = bool(np.array_equal(
            drugs.STRICT_PARENT_INCHIKEY.astype(str).values[pairs.DRUG_PARENT_ROW.values],
            pairs.STRICT_PARENT_INCHIKEY.astype(str).values))
        gates["PAIR_CELL_KEYS_ALIGN"] = bool(np.array_equal(
            cells.CANONICAL_CELL_ID.astype(str).values[pairs.PATHWAY_CELL_ROW.values],
            pairs.CANONICAL_CELL_ID.astype(str).values))
    chan = {}
    for key in ("EXPR", "DAMAGING", "CNV", "CNV_MASKS"):
        z = load_npz(P[key])
        print(f"    {key}: " + " | ".join(f"{k} {v.shape} {v.dtype} nan={int(np.isnan(v).sum()) if v.dtype.kind=='f' else 0}"
                                       for k, v in z.items()))
        chan[key] = z
    def one(z):
        return z["values"] if "values" in z else (next(iter(z.values())) if len(z) == 1 else None)
    expr, dmg, cnv = one(chan["EXPR"]), one(chan["DAMAGING"]), one(chan["CNV"])
    for nm, a in (("EXPR", expr), ("DAMAGING", dmg), ("CNV", cnv)):
        gates[f"{nm}_SHAPE_713x2123"] = a is not None and a.shape == (713, 2123)
    gates["EXPR_FINITE"] = expr is not None and bool(np.isfinite(expr).all())
    gates["DAMAGING_FINITE_IN_0_1"] = dmg is not None and bool(np.isfinite(dmg).all()) and float(dmg.min()) >= 0 and float(dmg.max()) <= 1
    if cnv is not None:
        obs_cells = int(np.isfinite(cnv).any(axis=1).sum())
        notes["cnv_observed_cells"] = obs_cells
        notes["cnv_missing_values"] = int((~np.isfinite(cnv)).sum())
        gates["CNV_OBSERVED_CELLS_508"] = obs_cells == 508
        print(f"    CNV observed cells: {obs_cells} | missing values: {notes['cnv_missing_values']}")
    notes["cnv_mask_keys"] = {k: list(v.shape) for k, v in chan["CNV_MASKS"].items()}
    gates["CNV_MASK_ARRAYS_PRESENT"] = len(chan["CNV_MASKS"]) >= 1

# --------------------------------------------------------------------------------------------------
# B4. STEP11 PARENT STRUCTURES (for molecular graph with bond features)
# --------------------------------------------------------------------------------------------------
if "STEP11_DRUGS" in P and "DRUG_INDEX" in P:
    print("\n[B4] STEP11 PARENT STRUCTURES")
    s11 = pd.read_csv(P["STEP11_DRUGS"])
    pcols = [c for c in s11.columns if "parent" in c.lower() and "inchikey" in c.lower()]
    smiles_priority = ["pubchem_parent_smiles_isomeric", "step10_parent_smiles", "representative_parent_smiles",
                       "representative_parent_smiles_isomeric", "frozen_parent_smiles"]
    pcol = "frozen_parent_inchikey" if "frozen_parent_inchikey" in s11.columns else (pcols[0] if pcols else None)
    print("    Rows:", len(s11), "| parent column:", pcol)
    print("    SMILES-like columns:", [c for c in s11.columns if "smiles" in c.lower()])
    if pcol:
        s11["_P"] = s11[pcol].astype(str).str.strip().str.upper()
        need = set(drugs.STRICT_PARENT_INCHIKEY.astype(str).str.upper())
        gates["STEP11_COVERS_215_PARENTS"] = need <= set(s11["_P"])
        smi_col = next((c for c in smiles_priority if c in s11.columns and
                        s11.loc[s11["_P"].isin(need), c].notna().all()), None)
        notes["smiles_column"] = smi_col
        gates["FULL_COVERAGE_PARENT_SMILES"] = smi_col is not None
        print("    Covers all 215 parents:", gates["STEP11_COVERS_215_PARENTS"], "| SMILES column:", smi_col)
        if smi_col:
            per_parent = s11[s11["_P"].isin(need)].groupby("_P")[smi_col].nunique()
            notes["parents_with_multiple_smiles"] = int((per_parent > 1).sum())
            print("    Parents with >1 distinct SMILES (multiple GDSC IDs):", notes["parents_with_multiple_smiles"])
    try:
        import rdkit
        from rdkit import Chem
        notes["rdkit_version"] = rdkit.__version__
        gates["RDKIT_AVAILABLE"] = True
        if notes.get("smiles_column"):
            sub = s11[s11["_P"].isin(need)].drop_duplicates("_P")
            ok = sum(Chem.MolFromSmiles(x) is not None for x in sub[notes["smiles_column"]])
            gates["ALL_215_SMILES_PARSE"] = ok == 215
            print("    RDKit", rdkit.__version__, "| parsed:", ok, "/ 215")
    except Exception as e:
        gates["RDKIT_AVAILABLE"] = False
        print("    RDKit NOT available:", type(e).__name__, "(will be restored in PPG_DRN-1 with Internet ON)")

# --------------------------------------------------------------------------------------------------
# B5. STEP16E2B DIRECT DRUG -> GENE -> PATHWAY PRIOR (coverage on the 2,123-pathway universe)
# --------------------------------------------------------------------------------------------------
if "PRIOR_DIRECT" in P and "PATHWAY_INDEX" in P and "DRUG_INDEX" in P:
    print("\n[B5] STEP16E2B DIRECT PRIOR")
    prior = pd.read_parquet(P["PRIOR_DIRECT"])
    pidx = pd.read_csv(P["PATHWAY_INDEX"])
    print("    Prior rows:", len(prior), "| columns:", list(prior.columns))
    print("    Pathway index rows:", len(pidx), "| columns:", list(pidx.columns))
    p_par = [c for c in prior.columns if "inchikey" in c.lower() and "parent" in c.lower()] or \
            [c for c in prior.columns if "inchikey" in c.lower()]
    p_pw = [c for c in prior.columns if ("reactome" in c.lower() or "pathway" in c.lower()) and
            ("id" in c.lower() or "stid" in c.lower())]
    i_pw = [c for c in pidx.columns if ("reactome" in c.lower() or "pathway" in c.lower()) and
            ("id" in c.lower() or "stid" in c.lower()) and "index" not in c.lower()]
    print("    Detected prior parent col:", p_par, "| prior pathway col:", p_pw, "| index pathway col:", i_pw)
    if len(p_par) >= 1 and len(p_pw) >= 1 and len(i_pw) >= 1:
        universe = set(pidx[i_pw[0]].astype(str))
        gates["PATHWAY_INDEX_2123"] = len(universe) == 2123
        pr = prior[[p_par[0], p_pw[0]]].astype(str).drop_duplicates()
        pr.columns = ["P", "PW"]
        pr["P"] = pr["P"].str.upper()
        pr_in = pr[pr.PW.isin(universe)]
        need = set(drugs.STRICT_PARENT_INCHIKEY.astype(str).str.upper())
        covered = set(pr_in.P) & need
        per_drug = pr_in[pr_in.P.isin(need)].groupby("P").size()
        notes["prior_drugs_with_any_pathway"] = len(covered)
        notes["prior_drugs_without_prior"] = 215 - len(covered)
        notes["prior_edges_in_universe"] = int(len(pr_in[pr_in.P.isin(need)]))
        notes["prior_pathways_per_drug_median"] = float(per_drug.median()) if len(per_drug) else 0.0
        notes["prior_pathway_ids_outside_universe"] = int((~pr.PW.isin(universe)).sum())
        gates["PRIOR_JOIN_RESOLVED"] = True
        print(f"    Drugs with >=1 prior pathway in universe: {len(covered)} / 215 "
              f"(without prior: {215-len(covered)} -> availability mask = 0, drug kept)")
        print(f"    Drug-pathway prior edges: {notes['prior_edges_in_universe']} | median pathways per covered drug: "
              f"{notes['prior_pathways_per_drug_median']}")
        print(f"    Prior pathway rows outside the 2,123 universe (ignored): {notes['prior_pathway_ids_outside_universe']}")
    else:
        gates["PRIOR_JOIN_RESOLVED"] = False
        print("    Column auto-detection ambiguous -> send this output, I will pin the exact columns.")
        print(prior.head(3).to_string())
        print(pidx.head(3).to_string())

# --------------------------------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------------------------------
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
report = dict(stage="PPG_DRN-0", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              amendment_sha256=amendment["amendment_sha256"], files=found_df.to_dict(orient="records"),
              gates=gates, failed=failed, notes=notes,
              ln_ic50_loaded=False, test_accessed=False, training=False, split_modified=False)
(OUT / "PPG0_READINESS_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print("\n" + "=" * 100)
print("OUTPUT:", OUT)
print("LN_IC50 LOADED: FALSE | TEST ACCESSED: FALSE | TRAINING: FALSE | SPLITS MODIFIED: FALSE")
print("STATUS:", "PPG_DRN_0_PASS" if not failed else "PPG_DRN_0_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: PPG_DRN-1 (model code + synthetic forward/backward test)")
print("=" * 100)
