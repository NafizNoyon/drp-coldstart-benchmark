# ==================================================================================================
# NAFIZ | CTRP-C0b | IDENTITY MAPPING ONLY (no response values are read)
# Input : /kaggle/working/NAFIZ_CTRP/raw (from C0a) + nafiz-* datasets (23A pairs, 18B cell index,
#         11_STRICT drugs) + DepMap Public 26Q1 (Model.csv)
# Output: /kaggle/working/NAFIZ_CTRP/C0/  + NAFIZ_CTRP_C0.zip
#   CTRP_C0_DRUGS.csv  CTRP_C0_CELLS.csv  CTRP_C0_PAIRS.parquet (ids + flags only)  CTRP_C0_REPORT.json
# Label rule: only finiteness of the response columns is checked (cohort definition). Values untouched.
# ==================================================================================================
import os, re, sys, json, hashlib, zipfile, subprocess, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
try:
    from rdkit import Chem, RDLogger
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

ROOT, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
RAW = ROOT / "NAFIZ_CTRP" / "raw"
OUT = ROOT / "NAFIZ_CTRP" / "C0"; OUT.mkdir(parents=True, exist_ok=True)
gates = {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def find_one(name, base=INPUT):
    hits = sorted(base.rglob(name))
    assert hits, f"{name} not found under {base}"
    assert len({sha256_file(h) for h in hits}) == 1, f"{name}: more than one distinct copy"
    return hits[0]

# --------------------------------------------------------------------------------------------------
# 1. CTRP files (identity columns only)
# --------------------------------------------------------------------------------------------------
print("[1] CTRP FILES")
F_RESP = next(p for p in RAW.rglob("CTRPv2.csv") if "DIPK" not in str(p))
F_SMI, F_CELL = find_one("drug_smiles.csv", RAW), find_one("cell_line_names.csv", RAW)
LABELS = ["AUC_curvecurator", "IC50_curvecurator", "EC50_curvecurator", "area_under_curve"]
ID_COLS = ["cellosaurus_id", "cell_line_name", "pubchem_id", "drug_name"]
resp = pd.read_csv(F_RESP, usecols=ID_COLS + LABELS, low_memory=False)
# finiteness only; the numeric values are dropped immediately after this block
fin = {c: np.isfinite(pd.to_numeric(resp[c], errors="coerce").to_numpy(np.float64)) for c in LABELS}
resp = resp[ID_COLS].copy()
for c in LABELS: resp["HAS_" + c] = fin[c]
del fin
resp["cellosaurus_id"] = resp.cellosaurus_id.astype(str).str.strip()
resp["pubchem_id"] = resp.pubchem_id.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
print(f"    rows {len(resp):,} | cells {resp.cellosaurus_id.nunique()} | drugs(pubchem_id) {resp.pubchem_id.nunique()}")
print("    finite share:", {c: round(float(resp['HAS_' + c].mean()), 4) for c in LABELS})
dup = resp.groupby(["cellosaurus_id", "pubchem_id"]).size()
print(f"    unique (cell, drug) {len(dup):,} | pairs with >1 row {int((dup > 1).sum()):,} (max {int(dup.max())})")

# --------------------------------------------------------------------------------------------------
# 2. DRUG standardisation: parent InChIKey + Bemis-Murcko scaffold
# --------------------------------------------------------------------------------------------------
print("\n[2] DRUG STANDARDISATION")
smi = pd.read_csv(F_SMI)
smi["pubchem_id"] = smi.pubchem_id.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
lfc, unc = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
def parent(s):
    try:
        m = Chem.MolFromSmiles(str(s))
        if m is None: return None, None, None
        m = unc.uncharge(lfc.choose(rdMolStandardize.Cleanup(m)))
        Chem.SanitizeMol(m)
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        return Chem.MolToInchiKey(m), Chem.MolToSmiles(m), sc
    except Exception:
        return None, None, None
P = smi.canonical_smiles.map(parent)
smi["PARENT_INCHIKEY"] = [p[0] for p in P]; smi["PARENT_SMILES"] = [p[1] for p in P]; smi["SCAFFOLD"] = [p[2] for p in P]
smi = smi.dropna(subset=["PARENT_INCHIKEY"]).drop_duplicates("pubchem_id")
smi.loc[smi.SCAFFOLD.eq(""), "SCAFFOLD"] = "ACYCLIC:" + smi.PARENT_INCHIKEY   # acyclic drug = own group
print(f"    smiles rows {len(pd.read_csv(F_SMI))} | standardised {len(smi)} | parents {smi.PARENT_INCHIKEY.nunique()} "
      f"| scaffolds {smi.SCAFFOLD.nunique()}")

# overlap with our 215 GDSC2 drugs (full key and connectivity block)
PAIRS = find_one("23A_CANONICAL_SOURCE_PAIR_INTERFACE.parquet")
src = pd.read_parquet(PAIRS, columns=["STRICT_PARENT_INCHIKEY", "CANONICAL_CELL_ID", "PATHWAY_CELL_ROW"])
g_keys = set(src.STRICT_PARENT_INCHIKEY.astype(str).str.upper())
g_blk = {k.split("-")[0] for k in g_keys}
smi["IN_GDSC2_FULLKEY"] = smi.PARENT_INCHIKEY.isin(g_keys)
smi["IN_GDSC2_SKELETON"] = smi.PARENT_INCHIKEY.str.split("-").str[0].isin(g_blk)
gates["GDSC2_215_DRUGS"] = len(g_keys) == 215
print(f"    GDSC2 drugs {len(g_keys)} | CTRP parents also in GDSC2: full key {int(smi.IN_GDSC2_FULLKEY.sum())}, "
      f"skeleton {int(smi.IN_GDSC2_SKELETON.sum())}")

# --------------------------------------------------------------------------------------------------
# 3. CELL mapping: CTRP cellosaurus_id -> our 713 frozen cells (PATHWAY_CELL_INDEX)
# --------------------------------------------------------------------------------------------------
print("\n[3] CELL MAPPING")
cells = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_CELL_INDEX.csv")).sort_values("PATHWAY_CELL_INDEX").reset_index(drop=True)
print("    18B cell index columns:", list(cells.columns))
gates["CELLS_713"] = len(cells) == 713
cvcl_col = next((c for c in cells.columns if cells[c].astype(str).str.match(r"^CVCL_").mean() > 0.5), None)
if cvcl_col is not None:
    cells["CVCL"] = cells[cvcl_col].astype(str); how = f"18B column {cvcl_col}"
else:
    mdl = pd.read_csv(find_one("Model.csv"), low_memory=False)
    ids = cells.CANONICAL_CELL_ID.astype(str)
    best = max([c for c in mdl.columns if mdl[c].dtype == object], key=lambda c: ids.isin(set(mdl[c].astype(str))).sum())
    m = mdl.dropna(subset=["RRID"]).drop_duplicates(best).set_index(best).RRID.astype(str)
    cells["CVCL"] = ids.map(m); how = f"DepMap Model.csv {best} -> RRID"
    print(f"    CANONICAL_CELL_ID example {ids.iloc[0]} | matched via Model.csv column '{best}'")
n_cv = int(cells.CVCL.notna().sum())
dupcv = cells.CVCL.dropna().duplicated().sum()
print(f"    CVCL source: {how} | 713 cells with CVCL {n_cv} | duplicated CVCL {int(dupcv)}")
gates["CVCL_UNIQUE"] = dupcv == 0
cv2row = cells.dropna(subset=["CVCL"]).set_index("CVCL").PATHWAY_CELL_INDEX.astype(int).to_dict()

ctrp_cells = pd.DataFrame({"cellosaurus_id": sorted(resp.cellosaurus_id.unique())})
ctrp_cells["PATHWAY_CELL_ROW"] = ctrp_cells.cellosaurus_id.map(cv2row)
ctrp_cells["IN_OUR_713"] = ctrp_cells.PATHWAY_CELL_ROW.notna()
gdsc_cells_used = set(src.PATHWAY_CELL_ROW.astype(int))
ctrp_cells["IN_GDSC2_PAIRS"] = ctrp_cells.PATHWAY_CELL_ROW.isin(gdsc_cells_used)
print(f"    CTRP cells {len(ctrp_cells)} | mapped to our 713 {int(ctrp_cells.IN_OUR_713.sum())} "
      f"| of which used in GDSC2 pairs {int(ctrp_cells.IN_GDSC2_PAIRS.sum())}")

# --------------------------------------------------------------------------------------------------
# 4. COHORT: one row per (parent drug, mapped cell) with finite primary label
# --------------------------------------------------------------------------------------------------
print("\n[4] COHORT (ids + flags only)")
d = resp.merge(smi[["pubchem_id", "PARENT_INCHIKEY", "SCAFFOLD"]], on="pubchem_id", how="inner")
d = d.merge(ctrp_cells[["cellosaurus_id", "PATHWAY_CELL_ROW"]], on="cellosaurus_id", how="left")
steps = {"rows_with_smiles": len(d)}
d = d[d.PATHWAY_CELL_ROW.notna()]; steps["rows_cell_in_713"] = len(d)
d = d[d.HAS_AUC_curvecurator]; steps["rows_finite_AUC"] = len(d)
agg = {"HAS_IC50_curvecurator": "max", "HAS_area_under_curve": "max", "pubchem_id": "nunique", "cellosaurus_id": "size"}
pairs = (d.groupby(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"], as_index=False)
          .agg(SCAFFOLD=("SCAFFOLD", "first"), N_ROWS=("cellosaurus_id", "size"), N_PUBCHEM=("pubchem_id", "nunique"),
               ANY_IC50=("HAS_IC50_curvecurator", "max"), ANY_CTRP_AUC=("HAS_area_under_curve", "max")))
pairs["PATHWAY_CELL_ROW"] = pairs.PATHWAY_CELL_ROW.astype(int)
pairs = pairs.sort_values(["PARENT_INCHIKEY", "PATHWAY_CELL_ROW"], kind="mergesort").reset_index(drop=True)
pairs.insert(0, "CTRP_PAIR_INDEX", np.arange(len(pairs)))
pairs["DRUG_IN_GDSC2"] = pairs.PARENT_INCHIKEY.isin(g_keys)
steps["unique_pairs"] = len(pairs)
for k, v in steps.items(): print(f"    {k:<18} {v:,}")
nd, nc = pairs.PARENT_INCHIKEY.nunique(), pairs.PATHWAY_CELL_ROW.nunique()
print(f"    drugs {nd} | scaffolds {pairs.SCAFFOLD.nunique()} | cells {nc} | density {len(pairs)/(nd*nc):.3f}")
print(f"    pairs averaged over >1 row {int((pairs.N_ROWS > 1).sum()):,} | pairs with finite IC50 {int(pairs.ANY_IC50.sum()):,}")
pdc = pairs.groupby("PARENT_INCHIKEY").size(); pcd = pairs.groupby("PATHWAY_CELL_ROW").size()
print(f"    cells per drug: median {int(pdc.median())} min {int(pdc.min())} | drugs per cell: median {int(pcd.median())} min {int(pcd.min())}")
print(f"    drugs not in GDSC2 {int((~pairs.drop_duplicates('PARENT_INCHIKEY').DRUG_IN_GDSC2).sum())}")

gates["NO_LABEL_VALUES_SAVED"] = not any(c in pairs.columns for c in LABELS)
gates["ENOUGH_DRUGS_FOR_96_TEST"] = nd >= 300
gates["ENOUGH_CELLS"] = nc >= 300

# --------------------------------------------------------------------------------------------------
# 5. SAVE
# --------------------------------------------------------------------------------------------------
drugs_out = (smi.merge(pairs.groupby("PARENT_INCHIKEY").size().rename("N_PAIRS"), left_on="PARENT_INCHIKEY",
                       right_index=True, how="left"))
drugs_out.to_csv(OUT / "CTRP_C0_DRUGS.csv", index=False)
ctrp_cells.to_csv(OUT / "CTRP_C0_CELLS.csv", index=False)
pairs.to_parquet(OUT / "CTRP_C0_PAIRS.parquet", index=False)
rep = dict(stage="CTRP-C0b", resp_file=str(F_RESP), resp_sha256=sha256_file(F_RESP),
           pairs_23A_sha256=sha256_file(PAIRS), cvcl_source=how, primary_label="AUC_curvecurator",
           secondary_label="ln(IC50_curvecurator)", steps=steps, n_drugs=int(nd), n_cells=int(nc),
           n_scaffolds=int(pairs.SCAFFOLD.nunique()), n_pairs=int(len(pairs)),
           pairs_sha256=sha256_file(OUT / "CTRP_C0_PAIRS.parquet"), gates={k: bool(v) for k, v in gates.items()})
(OUT / "CTRP_C0_REPORT.json").write_text(json.dumps(rep, indent=2))
with zipfile.ZipFile(ROOT / "NAFIZ_CTRP_C0.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()): z.write(p, p.relative_to(ROOT))
print("\n[5] GATES"); [print(f"    {'PASS' if v else 'FAIL'}  {k}") for k, v in gates.items()]
print(f"    ALL PASS: {all(gates.values())} | saved {ROOT/'NAFIZ_CTRP_C0.zip'}")
