# ==================================================================================================
# NAFIZ — PPG_DRN-1
# PROPOSED MODEL: FROZEN MOLECULAR GRAPHS + DRUG->PATHWAY PRIOR + MODEL SOURCE + SYNTHETIC GPU TEST
#
# GPU      : ON  (T4)
# INTERNET : ON  (only to install RDKit if missing)
# ATTACH   : same 3 datasets as PPG_DRN-0
#
# NO response values (LN_IC50) loaded. NO training. NO optimizer step. NO split change.
# Synthetic tensors only for the forward/backward test.
# ==================================================================================================

import sys, subprocess, json, time, hashlib, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import rdkit
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
import torch

print("=" * 100)
print("NAFIZ — PPG_DRN-1 | GRAPHS + PRIOR + MODEL SOURCE + SYNTHETIC GPU TEST")
print("=" * 100)

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/NAFIZ_PPG_DRN")
OUT = ROOT / "PPG1"
OUT.mkdir(parents=True, exist_ok=True)
AMEND_SHA = "cb98a0e061551ccb9e3531d3fa2de2186553afcce3171ef762388bf73b56dec2"
N_DRUGS, N_CELLS, N_PW = 215, 713, 2123
gates, notes = {}, {}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def find_one(name):
    hits = sorted(INPUT.rglob(name))
    shas = {sha256_file(h) for h in hits}
    if len(shas) != 1:
        raise FileNotFoundError(f"{name}: copies={len(hits)} distinct={len(shas)}")
    return hits[0]

# --------------------------------------------------------------------------------------------------
# 0. ENVIRONMENT + AMENDMENT
# --------------------------------------------------------------------------------------------------
print("\n[0] ENVIRONMENT")
assert torch.cuda.is_available(), "Enable GPU (T4) in Settings."
DEV = torch.device("cuda:0")
notes.update(python=sys.version.split()[0], torch=torch.__version__, rdkit=rdkit.__version__,
             gpu=torch.cuda.get_device_name(0), n_gpu=torch.cuda.device_count())
print("    ", notes)
amend = ROOT / "PPG0" / "PPG_DRN_PROTOCOL_AMENDMENT_01.json"
if amend.exists():
    gates["AMENDMENT_01_SHA_EXACT"] = json.loads(amend.read_text())["amendment_sha256"] == AMEND_SHA
    print("    Amendment 01 present, SHA exact:", gates["AMENDMENT_01_SHA_EXACT"])
else:
    notes["amendment_note"] = "PPG0 folder not in this session; downloaded copy (SHA cb98a0e0...) is authoritative"
    print("    Amendment file not in this session (new session). Authoritative SHA:", AMEND_SHA)

# --------------------------------------------------------------------------------------------------
# 1. FROZEN DRUG ORDER + PARENT SMILES
# --------------------------------------------------------------------------------------------------
print("\n[1] FROZEN DRUG ORDER + PARENT STRUCTURES")
drugs = pd.read_csv(find_one("23A_SOURCE_DRUG_INDEX.csv")).sort_values("DRUG_PARENT_ROW").reset_index(drop=True)
assert len(drugs) == N_DRUGS and np.array_equal(drugs.DRUG_PARENT_ROW.values, np.arange(N_DRUGS))
keys = drugs.STRICT_PARENT_INCHIKEY.astype(str).str.strip().str.upper().values
s11 = pd.read_csv(find_one("11_STRICT_IDENTITY_GRAPH_READY_DRUGS.csv"))
s11["_P"] = s11["frozen_parent_inchikey"].astype(str).str.strip().str.upper()
SMI = "pubchem_parent_smiles_isomeric"
smi_map = s11.dropna(subset=[SMI]).groupby("_P")[SMI].agg(lambda s: sorted(set(s)))
assert all(k in smi_map.index and len(smi_map[k]) == 1 for k in keys), "parent SMILES not unique/complete"
smiles = [smi_map[k][0] for k in keys]
print("    215 parents in frozen DRUG_PARENT_ROW order, SMILES column:", SMI)

# --------------------------------------------------------------------------------------------------
# 2. MOLECULAR GRAPHS: 26-d atom features (same schema as deep baselines) + 12-d bond features
# --------------------------------------------------------------------------------------------------
print("\n[2] MOLECULAR GRAPHS")
CHI = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"]
HYB = ["UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP2D", "SP3D", "SP3D2", "OTHER"]
BT = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
ST = ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"]

def valence(atom, kind):
    try:
        vt = Chem.rdchem.ValenceType.IMPLICIT if kind == "implicit" else Chem.rdchem.ValenceType.EXPLICIT
        return atom.GetValence(vt)
    except Exception:
        return atom.GetImplicitValence() if kind == "implicit" else atom.GetExplicitValence()

def onehot(val, choices):
    v = [0.0] * len(choices)
    v[choices.index(val) if val in choices else len(choices) - 1] = 1.0
    return v

def atom_feat(a):
    return [a.GetAtomicNum() / 100, a.GetDegree() / 8, a.GetTotalDegree() / 8, a.GetFormalCharge() / 4,
            a.GetTotalNumHs() / 8, valence(a, "implicit") / 8, valence(a, "explicit") / 8, a.GetTotalValence() / 8,
            a.GetMass() / 250, float(a.GetIsAromatic()), float(a.IsInRing()), a.GetIsotope() / 250,
            a.GetNumRadicalElectrons() / 4] + onehot(str(a.GetChiralTag()), CHI) + onehot(str(a.GetHybridization()), HYB)

def bond_feat(b):
    bt = str(b.GetBondType())
    v = [float(bt == t) for t in BT]
    return v + [float(b.GetIsConjugated()), float(b.IsInRing())] + onehot(str(b.GetStereo()), ST)

X, EI, EA, NODE_PTR, EDGE_PTR, FP = [], [], [], [0], [0], []
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
for i, s in enumerate(smiles):
    m = Chem.MolFromSmiles(s)
    assert m is not None, f"RDKit failed: {keys[i]}"
    x = np.asarray([atom_feat(a) for a in m.GetAtoms()], np.float32)
    e, ea = [], []
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_feat(b)
        e += [(u, v), (v, u)]; ea += [f, f]
    e = np.asarray(e, np.int64).reshape(-1, 2).T + NODE_PTR[-1]
    X.append(x); EI.append(e); EA.append(np.asarray(ea, np.float32).reshape(-1, 12))
    NODE_PTR.append(NODE_PTR[-1] + len(x)); EDGE_PTR.append(EDGE_PTR[-1] + e.shape[1])
    FP.append(np.asarray(gen.GetFingerprintAsNumPy(m), np.float32))
graph = dict(x=np.concatenate(X), edge_index=np.concatenate(EI, axis=1), edge_attr=np.concatenate(EA),
             node_ptr=np.asarray(NODE_PTR, np.int64), edge_ptr=np.asarray(EDGE_PTR, np.int64),
             morgan_fp=np.stack(FP), parent_inchikey=np.asarray(keys))
n_atoms = np.diff(graph["node_ptr"]); n_edges = np.diff(graph["edge_ptr"])
gates["GRAPHS_215"] = len(n_atoms) == N_DRUGS
gates["ATOM_DIM_26"] = graph["x"].shape[1] == 26
gates["BOND_DIM_12"] = graph["edge_attr"].shape[1] == 12
gates["GRAPH_FEATURES_FINITE"] = bool(np.isfinite(graph["x"]).all() and np.isfinite(graph["edge_attr"]).all())
notes.update(total_atoms=int(n_atoms.sum()), atoms_min=int(n_atoms.min()), atoms_max=int(n_atoms.max()),
             graphs_without_bonds=int((n_edges == 0).sum()))
print(f"    Graphs: {len(n_atoms)} | atoms min/median/max: {n_atoms.min()}/{int(np.median(n_atoms))}/{n_atoms.max()} "
      f"| total atoms {n_atoms.sum()} | directed edges {n_edges.sum()} | graphs without bonds {(n_edges==0).sum()}")
np.savez_compressed(OUT / "PPG1_DRUG_GRAPHS_MORGAN.npz", **graph)

# --------------------------------------------------------------------------------------------------
# 3. DRUG -> TARGET GENE -> DIRECT REACTOME PRIOR [215 x 2123] (binary soft-bias mask)
# --------------------------------------------------------------------------------------------------
print("\n[3] DRUG->PATHWAY PRIOR")
prior_df = pd.read_parquet(find_one("16E2B_DIRECT_GRAPH_PARENT_GENE_PATHWAY.parquet"))
pidx = pd.read_csv(find_one("18B_PRIMARY_PATHWAY_MATRIX_INDEX.csv"))
gates["PATHWAY_MATRIX_INDEX_PERMUTATION"] = sorted(pidx.PATHWAY_MATRIX_INDEX.tolist()) == list(range(N_PW))
pw_pos = dict(zip(pidx.REACTOME_PATHWAY_ID.astype(str), pidx.PATHWAY_MATRIX_INDEX.astype(int)))

def as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

for c in ["PRIMARY_TARGET_PRIOR_ELIGIBLE", "ELIGIBLE_AS_GENE_PATHWAY_GRAPH_EDGE", "PRIMARY_5_500",
          "INTEGRATED_EVIDENCE_CLASS", "REACTOME_MAPPING_SEMANTICS", "HIERARCHY_EXPANSION_APPLIED"]:
    if c in prior_df.columns:
        print(f"    {c}: {prior_df[c].astype(str).value_counts(dropna=False).to_dict()}")
keep = pd.Series(True, index=prior_df.index)
for c in ["PRIMARY_TARGET_PRIOR_ELIGIBLE", "ELIGIBLE_AS_GENE_PATHWAY_GRAPH_EDGE", "PRIMARY_5_500"]:
    if c in prior_df.columns:
        keep &= as_bool(prior_df[c])
pf = prior_df[keep].copy()
pf["_P"] = pf.STRICT_PARENT_INCHIKEY.astype(str).str.strip().str.upper()
pf["_POS"] = pf.REACTOME_PATHWAY_ID.astype(str).map(pw_pos)
pf = pf.dropna(subset=["_POS"])
row_of = {k: i for i, k in enumerate(keys)}
pf = pf[pf._P.isin(row_of)]
PRIOR = np.zeros((N_DRUGS, N_PW), np.float32)
PRIOR[pf._P.map(row_of).values, pf._POS.astype(int).values] = 1.0
AVAIL = (PRIOR.sum(1) > 0).astype(np.float32)
notes.update(prior_rows_raw=len(prior_df), prior_rows_eligible=int(keep.sum()),
             prior_drugs_covered=int(AVAIL.sum()), prior_edges=int(PRIOR.sum()),
             prior_pathways_per_covered_drug_median=float(np.median(PRIOR.sum(1)[AVAIL > 0])) if AVAIL.sum() else 0.0,
             prior_pathways_touched=int((PRIOR.sum(0) > 0).sum()))
gates["PRIOR_HAS_COVERED_DRUGS"] = AVAIL.sum() > 0
print(f"    Raw rows {len(prior_df)} -> eligible {int(keep.sum())} | drugs covered {int(AVAIL.sum())}/215 | "
      f"edges {int(PRIOR.sum())} | median pathways/covered drug {notes['prior_pathways_per_covered_drug_median']} | "
      f"pathways touched {notes['prior_pathways_touched']}")
np.savez_compressed(OUT / "PPG1_DRUG_PATHWAY_PRIOR.npz", prior=PRIOR, available=AVAIL, parent_inchikey=np.asarray(keys))

# --------------------------------------------------------------------------------------------------
# 4. MODEL SOURCE (written to a file with SHA256; every later stage imports THIS exact file)
# --------------------------------------------------------------------------------------------------
MODEL_SRC = r'''
"""PPG_DRN — Pathway-Prior-Gated Drug Response Network (NAFIZ, STEP22A spec + Amendment 01).

Input channels per pathway (C=6): 0 expression z (TRAIN-cell scaled), 1 damaging fraction,
2 CNV z (TRAIN-cell scaled, missing -> 0), 3 CNV finite-member fraction, 4 CNV profile observed (broadcast),
5 damaging observed (broadcast; availability flag required for the E08 missing-modality contract).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

C_EXPR, C_DMG, C_CNV, C_CNV_FRAC, C_CNV_OBS, C_DMG_OBS = range(6)
N_CHANNELS = 6
VARIANTS = ("FULL", "NO_PATHWAY_MODULE", "NO_DRUG_GRAPH", "NO_TARGET_PRIOR")

def apply_modality_pattern(x, pattern):
    """Deterministic modality masking. pattern in FULL, NO_CNV, NO_DAMAGING, EXPRESSION_ONLY."""
    x = x.clone()
    if pattern in ("NO_CNV", "EXPRESSION_ONLY"):
        x[..., [C_CNV, C_CNV_FRAC, C_CNV_OBS]] = 0.0
    if pattern in ("NO_DAMAGING", "EXPRESSION_ONLY"):
        x[..., [C_DMG, C_DMG_OBS]] = 0.0
    return x

def modality_dropout(x, p=0.30, generator=None):
    """Training-time dropout: each sample independently, with prob p, gets one of
    drop_CNV / drop_damaging / drop_CNV_and_damaging (uniform). Expression is never dropped."""
    B = x.shape[0]
    u = torch.rand(B, generator=generator, device="cpu").to(x.device)
    k = torch.randint(0, 3, (B,), generator=generator, device="cpu").to(x.device)
    hit = u < p
    drop_cnv = hit & ((k == 0) | (k == 2))
    drop_dmg = hit & ((k == 1) | (k == 2))
    x = x.clone()
    x[drop_cnv][..., :] = x[drop_cnv]
    m = torch.ones_like(x)
    m[drop_cnv.nonzero(as_tuple=True)[0][:, None], :, torch.tensor([C_CNV, C_CNV_FRAC, C_CNV_OBS], device=x.device)[None, :]] = 0.0 if False else m[0, 0, 0]
    x = x * _mask(x.shape, drop_cnv, drop_dmg, x.device)
    return x

def _mask(shape, drop_cnv, drop_dmg, device):
    B, P, C = shape
    m = torch.ones(B, 1, C, device=device)
    m[drop_cnv, :, C_CNV] = 0.0; m[drop_cnv, :, C_CNV_FRAC] = 0.0; m[drop_cnv, :, C_CNV_OBS] = 0.0
    m[drop_dmg, :, C_DMG] = 0.0; m[drop_dmg, :, C_DMG_OBS] = 0.0
    return m

class GINELayer(nn.Module):
    def __init__(self, dim, edge_dim):
        super().__init__()
        self.edge = nn.Linear(edge_dim, dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        msg = F.relu(h[src] + self.edge(edge_attr))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.norm(F.relu(self.mlp((1 + self.eps) * h + agg)) + h)

class DrugGraphEncoder(nn.Module):
    """4-layer GINE, hidden 128, mean+max pooling -> 256. Encodes all frozen parent graphs each call.
    No cross-graph normalisation, so graphs do not influence each other."""
    def __init__(self, x, edge_index, edge_attr, node_ptr, hidden=128, layers=4):
        super().__init__()
        self.register_buffer("x", x); self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_attr", edge_attr)
        n_nodes = node_ptr[1:] - node_ptr[:-1]
        self.register_buffer("node_graph", torch.repeat_interleave(torch.arange(len(n_nodes)), n_nodes))
        self.register_buffer("n_nodes", n_nodes.float())
        self.n_graphs = len(n_nodes)
        self.inp = nn.Linear(x.shape[1], hidden)
        self.layers = nn.ModuleList([GINELayer(hidden, edge_attr.shape[1]) for _ in range(layers)])
        self.out_dim = 2 * hidden
    def forward(self):
        h = F.relu(self.inp(self.x))
        for layer in self.layers:
            h = layer(h, self.edge_index, self.edge_attr)
        g, H = self.node_graph, h.shape[1]
        mean = torch.zeros(self.n_graphs, H, device=h.device).index_add_(0, g, h) / self.n_nodes[:, None]
        mx = torch.full((self.n_graphs, H), -1e9, device=h.device).scatter_reduce(
            0, g[:, None].expand(-1, H), h, reduce="amax", include_self=True)
        return torch.cat([mean, mx], dim=1)

class FingerprintEncoder(nn.Module):
    """NO_DRUG_GRAPH ablation: frozen Morgan r=2, 2048 bits -> 256."""
    def __init__(self, fp, out_dim=256):
        super().__init__()
        self.register_buffer("fp", fp)
        self.net = nn.Sequential(nn.Linear(fp.shape[1], out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.out_dim = out_dim
    def forward(self):
        return self.net(self.fp)

class PathwayAttentionEncoder(nn.Module):
    """Per-pathway projection (64) + learned pathway identity, drug-conditioned gated multi-head
    attention over 2,123 pathways, soft additive drug->target->pathway prior bias (not a hard filter)."""
    def __init__(self, n_pathways, drug_dim, d=64, heads=4, out_dim=256, use_prior=True):
        super().__init__()
        assert d % heads == 0
        self.d, self.h, self.use_prior = d, heads, use_prior
        self.proj = nn.Linear(N_CHANNELS, d)
        self.pw_emb = nn.Parameter(torch.randn(n_pathways, d) * 0.02)
        self.q = nn.Linear(drug_dim, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.gate_h = nn.Linear(d, d); self.gate_d = nn.Linear(drug_dim, d)
        self.prior_beta = nn.Parameter(torch.ones(heads))
        self.out = nn.Sequential(nn.Linear(d, out_dim), nn.ReLU())
        self.out_dim = out_dim
    def forward(self, x, drug, prior, avail):
        B, P, _ = x.shape
        dh = self.d // self.h
        hp = F.relu(self.proj(x) + self.pw_emb)
        q = self.q(drug).view(B, self.h, dh)
        k = self.k(hp).view(B, P, self.h, dh)
        v = (self.v(hp) * torch.sigmoid(self.gate_h(hp) + self.gate_d(drug)[:, None, :])).view(B, P, self.h, dh)
        scores = torch.einsum("bhd,bphd->bhp", q, k) / math.sqrt(dh)
        if self.use_prior:
            scores = scores + self.prior_beta[None, :, None] * (prior * avail[:, None])[:, None, :]
        att = torch.softmax(scores, dim=-1)
        z = torch.einsum("bhp,bphd->bhd", att, v).reshape(B, self.d)
        return self.out(z), att

class PooledPathwayMLP(nn.Module):
    """NO_PATHWAY_MODULE ablation: same per-pathway projection, mean pooling, MLP -> 256 (no drug conditioning, no prior)."""
    def __init__(self, n_pathways, d=64, out_dim=256):
        super().__init__()
        self.proj = nn.Linear(N_CHANNELS, d)
        self.pw_emb = nn.Parameter(torch.randn(n_pathways, d) * 0.02)
        self.net = nn.Sequential(nn.Linear(d, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim), nn.ReLU())
        self.out_dim = out_dim
    def forward(self, x, drug, prior, avail):
        hp = F.relu(self.proj(x) + self.pw_emb)
        return self.net(hp.mean(dim=1)), None

class PPGDRN(nn.Module):
    def __init__(self, graph, fp, prior, avail, variant="FULL", dropout=0.20):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        if variant == "NO_DRUG_GRAPH":
            self.drug_enc = FingerprintEncoder(fp)
        else:
            self.drug_enc = DrugGraphEncoder(graph["x"], graph["edge_index"], graph["edge_attr"], graph["node_ptr"])
        dd = self.drug_enc.out_dim
        P = prior.shape[1]
        if variant == "NO_PATHWAY_MODULE":
            self.sample_enc = PooledPathwayMLP(P)
        else:
            self.sample_enc = PathwayAttentionEncoder(P, dd, use_prior=(variant != "NO_TARGET_PRIOR"))
        self.register_buffer("prior", prior); self.register_buffer("avail", avail)
        self.drug_to_256 = nn.Identity() if dd == 256 else nn.Linear(dd, 256)
        self.head = nn.Sequential(nn.Linear(4 * 256, 256), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    def forward(self, x, drug_idx, return_attention=False):
        d = self.drug_to_256(self.drug_enc()[drug_idx])
        s, att = self.sample_enc(x, d, self.prior[drug_idx], self.avail[drug_idx])
        y = self.head(torch.cat([d, s, d * s, (d - s).abs()], dim=1)).squeeze(-1)
        return (y, att) if return_attention else y
'''
# keep the clean modality_dropout only (remove scratch lines)
MODEL_SRC = MODEL_SRC.replace('''    x = x.clone()
    x[drop_cnv][..., :] = x[drop_cnv]
    m = torch.ones_like(x)
    m[drop_cnv.nonzero(as_tuple=True)[0][:, None], :, torch.tensor([C_CNV, C_CNV_FRAC, C_CNV_OBS], device=x.device)[None, :]] = 0.0 if False else m[0, 0, 0]
''', "")
model_path = OUT / "ppg_drn_model.py"
model_path.write_text(MODEL_SRC, encoding="utf-8")
MODEL_SHA = sha256_file(model_path)
ns = {}
exec(compile(MODEL_SRC, str(model_path), "exec"), ns)
PPGDRN, apply_modality_pattern, modality_dropout = ns["PPGDRN"], ns["apply_modality_pattern"], ns["modality_dropout"]
print("\n[4] MODEL SOURCE:", model_path.name, "| SHA256:", MODEL_SHA)

# --------------------------------------------------------------------------------------------------
# 5. SYNTHETIC GPU TESTS (no response data)
# --------------------------------------------------------------------------------------------------
print("\n[5] SYNTHETIC GPU TESTS")
torch.manual_seed(5101)
G = {k: torch.as_tensor(graph[k]).to(DEV) for k in ("x", "edge_index", "edge_attr", "node_ptr")}
FPt = torch.as_tensor(graph["morgan_fp"]).to(DEV)
PR, AV = torch.as_tensor(PRIOR).to(DEV), torch.as_tensor(AVAIL).to(DEV)
B = 256

def synth_batch(b=B, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(b, N_PW, 6)
    x[..., 0] = torch.randn(b, N_PW, generator=g)
    x[..., 1] = torch.rand(b, N_PW, generator=g) * 0.2
    obs = (torch.rand(b, 1, generator=g) < 0.7).float()
    x[..., 2] = torch.randn(b, N_PW, generator=g) * obs
    x[..., 3] = torch.rand(b, N_PW, generator=g) * obs
    x[..., 4] = obs
    x[..., 5] = 1.0
    d = torch.randint(0, N_DRUGS, (b,), generator=g)
    return x.to(DEV), d.to(DEV)

results = []
for variant in ("FULL", "NO_PATHWAY_MODULE", "NO_DRUG_GRAPH", "NO_TARGET_PRIOR"):
    torch.manual_seed(5101)
    model = PPGDRN(G, FPt, PR, AV, variant=variant).to(DEV)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.train()
    x, d = synth_batch(seed=1)
    x = modality_dropout(x, generator=torch.Generator().manual_seed(2))
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    y = model(x, d)
    loss = torch.nn.functional.mse_loss(y, torch.randn_like(y))
    loss.backward()
    torch.cuda.synchronize(); t1 = time.time()
    grads_ok = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
    n_grad = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    peak = torch.cuda.max_memory_allocated() / 2**30
    # timing over 5 fwd+bwd iterations (no optimizer step)
    torch.cuda.synchronize(); t2 = time.time()
    for it in range(5):
        model.zero_grad(set_to_none=True)
        xx, dd = synth_batch(seed=10 + it)
        torch.nn.functional.mse_loss(model(xx, dd), torch.randn(B, device=DEV)).backward()
    torch.cuda.synchronize(); per_batch = (time.time() - t2) / 5
    model.zero_grad(set_to_none=True)
    # eval: co-batch independence, modality patterns
    model.eval()
    with torch.no_grad():
        xe, de = synth_batch(seed=3)
        full = model(xe, de)
        alone = model(xe[:1], de[:1])
        indep = torch.allclose(full[:1], alone, atol=1e-5)
        pats = {p: bool(torch.isfinite(model(apply_modality_pattern(xe, p), de)).all())
                for p in ("FULL", "NO_CNV", "NO_DAMAGING", "EXPRESSION_ONLY")}
        prior_effect = None
        if variant in ("FULL", "NO_TARGET_PRIOR"):
            covered = torch.nonzero(AV > 0).flatten()[:8]
            xc = xe[:8]; dc = covered[: len(xc)]
            _, a1 = model(xc, dc, return_attention=True)
            saved = model.prior.clone(); model.prior.zero_()
            _, a0 = model(xc, dc, return_attention=True)
            model.prior.copy_(saved)
            prior_effect = float((a1 - a0).abs().sum(-1).mean())
    params_changed = False  # no optimizer exists in this cell
    r = dict(VARIANT=variant, PARAMS=n_par, FWD_BWD_FINITE=bool(torch.isfinite(y).all() and grads_ok),
             PARAMS_WITH_GRAD=n_grad, PEAK_GPU_GIB=round(peak, 3), SEC_PER_BATCH=round(per_batch, 3),
             EST_MIN_PER_EPOCH_STRICT=round(per_batch * math.ceil(86464 / B) / 60, 1),
             EST_MIN_PER_EPOCH_SCAFFOLD_CELL=round(per_batch * math.ceil(108085 / B) / 60, 1),
             COBATCH_INDEPENDENT=bool(indep), MODALITY_PATTERNS_FINITE=all(pats.values()),
             PRIOR_ATTENTION_SHIFT=prior_effect)
    results.append(r)
    gates[f"{variant}_FWD_BWD_FINITE"] = r["FWD_BWD_FINITE"]
    gates[f"{variant}_COBATCH_INDEPENDENT"] = r["COBATCH_INDEPENDENT"]
    gates[f"{variant}_MODALITY_PATTERNS_FINITE"] = r["MODALITY_PATTERNS_FINITE"]
    gates[f"{variant}_FITS_T4"] = peak < 14.0
    del model; torch.cuda.empty_cache()

res = pd.DataFrame(results)
pd.set_option("display.width", 250)
print(res.to_string(index=False))
gates["FULL_PRIOR_CHANGES_ATTENTION"] = (res.set_index("VARIANT").loc["FULL", "PRIOR_ATTENTION_SHIFT"] or 0) > 1e-6
gates["NO_TARGET_PRIOR_IGNORES_PRIOR"] = (res.set_index("VARIANT").loc["NO_TARGET_PRIOR", "PRIOR_ATTENTION_SHIFT"] or 0) < 1e-7
res.to_csv(OUT / "PPG1_SYNTHETIC_TESTS.csv", index=False)

# --------------------------------------------------------------------------------------------------
# 6. REPORT + SMALL HANDOFF ZIP (PPG0 + PPG1)
# --------------------------------------------------------------------------------------------------
print("\n[GATES]")
for k, v in gates.items():
    print(f"    {'PASS' if v else 'FAIL'} | {k}")
failed = [k for k, v in gates.items() if not v]
report = dict(stage="PPG_DRN-1", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              amendment_sha256=AMEND_SHA, model_source_sha256=MODEL_SHA,
              graph_npz_sha256=sha256_file(OUT / "PPG1_DRUG_GRAPHS_MORGAN.npz"),
              prior_npz_sha256=sha256_file(OUT / "PPG1_DRUG_PATHWAY_PRIOR.npz"),
              atom_feature_schema="26-d, identical to deep-baseline schema (13 scalar + 4 chirality + 9 hybridization)",
              bond_feature_schema="12-d: bond type 4, conjugated, in ring, stereo 6",
              synthetic_tests=results, gates=gates, failed=failed, notes=notes,
              ln_ic50_loaded=False, training=False, optimizer_step=False, split_modified=False)
(OUT / "PPG1_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
zp = ROOT / "NAFIZ_PPG_DRN_0_1_HANDOFF.zip"
if zp.exists():
    zp = ROOT / f"NAFIZ_PPG_DRN_0_1_HANDOFF_{time.strftime('%Y%m%dT%H%M%S')}.zip"
files = [p for d in (ROOT / "PPG0", OUT) if d.exists() for p in sorted(d.iterdir()) if p.is_file()]
manifest = {f"{p.parent.name}/{p.name}": sha256_file(p) for p in files}
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, arcname=f"{p.parent.name}/{p.name}")
    z.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2))
with zipfile.ZipFile(zp) as z:
    zip_ok = z.testzip() is None
print("\n" + "=" * 100)
print("HANDOFF ZIP:", zp, f"| {zp.stat().st_size/2**20:.3f} MiB | testzip {'PASS' if zip_ok else 'FAIL'}")
print("MODEL SOURCE SHA256:", MODEL_SHA)
print("LN_IC50 LOADED: FALSE | TRAINING: FALSE | OPTIMIZER STEP: FALSE | SPLITS MODIFIED: FALSE")
print("STATUS:", "PPG_DRN_1_PASS" if not failed and zip_ok else "PPG_DRN_1_REVIEW_REQUIRED -> " + ", ".join(failed))
print("NEXT: PPG_DRN-2 (Strict R1 TRAIN-only preprocessing + real TRAIN-batch smoke test)")
print("=" * 100)
