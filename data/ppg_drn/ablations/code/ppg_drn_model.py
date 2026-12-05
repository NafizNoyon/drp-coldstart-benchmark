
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
    B, P, C = x.shape
    u = torch.rand(B, generator=generator)
    k = torch.randint(0, 3, (B,), generator=generator)
    hit = u < p
    drop_cnv = (hit & ((k == 0) | (k == 2))).to(x.device)
    drop_dmg = (hit & ((k == 1) | (k == 2))).to(x.device)
    m = torch.ones(B, 1, C, device=x.device, dtype=x.dtype)
    for c in (C_CNV, C_CNV_FRAC, C_CNV_OBS):
        m[drop_cnv, :, c] = 0.0
    for c in (C_DMG, C_DMG_OBS):
        m[drop_dmg, :, c] = 0.0
    return x * m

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
        self.register_buffer("node_graph", torch.repeat_interleave(torch.arange(len(n_nodes), device=x.device), n_nodes))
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
