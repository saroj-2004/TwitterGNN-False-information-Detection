"""
ICP-BGCN / ICP-BGAT
===================
Integrated Content-Propagation rumor detector with a SELECTABLE propagation
backbone so you can compare a Bidirectional GCN against a Bidirectional GAT
on identical features:

    gnn_type="gcn"     -> BiGCN    (symmetric-normalised neighbour averaging)
    gnn_type="gat"     -> BiGAT    (multi-head masked graph attention)
    gnn_type="hybrid"  -> BiHybrid (ASAG: per-node adaptive blend of GCN + GAT)

Both backbones share EVERYTHING else (feature projection, root augmentation,
attention pooling, cross-attention fusion, classifier) so any difference in
accuracy is attributable to the message-passing operator alone — exactly what
you want for a fair GCN-vs-GAT comparison.

This dataset gives no reply text, so the model integrates:
  - Propagation branch : 3-layer BiGCN *or* BiGAT over engineered
    structural/temporal node features (depth, timing, degree, subtree size,
    response delay ...) with attention pooling.
  - Content branch     : mean-pooled Twitter-domain transformer embedding of
    the source post.
  - Graph-level branch : 12 whole-cascade statistics.
Propagation + content are fused with gated cross-attention before the head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DropEdge
# ---------------------------------------------------------------------------
class DropEdge(nn.Module):
    def __init__(self, drop_rate: float = 0.2):
        super().__init__()
        self.drop_rate = drop_rate

    def forward(self, adj: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_rate == 0.0:
            return adj
        mask = torch.bernoulli(torch.ones_like(adj) * (1.0 - self.drop_rate))
        return adj * mask


# ---------------------------------------------------------------------------
# Adjacency normalisation (GCN)
# ---------------------------------------------------------------------------
def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric normalisation: D^{-1/2} A~ D^{-1/2} where A~ = A + I"""
    n = adj.size(-1)
    eye = torch.eye(n, device=adj.device, dtype=adj.dtype)
    if adj.dim() == 3:
        eye = eye.unsqueeze(0)
    A_tilde = adj + eye
    deg = A_tilde.sum(dim=-1)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt = torch.nan_to_num(d_inv_sqrt, posinf=0.0)
    if adj.dim() == 2:
        D = torch.diag(d_inv_sqrt)
        return D @ A_tilde @ D
    D = torch.diag_embed(d_inv_sqrt)
    return D @ A_tilde @ D


# ---------------------------------------------------------------------------
# GCN layer with residual + LayerNorm
# ---------------------------------------------------------------------------
class GCNLayer(nn.Module):
    """H = Dropout( GELU( LayerNorm( A^·X·W + residual(X) ) ) )"""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=True)
        self.norm = nn.LayerNorm(out_features)
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Linear(in_features, out_features, bias=False)
            if in_features != out_features else nn.Identity()
        )

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = adj_norm @ self.W(x)
        return self.drop(F.gelu(self.norm(h + self.residual(x))))


# ---------------------------------------------------------------------------
# GAT layer — dense, masked, multi-head graph attention  (residual + LayerNorm)
# ---------------------------------------------------------------------------
class GATLayer(nn.Module):
    """
    Multi-head graph attention (Velickovic et al., 2018) implemented densely
    over a padded adjacency matrix.

    For every edge i<-j (i.e. adj[i, j] = 1, plus a self-loop) the attention
    coefficient is

        e_ij = LeakyReLU( a_src . Wh_i  +  a_dst . Wh_j )      (per head)
        alpha_ij = softmax_j( e_ij )   over the real neighbours of i
        h_i' = sum_j alpha_ij * Wh_j

    Uses the additive-decomposition trick (a_src / a_dst) to avoid ever
    materialising the [Wh_i || Wh_j] concatenation. Wrapped with a gated
    residual + LayerNorm to match GCNLayer's stability characteristics.

    Interface mirrors GCNLayer: the layer maps `in_features -> out_features`;
    with `concat=True` the `heads` outputs are concatenated (so per-head width
    is out_features // heads); with `concat=False` they are averaged.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 4,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        concat: bool = True,
        leaky_slope: float = 0.2,
    ):
        super().__init__()
        self.heads = heads
        self.concat = concat
        self.out_features = out_features
        if concat:
            assert out_features % heads == 0, "out_features must be divisible by heads"
            self.head_dim = out_features // heads
        else:
            self.head_dim = out_features

        self.W = nn.Linear(in_features, heads * self.head_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(1, heads, 1, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(1, heads, 1, self.head_dim))
        self.leaky = nn.LeakyReLU(leaky_slope)
        self.attn_drop = nn.Dropout(attn_dropout)

        self.norm = nn.LayerNorm(out_features)
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Linear(in_features, out_features, bias=False)
            if in_features != out_features else nn.Identity()
        )

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in_features)  |  adj: (B, N, N) with adj[i, j]=1 for edge i<-j
        B, N, _ = x.shape

        h = self.W(x).view(B, N, self.heads, self.head_dim).permute(0, 2, 1, 3)
        # h: (B, heads, N, head_dim)

        e_src = (h * self.a_src).sum(dim=-1, keepdim=True)     # (B, H, N, 1)
        e_dst = (h * self.a_dst).sum(dim=-1).unsqueeze(2)      # (B, H, 1, N)
        e = self.leaky(e_src + e_dst)                          # (B, H, N, N)

        # allow every real node to attend to itself; then restrict to neighbours
        eye = torch.eye(N, device=adj.device, dtype=adj.dtype).unsqueeze(0)
        adj_sl = (adj + eye).clamp(max=1.0).unsqueeze(1)       # (B, 1, N, N)
        e = e.masked_fill(adj_sl == 0, float("-inf"))

        alpha = torch.softmax(e, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)               # isolated rows -> 0
        alpha = self.attn_drop(alpha)

        out = torch.matmul(alpha, h)                           # (B, H, N, head_dim)
        if self.concat:
            out = out.permute(0, 2, 1, 3).reshape(B, N, self.heads * self.head_dim)
        else:
            out = out.mean(dim=1)                              # (B, N, head_dim)

        return self.drop(F.gelu(self.norm(out + self.residual(x))))


# ---------------------------------------------------------------------------
# HYBRID: Adaptive Structural-Attentional Gate (ASAG)  ★ original module
# ---------------------------------------------------------------------------
class HybridGCNGATLayer(nn.Module):
    """
    Adaptive Structural-Attentional Gate (ASAG) — an original fusion of the two
    message-passing operators inside a *single* layer.

    Motivation (specific to this dataset)
    -------------------------------------
    Twitter15/16 replies carry no text, so a cascade node is described purely by
    structure + timing. Two failure modes matter:
      * A hub / root node accumulates hundreds of near-identical LATE retweets.
        Pure attention (GAT) can be dominated by this flood; GCN's symmetric
        degree normalisation naturally damps it -> GCN is the safer operator here.
      * An early, pivotal reply that redirects the conversation is exactly the
        kind of node GAT should up-weight, and where uniform GCN averaging washes
        the signal out -> GAT is the better operator here.

    So the "right" operator is *node-dependent*. ASAG runs BOTH aggregations on
    the same input and learns a per-node, per-channel gate g in (0,1):

        h_gcn = A_norm @ (X W_gcn)                         (structural averaging)
        h_gat = multihead_attention(X, adj)               (selective attention)
        g     = sigmoid( W_g [ h_gcn || h_gat ] + b )     (per-node, per-channel)
        h     = g * h_gat + (1 - g) * h_gcn               (adaptive blend)
        out   = Dropout( GELU( LayerNorm( h + residual(X) ) ) )

    g -> 1 means "trust attention", g -> 0 means "trust structure". The gate is
    conditioned on BOTH branch outputs, so it can route based on how much the two
    operators *disagree* at a node (large disagreement at flooded hubs, small at
    quiet subtrees). The mean gate is exposed via `self.last_gate` for
    interpretability / ablation logging. To our knowledge this per-node structural
    -vs-attention gating has not been used for rumour-cascade GNNs before.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 4,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        leaky_slope: float = 0.2,
    ):
        super().__init__()
        self.heads = heads
        assert out_features % heads == 0, "out_features must be divisible by heads"
        self.head_dim = out_features // heads
        self.out_features = out_features

        # --- GCN branch ---
        self.W_gcn = nn.Linear(in_features, out_features, bias=True)

        # --- GAT branch (multi-head, additive attention) ---
        self.W_gat = nn.Linear(in_features, out_features, bias=False)
        self.a_src = nn.Parameter(torch.zeros(1, heads, 1, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(1, heads, 1, self.head_dim))
        self.leaky = nn.LeakyReLU(leaky_slope)
        self.attn_drop = nn.Dropout(attn_dropout)

        # --- ASAG gate: conditioned on both branch outputs ---
        self.gate = nn.Linear(2 * out_features, out_features)

        # --- shared output stabilisation ---
        self.norm = nn.LayerNorm(out_features)
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Linear(in_features, out_features, bias=False)
            if in_features != out_features else nn.Identity()
        )

        nn.init.xavier_uniform_(self.W_gcn.weight)
        nn.init.zeros_(self.W_gcn.bias)
        nn.init.xavier_uniform_(self.W_gat.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        nn.init.xavier_uniform_(self.gate.weight)
        # bias the gate slightly toward the (robust) GCN branch at init
        nn.init.constant_(self.gate.bias, -0.5)

        self.last_gate = None  # mean gate value, for logging / ablation

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor, adj_raw: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in) | adj_norm: symmetric-normalised (for GCN) | adj_raw: 0/1 (for GAT mask)
        B, N, _ = x.shape

        # ---- GCN branch ----
        h_gcn = adj_norm @ self.W_gcn(x)                       # (B, N, out)

        # ---- GAT branch ----
        hg = self.W_gat(x).view(B, N, self.heads, self.head_dim).permute(0, 2, 1, 3)
        e_src = (hg * self.a_src).sum(dim=-1, keepdim=True)    # (B, H, N, 1)
        e_dst = (hg * self.a_dst).sum(dim=-1).unsqueeze(2)     # (B, H, 1, N)
        e = self.leaky(e_src + e_dst)                          # (B, H, N, N)
        eye = torch.eye(N, device=adj_raw.device, dtype=adj_raw.dtype).unsqueeze(0)
        adj_sl = (adj_raw + eye).clamp(max=1.0).unsqueeze(1)   # (B, 1, N, N)
        e = e.masked_fill(adj_sl == 0, float("-inf"))
        alpha = torch.softmax(e, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        alpha = self.attn_drop(alpha)
        h_gat = torch.matmul(alpha, hg)                        # (B, H, N, head_dim)
        h_gat = h_gat.permute(0, 2, 1, 3).reshape(B, N, self.out_features)

        # ---- ASAG adaptive gate ----
        g = torch.sigmoid(self.gate(torch.cat([h_gcn, h_gat], dim=-1)))  # (B, N, out)
        h = g * h_gat + (1.0 - g) * h_gcn
        self.last_gate = g.detach().mean().item()

        return self.drop(F.gelu(self.norm(h + self.residual(x))))


# ---------------------------------------------------------------------------
# Attention pooling
# ---------------------------------------------------------------------------
class AttentionPooling(nn.Module):
    """Learns a scalar importance per node, then softmax-weighted sum."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def forward(self, H: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.score(H).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        return (alpha.unsqueeze(-1) * H).sum(dim=1)


# ---------------------------------------------------------------------------
# Bidirectional propagation backbone (GCN or GAT)
# ---------------------------------------------------------------------------
class BiPropagation(nn.Module):
    """
    3-layer bidirectional message passing (Top-Down + Bottom-Up) with root
    augmentation on layer 2 and attention pooling, using GCN, GAT, or the
    HYBRID (ASAG) operator. Output is concat([TD, BU]) of shape (B, 2*out_dim).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        gnn_type: str = "gcn",
        drop_rate: float = 0.2,
        dropout: float = 0.1,
        heads: int = 4,
        attn_dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn_type = gnn_type.lower()
        self.dropedge = DropEdge(drop_rate)

        def make(in_f, out_f, last=False):
            if self.gnn_type == "gat":
                # final layer averages heads (concat=False) for a stable output
                return GATLayer(in_f, out_f, heads=heads, dropout=dropout,
                                attn_dropout=attn_dropout, concat=not last)
            if self.gnn_type == "hybrid":
                return HybridGCNGATLayer(in_f, out_f, heads=heads, dropout=dropout,
                                         attn_dropout=attn_dropout)
            return GCNLayer(in_f, out_f, dropout)

        # Top-Down
        self.td_gcn1 = make(in_dim, hidden_dim)
        self.td_gcn2 = make(hidden_dim + in_dim, hidden_dim)
        self.td_gcn3 = make(hidden_dim, out_dim, last=True)
        # Bottom-Up
        self.bu_gcn1 = make(in_dim, hidden_dim)
        self.bu_gcn2 = make(hidden_dim + in_dim, hidden_dim)
        self.bu_gcn3 = make(hidden_dim, out_dim, last=True)

        self.td_pool = AttentionPooling(out_dim)
        self.bu_pool = AttentionPooling(out_dim)

    def _call(self, layer, x, adj_norm, adj_raw):
        """Dispatch a layer call with the adjacency form(s) it expects."""
        if self.gnn_type == "gcn":
            return layer(x, adj_norm)          # GCN: symmetric-normalised A
        if self.gnn_type == "gat":
            return layer(x, adj_raw)           # GAT: 0/1 mask (softmax normalises)
        return layer(x, adj_norm, adj_raw)     # HYBRID: needs both

    def _one_direction(self, x, adj, gcn1, gcn2, gcn3, pool, mask):
        B, N, _ = x.shape
        adj_raw = self.dropedge(adj)
        # GCN + hybrid consume the symmetric-normalised adjacency; GAT ignores it.
        adj_norm = (normalize_adjacency(adj_raw)
                    if self.gnn_type in ("gcn", "hybrid") else adj_raw)
        x_root = x[:, 0:1, :].expand(B, N, -1)
        h1 = self._call(gcn1, x, adj_norm, adj_raw)
        h2 = self._call(gcn2, torch.cat([h1, x_root], dim=-1), adj_norm, adj_raw)
        h3 = self._call(gcn3, h2, adj_norm, adj_raw)
        return pool(h3, mask)

    def forward(self, x, adj_td, adj_bu, mask=None):
        h_td = self._one_direction(x, adj_td, self.td_gcn1, self.td_gcn2, self.td_gcn3, self.td_pool, mask)
        h_bu = self._one_direction(x, adj_bu, self.bu_gcn1, self.bu_gcn2, self.bu_gcn3, self.bu_pool, mask)
        return torch.cat([h_td, h_bu], dim=-1)


# Backward-compatible alias (old code / imports referencing BiGCN keep working)
BiGCN = BiPropagation


# ---------------------------------------------------------------------------
# Cross-attention fusion between content and propagation
# ---------------------------------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """
    Treats the propagation vector and the content vector as a 2-token sequence,
    lets them attend to each other, then applies a gated residual. Output is the
    concatenation of the two refined tokens.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, hp: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([hp, hs], dim=1)              # (B, 2, dim)
        attn_out, _ = self.attn(seq, seq, seq)          # (B, 2, dim)
        gate = self.gate(attn_out)
        fused = self.norm(seq + gate * attn_out)        # gated residual
        return fused.reshape(fused.size(0), -1)         # (B, 2*dim)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class ICPBGCN(nn.Module):
    def __init__(
        self,
        struct_dim: int = 16,
        global_dim: int = 12,
        bert_dim: int = 768,
        proj_dim: int = 64,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_classes: int = 4,
        drop_edge_rate: float = 0.2,
        dropout: float = 0.3,
        fusion_dim: int = 256,
        gnn_type: str = "gcn",     # "gcn" or "gat"
        gat_heads: int = 4,
        attn_dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn_type = gnn_type.lower()

        # project small structural features up before the GNN
        self.feat_proj = nn.Sequential(
            nn.Linear(struct_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.bigcn = BiPropagation(
            in_dim=proj_dim, hidden_dim=hidden_dim, out_dim=out_dim,
            gnn_type=self.gnn_type, drop_rate=drop_edge_rate, dropout=0.1,
            heads=gat_heads, attn_dropout=attn_dropout,
        )

        # propagation vector (2*out_dim) -> common fusion space
        self.prop_proj = nn.Sequential(
            nn.Linear(2 * out_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(),
        )
        # content embedding (bert_dim) -> common fusion space
        self.bert_proj = nn.Sequential(
            nn.Linear(bert_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(),
            nn.Dropout(dropout),
        )
        # graph-level features get their own small encoder
        self.glob_proj = nn.Sequential(
            nn.Linear(global_dim, fusion_dim // 2), nn.LayerNorm(fusion_dim // 2), nn.GELU(),
        )

        self.fusion = CrossAttentionFusion(fusion_dim, num_heads=4, dropout=dropout)

        clf_in = 2 * fusion_dim + fusion_dim // 2   # fused tokens + global encoding
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, adj_td, adj_bu, src_bert, glob, mask=None):
        if mask is not None:
            fm = mask.float()
            x = x * fm.unsqueeze(-1)
            mask2d = (mask.unsqueeze(2) & mask.unsqueeze(1)).float()
            adj_td = adj_td * mask2d
            adj_bu = adj_bu * mask2d

        x_proj = self.feat_proj(x)
        if mask is not None:
            x_proj = x_proj * mask.float().unsqueeze(-1)

        hp = self.bigcn(x_proj, adj_td, adj_bu, mask=mask)   # (B, 2*out_dim)
        hp = self.prop_proj(hp)                               # (B, fusion_dim)
        hs = self.bert_proj(src_bert)                         # (B, fusion_dim)
        fused = self.fusion(hp, hs)                           # (B, 2*fusion_dim)
        hg = self.glob_proj(glob)                             # (B, fusion_dim//2)
        return self.classifier(torch.cat([fused, hg], dim=-1))


# Convenience aliases so intent reads clearly when selecting a backbone.
ICPBGAT = ICPBGCN
ICPHybrid = ICPBGCN
