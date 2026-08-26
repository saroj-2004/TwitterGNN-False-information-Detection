"""
ICP-BGCN: Integrated Content-Propagation Bidirectional Graph Convolutional Network

This dataset gives no reply text, so the model integrates two branches:
  - Propagation branch: 3-layer BiGCN over engineered structural/temporal
    node features (depth, timing, degree, subtree size, response delay …)
    with attention pooling.
  - Content branch:     mean-pooled Twitter-domain transformer embedding
    of the source post.
  - Plus graph-level features (size, depth, breadth, timing dispersion …).

UPGRADE — cross-attention fusion
─────────────────────────────────────────────────────────────────────
Instead of a flat concat([hp, hs, glob]), the propagation vector and the
content vector are projected to a common space and allowed to ATTEND to
each other with a small multi-head attention block, followed by a gated
residual. This lets "how it spread" and "what it said" interact directly
before classification, which is where most of the extra accuracy comes
from on this fixed dataset.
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
# Adjacency normalisation
# ---------------------------------------------------------------------------

def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric normalisation: D̂^{-1/2} Ã D̂^{-1/2} where Ã = A + I"""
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
    """H = Dropout( GELU( LayerNorm( Â·X·W + residual(X) ) ) )"""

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
        scores = self.score(H).squeeze(-1)             # (B, N)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        return (alpha.unsqueeze(-1) * H).sum(dim=1)    # (B, dim)


# ---------------------------------------------------------------------------
# Bidirectional GCN
# ---------------------------------------------------------------------------

class BiGCN(nn.Module):
    """3-layer BiGCN (TD + BU) with root augmentation and attention pooling."""

    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate=0.2, dropout=0.1):
        super().__init__()
        self.dropedge = DropEdge(drop_rate)

        self.td_gcn1 = GCNLayer(in_dim, hidden_dim, dropout)
        self.td_gcn2 = GCNLayer(hidden_dim + in_dim, hidden_dim, dropout)
        self.td_gcn3 = GCNLayer(hidden_dim, out_dim, dropout)
        self.bu_gcn1 = GCNLayer(in_dim, hidden_dim, dropout)
        self.bu_gcn2 = GCNLayer(hidden_dim + in_dim, hidden_dim, dropout)
        self.bu_gcn3 = GCNLayer(hidden_dim, out_dim, dropout)

        self.td_pool = AttentionPooling(out_dim)
        self.bu_pool = AttentionPooling(out_dim)

    def _one_direction(self, x, adj, gcn1, gcn2, gcn3, pool, mask):
        B, N, _ = x.shape
        adj_norm = normalize_adjacency(self.dropedge(adj))
        x_root = x[:, 0:1, :].expand(B, N, -1)
        h1 = gcn1(x, adj_norm)
        h2 = gcn2(torch.cat([h1, x_root], dim=-1), adj_norm)
        h3 = gcn3(h2, adj_norm)
        return pool(h3, mask)

    def forward(self, x, adj_td, adj_bu, mask=None):
        h_td = self._one_direction(x, adj_td, self.td_gcn1, self.td_gcn2, self.td_gcn3, self.td_pool, mask)
        h_bu = self._one_direction(x, adj_bu, self.bu_gcn1, self.bu_gcn2, self.bu_gcn3, self.bu_pool, mask)
        return torch.cat([h_td, h_bu], dim=-1)


# ---------------------------------------------------------------------------
# Cross-attention fusion between content and propagation
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Treats the propagation vector and the content vector as a 2-token
    sequence and lets them attend to each other, then applies a gated
    residual. Output is the concatenation of the two refined tokens.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, hp: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([hp, hs], dim=1)             # (B, 2, dim)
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
    ):
        super().__init__()

        # project small structural features up before the GCN
        self.feat_proj = nn.Sequential(
            nn.Linear(struct_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        self.bigcn = BiGCN(
            in_dim=proj_dim, hidden_dim=hidden_dim, out_dim=out_dim,
            drop_rate=drop_edge_rate, dropout=0.1,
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
