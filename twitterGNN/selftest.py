"""
selftest.py — quick wiring check for ALL THREE backbones (no data / BERT needed).

Run from the project root after applying the update:

    python selftest.py

Builds ICP-BGCN with gnn_type in {'gcn','gat','hybrid'} on synthetic tensors and
verifies forward + backward pass work end-to-end for each. For the hybrid it also
prints the mean ASAG gate (fraction of "trust attention") from the last layer.
"""
import torch
from model import ICPBGCN

STRUCT_DIM, GLOBAL_DIM, BERT_DIM = 16, 12, 768


def check(gnn_type):
    torch.manual_seed(0)
    B, N = 6, 24
    model = ICPBGCN(struct_dim=STRUCT_DIM, global_dim=GLOBAL_DIM, bert_dim=BERT_DIM,
                    gnn_type=gnn_type, gat_heads=4)

    x = torch.randn(B, N, STRUCT_DIM)
    adj_td = torch.zeros(B, N, N)
    for (p, c) in [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)]:
        adj_td[:, p, c] = 1.0
    adj_bu = adj_td.transpose(-1, -2).clone()
    mask = torch.zeros(B, N, dtype=torch.bool); mask[:, :8] = True
    src = torch.randn(B, BERT_DIM)
    glob = torch.randn(B, GLOBAL_DIM)

    logits = model(x, adj_td, adj_bu, src, glob, mask)
    assert logits.shape == (B, 4), logits.shape
    loss = logits.sum(); loss.backward()

    n_params = sum(p.numel() for p in model.parameters())
    extra = ""
    if gnn_type == "hybrid":
        # read the mean gate from one hybrid layer for a quick sanity signal
        g = model.bigcn.td_gcn3.last_gate
        extra = f"  mean ASAG gate≈{g:.3f} (→1 trusts attention, →0 trusts structure)"
    print(f"  [{gnn_type.upper():<6}] logits {tuple(logits.shape)}  params {n_params:,}  backward OK ✅{extra}")


def main():
    print("Self-test: building and running GCN, GAT, and HYBRID on synthetic data...")
    for gt in ("gcn", "gat", "hybrid"):
        check(gt)
    print("\nSELFTEST PASSED ✅  — all three backbones are wired correctly.")


if __name__ == "__main__":
    main()
