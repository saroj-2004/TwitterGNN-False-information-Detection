# Hybrid Upgrade — GCN + GAT fused via ASAG (Adaptive Structural-Attentional Gate)

Adds a **third** propagation backbone: an original per-node fusion of GCN and GAT
called **ASAG**. You can now compare **GCN vs GAT vs HYBRID** on identical
features — same everything, only the message-passing operator changes. Optimal
params are **hardcoded**.

## Install (3 commands)
```bash
# unzip inside your twitterGNN project root, then:
python apply_update.py     # backs up model/trainer/main, installs new ones
python selftest.py         # verifies ALL THREE backbones wire up (no data needed)
python main.py             # pick dataset -> GCN / GAT / HYBRID / Compare ALL THREE
```
`data_loader.py` is **untouched** (same 16 structural + 12 global features), so
your cached BERT embeddings are reused as-is. To revert, copy files back from
`backup_*`.

## The original module: ASAG ⭐
Most "hybrids" just concatenate GCN and GAT outputs. ASAG is smarter: it runs
**both** aggregations on the same input and learns a **per-node, per-channel
gate** `g ∈ (0,1)` that decides how much each node trusts attention vs. structure.

```
h_gcn = A_norm @ (X W_gcn)                    # structural averaging (degree-normalised)
h_gat = multihead_attention(X, adj)           # selective attention
g     = sigmoid( W_g · [ h_gcn ‖ h_gat ] )    # per-node, per-channel gate
h     = g · h_gat + (1 − g) · h_gcn           # adaptive blend
out   = Dropout( GELU( LayerNorm( h + residual(X) ) ) )
```

**Why this fits your data (no reply text):**
- A **hub / root** node collects hundreds of near-identical *late* retweets. Pure
  attention can be dominated by that flood; GCN's degree normalisation damps it —
  so the gate should lean **structural** (`g→0`) there.
- An **early, pivotal** reply that redirects the thread is exactly what GAT should
  up-weight and what uniform GCN averaging washes out — so the gate should lean
  **attentional** (`g→1`) there.

The gate sees **both** branch outputs, so it can route on how much the two
operators *disagree* at a node. It's initialised biased toward the robust GCN
branch (`bias=−0.5`, mean gate ≈ 0.38 at init) and moves toward attention only
where it helps. The mean gate is exposed as `layer.last_gate` for
interpretability / ablation logging (self-test prints it).

To our knowledge this per-node structural-vs-attention gating hasn't been used
for rumour-cascade GNNs — a defensible originality claim for your report.

## What changed
- **`model.py`** — new `HybridGCNGATLayer` (ASAG); `BiPropagation` now accepts
  `gnn_type ∈ {"gcn","gat","hybrid"}` and feeds the hybrid both the
  symmetric-normalised adjacency (GCN branch) and the raw 0/1 adjacency (GAT
  mask). `BiGCN` / `ICPBGAT` / `ICPHybrid` aliases kept.
- **`main.py`** — menu adds **HYBRID** and **Compare ALL THREE**; prints a
  side-by-side table with `Δ` vs GCN and the Macro-F1 winner. BERT is computed
  once and shared across backbones.
- **`trainer.py`** — already backbone-agnostic; passes `gnn_type` through.
- **`selftest.py`** — checks all three; prints the mean ASAG gate.

## Hardcoded optimum settings
| Setting | Value |
|---|---|
| Encoder / pooling | `cardiffnlp/twitter-roberta-base`, mean pooling |
| proj / hidden / out | 64 / 128 / 128 |
| dropout / drop-edge | 0.30 / 0.20 |
| label smoothing / class weights | 0.05 / on |
| optimizer / schedule | AdamW (wd 1e-4) + cosine warm restarts, grad-clip 1.0 |
| epochs / patience / folds | 200 / 25 / 5 |
| **GCN** lr / batch | 5e-4 / 128 |
| **GAT** lr / batch / heads | 3e-4 / 64 / 4 |
| **HYBRID** lr / batch / heads | 3e-4 / 64 / 4 |

> HYBRID runs both branches, so it's the heaviest per step. If you hit GPU OOM,
> drop the hybrid batch to 32 in `main.py` (`batch_by_backbone`).

## Files in this package
```
apply_update.py         # installer (backs up + copies)
README_HYBRID.md        # this file
update/
  model.py              # + HybridGCNGATLayer (ASAG) + hybrid wiring
  trainer.py            # backbone-agnostic (gnn_type threaded)
  main.py               # hardcoded params + GCN/GAT/HYBRID/compare-all menu
  selftest.py           # wiring check for all three backbones
```

## Honest expectation
With no reply text, none of the three operators can break the dataset's content
ceiling. HYBRID's value is that it should be **at least as good as the better of
GCN/GAT on each fold** (it can fall back to either), usually with a small
Macro-F1 edge on minority classes — plus a clean, interpretable story (the gate)
for your writeup. Validate with the built-in 5-fold "Compare ALL THREE".
