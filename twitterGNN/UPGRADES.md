# ICP-BGCN — Accuracy Upgrades (same data, no new mining)

Every change below is constrained to the **existing** Twitter15/16 tree files
and source-post text. No extra user/account features are required.

## 1. Content branch — Twitter-domain encoder + mean pooling
- **Was:** `bert-base-uncased`, raw `[CLS]` vector.
- **Now:** `cardiffnlp/twitter-roberta-base` (free, HuggingFace) with
  **attention-masked mean pooling**.
- **Why:** the encoder is pre-trained on ~58M tweets, so it understands
  hashtags, @mentions and informal spelling that generic BERT struggles with.
  Mean pooling gives a more stable sentence vector than `[CLS]` for short text.
- Swap in `vinai/bertweet-base` or revert to `bert-base-uncased` from the menu
  or `Config.bert_model` at any time — pooling code is encoder-agnostic and the
  embedding width is auto-detected.

## 2. Richer per-node features (10 → 16), all derived
Added: `subtree_size` (log + ratio), `response_delay` from parent (log + ratio),
relative branching `out_deg/(max_out_deg+1)`, and normalized `inter_arrival` gap.
These capture cascade shape and reply speed — strong rumor signals.

## 3. Richer graph-level features (6 → 12), all derived
Added: mean response delay, timing dispersion (std), peak branching,
unique-user ratio, structural virality `max_depth/N`, and direct-reply fraction.

## 4. Cross-attention fusion (biggest architectural gain)
- **Was:** flat `concat(hp, hs, glob)` → MLP.
- **Now:** propagation and content vectors are projected to a shared space and
  passed through a small **multi-head cross-attention + gated residual** so
  "how it spread" and "what it said" interact before classification. Graph-level
  features get their own encoder branch.

## 5. Imbalance-aware training (no new data)
- **Inverse-frequency class weights** computed per training fold and combined
  with lighter label smoothing (0.1 → 0.05).
- Optional **focal loss** (`use_focal=True`) to focus on hard/minority classes.

## 6. Regularization tuned
- Classifier dropout **0.5 → 0.3** (0.5 was under-fitting the fused head).
- Everything else (AdamW, cosine warm restarts, grad clipping, early stop on
  Macro-F1, 5-fold CV) kept.

## Notes
- Delete the `cache/` folder if you switch encoders (filenames are model-tagged,
  so this is handled automatically for the default cache location).
- First run downloads the encoder (~500 MB) once, then caches embeddings.

## Rough expected impact (Twitter15/16)
Domain encoder + mean pooling (2–5%) · cross-attention fusion (1–3%) ·
class-weighted loss (higher Macro-F1, better minority classes) ·
richer features (1–2%). Gains stack but overlap; validate with the built-in
5-fold CV.
