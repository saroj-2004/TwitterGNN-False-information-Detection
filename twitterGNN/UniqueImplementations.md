# Unique Implementation Components

This guide maps the original codebase components to their exact implementations.
Each item includes a short description and direct links to the relevant code locations.

## 1. Source-only Twitter transformer semantics
- Description: The dataset only provides text for the source tweet, so the model encodes only the source post as the transformer-based content branch.
- Implementation:
  - [Dataset text semantics and explanation](./data_loader.py#L1)
  - [`compute_bert_embeddings()` source-post encoder](./data_loader.py#L300)
- Notes: reply nodes do not carry text in Twitter15/16, so the transformer branch encodes only the root/source post.

## 2. 16-dimensional structural-temporal node encoding
- Description: Each cascade node is represented by a 16-dimensional engineered feature vector capturing timing, depth, degree, subtree size, response delay, and related propagation signals.
- Implementation:
  - [`STRUCT_FEAT_DIM = 16`](./data_loader.py#L78)
  - [`_build_features()` node feature builder](./data_loader.py#L378)
- Notes: this is the structural-temporal node encoding used as GCN input.

## 3. Bidirectional GCN propagation learning
- Description: A bidirectional graph convolutional network processes propagation structure in both top-down and bottom-up directions, with root augmentation and attention pooling.
- Implementation:
  - [`class BiGCN` definition](./model.py#L111)
- Notes: the model learns propagation features from the cascade graph, not from reply text.

## 4. 12-dimensional whole-cascade representation
- Description: Graph-level cascade statistics are encoded into a 12-dimensional feature vector and fused with propagation and content representations.
- Implementation:
  - [`GLOBAL_FEAT_DIM = 12`](./data_loader.py#L79)
  - [`self.glob_proj` graph-level encoder](./model.py#L210)
- Notes: these whole-cascade features summarize size, timing, breadth, user diversity, and structural virality.

## 5. Two-token gated cross-attention fusion
- Description: The propagation vector and the source-post content vector form a 2-token sequence that undergoes gated multi-head self-attention, then the refined tokens are concatenated.
- Implementation:
  - [`class CrossAttentionFusion` definition](./model.py#L147)
  - [Usage in `ICPBGCN`](./model.py#L214)
- Notes: this fusion lets propagation and content interact directly before classification.

## How to use
Open this file in VS Code and click any link to jump to the implementation in the code.
If your editor supports line anchors, the links will navigate to the exact code location.