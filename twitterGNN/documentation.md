# twitterGNN: Complete Project Documentation

This document describes the repository as it exists in the workspace. The
active implementation is the Python code in the project root. Older README
files, `update/`, and `backup_20260824_140050/` are included for history or
installation purposes and are not all authoritative for the current model.

## 1. Project Purpose

twitterGNN classifies a Twitter information cascade into four classes:

1. Non-Rumor (`0`)
2. False Rumor (`1`)
3. True Rumor (`2`)
4. Unverified (`3`)

Each sample is an event represented by a source tweet and its propagation
tree. The model combines three kinds of evidence:

- Source-post language: a mean-pooled Twitter-domain transformer embedding.
- Propagation behavior: a graph neural network over structural and timing
	features for every node in the cascade.
- Whole-cascade statistics: twelve graph-level measurements.

The active launcher can run three propagation backbones with the same inputs:

- `gcn`: bidirectional graph convolution.
- `gat`: bidirectional graph attention.
- `hybrid`: an adaptive per-node blend of GCN and GAT, called ASAG.

The important dataset limitation is that the supplied Twitter15/Twitter16
release contains source-post text, but not the text of reply tweets. Reply
nodes therefore contribute identity, timing, and tree-structure information,
not transformer text embeddings.

## 2. Repository Layout

### Active root Python files

| File | Role |
|---|---|
| `main.py` | Interactive training launcher. Selects dataset and backbone, loads data and embeddings, creates five folds, trains, and prints metrics. |
| `data_loader.py` | Parses labels, source text, and tree files; creates `RumorEvent` objects; computes embeddings and engineered features; pads samples; creates loaders and folds. |
| `model.py` | Defines DropEdge, GCN, GAT, ASAG hybrid layers, bidirectional propagation, fusion, and the final classifier. |
| `trainer.py` | Defines losses, metrics, epoch execution, early stopping, optimizer/scheduler setup, and cross-validation. |
| `experimentRunner.py` | Separate command-line generational hyperparameter search with caching, resumable trial records, fidelity ramping, and confirmation runs. |
| `selftest.py` | Data-free forward/backward smoke test for all three backbones. |
| `apply_update.py` | Installer that backs up selected root files and copies the hybrid implementation from `update/`. |
| `context.py` | Utility that scans a project and generates a machine-readable `context.txt` snapshot. |

### Data and generated directories

| Path | Role |
|---|---|
| `data/Twitter15/` | Dataset: `label.txt`, `source_tweets.txt`, and cascade files under `tree/`. |
| `data/Twitter16/` | Same layout for the Twitter16 split. |
| `cache/` | Locally cached transformer embeddings. It is ignored by Git. |
| `update/` | Installer payload. Its `main.py`, `model.py`, `trainer.py`, and `selftest.py` are identical to the active root copies. |
| `backup_20260824_140050/` | Previous root snapshot. It is the older GCN-only implementation. |
| `__pycache__/` | Python bytecode generated at runtime; not project logic. |

### Documentation, configuration, and history

- `README.md`: older beginner-oriented description. It still describes the
	previous BERT-per-node, two-layer, flat-fusion design in several places.
- `README_HYBRID.md`: description of the ASAG upgrade and hardcoded settings.
- `UPGRADES.md`: rationale for source RoBERTa, richer features, fusion, and
	imbalance handling.
- `UniqueImplementations.md`: maps claimed distinctive components to code.
- `playBook.md`: educational tutorial about BERT, graphs, GCNs, and training.
	Its model description is partly older than the active implementation.
- `presentationScript.md`: presentation notes and expected explanations.
- `README.txt` and `data/README.txt`: upstream dataset format and references.
- `pyproject.toml`: project metadata and package dependencies.
- `requirements.txt`: pip-install dependency list, including `sentencepiece`
	and `emoji` for some transformer tokenizers.
- `uv.lock`: locked dependency resolution for the uv workflow.
- `.python-version`: requests Python 3.14 locally, while `pyproject.toml`
	declares Python 3.11 or newer.
- `.gitignore`: excludes datasets, caches, environments, logs, and generated
	experiment output.
- `tree.ps1` and `tree.bat`: Windows directory-tree report generators.
- `tree.txt`: generated tree listing.
- `context.txt`: generated historical AI context snapshot.
- `claude.txt`: historical assistant/project discussion, not executable code.
- `development_changes.doc` and `progressLogs.doc`: binary historical notes.
- `data.zip`: packaged dataset archive.

## 3. Dataset Representation

For each selected dataset, `load_dataset(data_dir, dataset_name)` expects:

```text
data/
	Twitter15/ or Twitter16/
		label.txt
		source_tweets.txt
		tree/
			<event_id>.txt
```

`label.txt` maps an event/source ID to a label. The parser accepts tab-separated
records and `label:event_id`-style records. `source_tweets.txt` maps a tweet ID
to source text. A tree line has the current Twitter format:

```text
['user_id', 'tweet_id', 'delay_minutes']->['user_id', 'tweet_id', 'delay_minutes']
```

The left node is the parent and the right node is its child. The root is
identified by the special `ROOT` parent marker. The parser also retains a
fallback for an older index/time/text format.

### `RumorEvent`

`RumorEvent` is the raw per-event container with:

- `eid`: event/source identifier.
- `label`: integer class.
- `posts`: text list indexed by node. In the current data, normally only
	`posts[0]` has source text.
- `edges`: `(parent_index, child_index)` directed relationships.
- `node_times`: post delay in minutes for each node.
- `node_uids`: user IDs for each node.

`__repr__` prints a readable event summary.

## 4. `data_loader.py`

This module is the boundary between files and tensors.

### Constants and label helpers

- `LABEL_STR_TO_INT` maps aliases such as `nr`, `fr`, `tr`, and `ur` to four
	integer classes.
- `CLASS_NAMES` contains display names.
- `NUM_CLASSES = 4`.
- `STRUCT_FEAT_DIM = 16` and `GLOBAL_FEAT_DIM = 12` define the feature widths.

### Parsing functions

- `_parse_label_file(path)` reads labels, skips blank or malformed records, and
	returns `{event_id: integer_label}`.
- `_parse_tree_file(path, tweet_texts=None)` safely evaluates the tuple-like
	node records using `ast.literal_eval`, deduplicates nodes by tweet ID,
	creates integer node indices, and returns posts, edges, times, and user IDs.
	It falls back to the older tab-separated format when no text map is passed.
- `load_dataset(data_dir, dataset_name="Twitter15")` validates the dataset
	folders, reads labels and source text, parses matching tree files, skips
	missing or empty trees, and returns a list of `RumorEvent` objects.

### Transformer embedding functions

- `_mean_pool(last_hidden, attention_mask)` computes an attention-masked mean
	across tokens, avoiding padding tokens.
- `compute_bert_embeddings(events, ...)` loads a Hugging Face
	`AutoTokenizer` and `AutoModel`. By default it uses
	`cardiffnlp/twitter-roberta-base`, encodes only `event.posts[0]`, supports
	`mean` or `cls` pooling, runs in batches, moves results back to CPU, and
	optionally stores `{event_id: tensor(1, hidden_dim)}` in a pickle cache.
- `get_embedding_dim(bert_embeddings)` reads the transformer width from the
	first cached tensor instead of assuming a fixed encoder width.

The active default is mean-pooled RoBERTa, despite older documents calling the
branch BERT. The code is encoder-agnostic through the Hugging Face auto APIs.

### Structural and temporal features

`_build_features(times, edges, uids, n)` derives all graph inputs from the
tree. Invalid or negative times are clamped to zero. It builds children,
parents, out-degrees, BFS depths, subtree sizes, response delays, arrival
ranks, inter-arrival gaps, and repeated-user counts.

Each node receives sixteen features:

1. `log1p(time)`
2. time divided by maximum time
3. `log1p(depth)`
4. depth divided by maximum depth plus one
5. `log1p(out_degree)`
6. out-degree divided by node count
7. temporal arrival rank divided by node count
8. user repeat count divided by node count
9. leaf indicator
10. root indicator
11. `log1p(subtree_size)`
12. subtree size divided by node count
13. `log1p(response_delay_from_parent)`
14. response delay divided by maximum time
15. out-degree divided by maximum out-degree plus one
16. inter-arrival gap divided by maximum time

The same function returns twelve graph features:

1. `log1p(node_count)`
2. `log1p(max_time)`
3. `log1p(max_depth)`
4. edge count divided by node count
5. `log1p(breadth)`, where breadth is node count divided by max depth plus one
6. leaf fraction
7. `log1p(mean_response_delay)`
8. `log1p(time_standard_deviation)`
9. `log1p(max_out_degree)`
10. unique-user ratio
11. `max_depth / node_count`, used as a structural-virality proxy
12. direct-reply fraction

`np.nan_to_num` is the final guard against NaN or infinity entering the model.

### Dataset and split classes/functions

- `RumorDataset.__len__()` returns the number of events.
- `RumorDataset.__getitem__(idx)` truncates an event to `max_nodes` (default
	512), builds zero-padded node features and two zero-padded adjacency
	matrices, creates a boolean real-node mask, looks up the source embedding,
	and returns a dictionary with `x`, `adj_td`, `adj_bu`, `mask`, `src_bert`,
	`glob`, and `label`.
- `compute_class_weights(events, num_classes=4)` computes normalized inverse
	class-frequency weights. Weights are calculated from training events only
	when called by the launcher.
- `kfold_split(events, k=5, seed=42)` uses scikit-learn `StratifiedKFold` to
	preserve class proportions in each fold.
- `make_loaders(train_events, test_events, ...)` builds a shuffled training
	DataLoader and an unshuffled held-out DataLoader.

## 5. Exact Sample Tensor Contract

With batch size `B`, the default loader emits:

```text
x        : (B, 512, 16)       padded node structural features
adj_td   : (B, 512, 512)      parent-to-child adjacency
adj_bu   : (B, 512, 512)      child-to-parent adjacency
mask     : (B, 512)           true for real nodes
src_bert : (B, 768)           source-post transformer vector
glob     : (B, 12)            whole-cascade features
label    : (B,)               integer target
```

For a smaller transformer or a different `max_nodes`, the corresponding
dimensions change. The model receives the actual embedding width inferred from
the cache.

## 6. `model.py`

### `DropEdge`

`DropEdge.forward(adj)` randomly zeros adjacency entries during training at
the configured rate. It returns the original adjacency in evaluation mode or
when the rate is zero.

### `normalize_adjacency`

Adds self-loops and applies symmetric GCN normalization:

```text
A_tilde = A + I
A_norm  = D^(-1/2) A_tilde D^(-1/2)
```

It supports both one adjacency matrix and batched matrices and guards against
invalid inverse square roots.

### `GCNLayer`

`GCNLayer.forward(x, adj_norm)` performs normalized neighborhood aggregation,
a linear projection, a residual projection when widths differ, LayerNorm,
GELU, and dropout:

```text
output = Dropout(GELU(LayerNorm(adj_norm @ Linear(x) + residual(x))))
```

### `GATLayer`

`GATLayer.forward(x, adj)` performs dense masked multi-head graph attention.
The adjacency is a `0/1` mask; self-loops are added inside the layer. For each
head, additive source/destination scores are passed through LeakyReLU and
softmax over allowed neighbors. The weighted neighbor values are then
concatenated or averaged, followed by residual, LayerNorm, GELU, and dropout.

### `HybridGCNGATLayer` and ASAG

`HybridGCNGATLayer.forward(x, adj_norm, adj_raw)` runs both aggregators on the
same node input:

```text
h_gcn = adj_norm @ W_gcn(x)
h_gat = multi_head_attention(x, adj_raw)
g     = sigmoid(W_gate([h_gcn || h_gat]))
h     = g * h_gat + (1 - g) * h_gcn
output = Dropout(GELU(LayerNorm(h + residual(x))))
```

The gate is per node and per output channel. `g` near zero favors the
degree-normalized structural branch; `g` near one favors selective attention.
The mean gate is saved in `last_gate` for the self-test or later diagnostics.

### `AttentionPooling`

`AttentionPooling.forward(H, mask)` scores every node, masks padding nodes,
normalizes the scores with softmax, and computes a weighted sum. This converts
node representations into one cascade vector while allowing important nodes
to receive more weight than simple averaging.

### `BiPropagation`

`BiPropagation` owns two independent three-layer stacks:

- Top-down stack over `adj_td`.
- Bottom-up stack over `adj_bu`.

`_call(...)` dispatches the correct adjacency arguments for GCN, GAT, or
hybrid layers. `_one_direction(...)` applies DropEdge, normalizes adjacency
when needed, expands the root node feature to every node, runs three layers,
and attention-pools the final node states. Layer two receives
`[layer1_output || root_feature]`, so the source context is injected into every
node at that stage. `forward(...)` concatenates top-down and bottom-up pooled
vectors, producing `(B, 2 * out_dim)`, normally `(B, 256)`.

`BiGCN = BiPropagation` is a backward-compatible name. It does not create a
separate implementation.

### `CrossAttentionFusion`

`CrossAttentionFusion.forward(hp, hs)` stacks the propagation vector and
source-content vector as a two-token sequence. Multi-head self-attention lets
the two tokens interact. A sigmoid gate controls the residual attention
update, LayerNorm stabilizes it, and the two refined tokens are flattened into
one vector.

### `ICPBGCN`: complete classifier

`ICPBGCN.forward(x, adj_td, adj_bu, src_bert, glob, mask)` performs:

1. Zero masking of padded node features and adjacency entries.
2. Projection of 16 node features to `proj_dim=64`.
3. Bidirectional three-layer propagation with the selected backbone.
4. Projection of the 256-wide propagation vector to `fusion_dim=256`.
5. Projection of the 768-wide source embedding to 256.
6. Two-token gated cross-attention between propagation and content.
7. Projection of 12 graph statistics to `fusion_dim / 2 = 128`.
8. Concatenation of the two 256-wide fusion tokens and the 128-wide global
	 vector, giving 640 classifier inputs.
9. MLP classifier: `640 -> 256 -> 4` with LayerNorm, GELU, and dropout.

The return value is four unnormalized logits. Softmax is implicit in the loss
and is not applied inside the model.

`ICPBGAT = ICPBGCN` and `ICPHybrid = ICPBGCN` are convenience aliases. The
actual behavior is selected by the constructor's `gnn_type` argument.

## 7. `trainer.py`

- `FocalLoss.forward(logits, target)` computes weighted cross-entropy, optional
	label smoothing, and focal modulation. The normal launcher uses weighted
	cross-entropy by default (`use_focal=False`).
- `build_criterion(...)` chooses `FocalLoss` or `CrossEntropyLoss` and moves
	class weights to the selected device.
- `compute_metrics(y_true, y_pred)` reports accuracy, macro-F1, and one F1
	value for every class.
- `format_metrics(metrics)` creates the console summary string.
- `_run_epoch(...)` moves one batch to the device, calls the model, computes
	loss, optionally backpropagates, clips gradients, steps the optimizer, and
	collects predictions.
- `train_fold(...)` creates AdamW, cosine warm restarts, and the criterion;
	trains up to the epoch limit; tracks the best validation Macro-F1; stops
	after the patience limit; and restores the best model state.
- `cross_validate(...)` creates a fresh `ICPBGCN` for every fold, passes
	`gnn_type` through, trains each fold, and returns mean and standard
	deviation for every metric.
- `evaluate(...)` is a standalone classification-report helper. It exists but
	is not called by the normal `main.py` path.

Default root training uses AdamW, weight decay `1e-4`, gradient clipping `1.0`,
label smoothing `0.05`, class weights, cosine warm restarts, 5 folds, up to
200 epochs, and patience 25 from `main.py`.

## 8. `main.py`: Normal Execution Path

Run:

```text
python main.py
```

The exact sequence is:

1. `_prompt_choice` asks for Twitter15 or Twitter16.
2. `_prompt_choice` asks for GCN, GAT, hybrid ASAG, or all three.
3. `Config` supplies hardcoded dimensions and optimization settings.
4. The program selects CUDA when available, otherwise CPU.
5. `load_dataset` constructs raw events.
6. A cache path is formed from dataset, transformer name, and pooling mode.
7. `compute_bert_embeddings` encodes source posts once. When comparing
	 backbones, all three share these cached vectors.
8. `get_embedding_dim` obtains the actual content width.
9. `_run_backbone` calls `kfold_split`, creates loaders for every fold, and
	 computes fold-specific class weights.
10. `cross_validate` creates and trains a new model for each fold.
11. The launcher prints accuracy and Macro-F1 for each selected backbone and,
		for comparisons, differences relative to GCN and the best Macro-F1.

`_run_backbone` uses batch 128 and learning rate `5e-4` for GCN, and batch 64
and learning rate `3e-4` for both GAT and hybrid. GAT/hybrid use four heads.

## 9. Actual Architecture Diagram

```mermaid
flowchart TD
		A[label.txt + source_tweets.txt + tree files] --> B[load_dataset]
		B --> C[RumorEvent: source text, nodes, times, users, edges, label]
		C --> D[compute_bert_embeddings: source post only]
		D --> E[Cached source embedding: B x 768]
		C --> F[RumorDataset __getitem__]
		F --> G[16 node structural/time features]
		F --> H[Top-down and bottom-up adjacency]
		F --> I[12 global cascade features]
		F --> J[512-node padding and boolean mask]
		G --> K[Feature projection: 16 -> 64]
		H --> L[DropEdge during training]
		K --> M[Top-down 3-layer propagation]
		K --> N[Bottom-up 3-layer propagation]
		L --> M
		L --> N
		M --> O[Attention pooling]
		N --> P[Attention pooling]
		O --> Q[Concatenate: 256]
		P --> Q
		Q --> R[Propagation projection: 256 -> 256]
		E --> S[Content projection: 768 -> 256]
		R --> T[Two-token gated cross-attention]
		S --> T
		I --> U[Global projection: 12 -> 128]
		T --> V[Concatenate: 256 + 256 + 128 = 640]
		U --> V
		V --> W[MLP classifier]
		W --> X[Four logits: non-rumor, false, true, unverified]
		X --> Y[Cross-entropy or focal loss]
		Y --> Z[Backward pass, AdamW, gradient clipping]
```

Inside each propagation stack, the active operator is one of:

```text
GCN:    normalized adjacency aggregation
GAT:    masked multi-head neighbor attention
Hybrid: GCN aggregation + GAT aggregation -> learned ASAG gate -> blend
```

Top-down and bottom-up stacks are independent, and both use root augmentation
before their second layer. Their pooled outputs are then combined before text
fusion. The graph-level branch bypasses message passing but joins the other
branches immediately before the classifier.

## 10. `experimentRunner.py`

This is an alternative non-interactive search program, not the path launched by
`main.py`. Its intended command is:

```text
python experimentRunner.py --dataset Twitter15
```

### Search and utility functions

- `Config` stores a trial's encoder, pooling, sequence length, node cap,
	batch size, widths, regularization, learning rate, and loss settings.
- `_clip` bounds a numeric value.
- `_perturb_choice` moves a discrete option at most one position from a base.
- `sample_config` creates either a fully random configuration or a locally
	perturbed child around an elite configuration.
- `config_id` hashes a configuration into a short stable ID.
- `Tee.write`, `flush`, `isatty`, `fileno`, and properties `encoding` and
	`errors` mirror console output into a log file.
- `set_seed` seeds Python, NumPy, PyTorch, CUDA, and deterministic cuDNN mode.
- `safe_tag` makes filesystem-safe model tags.
- `_event_value` reads the first available named event attribute.
- `source_fingerprint` hashes event IDs and attempted source-text fields.
- `embedding_cache_path` builds a cache name keyed by dataset, encoder,
	pooling, sequence length, and fingerprint.
- `metric` reads a metric under one of several compatible names.

### Trial execution and persistence

- `run_trial` creates a log, computes/reuses embeddings, makes stratified
	folds and loaders, trains with `cross_validate`, and returns a JSON-ready
	result record.
- `make_failed_result` converts an exception into a persistent failed-trial
	record with traceback.
- `load_trials` reads `trials.json`, tolerating missing or invalid files.
- `save_trials` atomically writes JSON and regenerates a CSV ledger.
- `_score` safely converts a score to a sortable float.
- `completed_ids`, `completed`, and `rank` filter and order trial records.
- `best_config_per_base_id` retains the best observed result per configuration.
- `print_leaderboard` prints the current ranked results.
- `fidelity_for_generation` ramps epochs, folds, and patience from minimum to
	maximum values.
- `StopSearch` is the internal exception for time, trial, or generation caps.
- `run_batch` skips completed trials unless rerun is requested, seeds each
	trial, executes it, persists the result, and keeps going after ordinary
	failures.

### Confirmation and CLI

- `run_confirmation` retrains the top configurations at maximum fidelity over
	multiple seeds.
- `write_confirmed_best` averages confirmation metrics and writes
	`CONFIRMED_BEST.json` and `CONFIRMED_BEST.txt`.
- `parse_args` defines dataset, encoder, search-size, fidelity, convergence,
	device, and output options.
- `select_device` validates or automatically selects CPU/CUDA.
- `main` loads events, resumes generation state, performs wide random search,
	breeds elite children, injects fresh random configurations, periodically
	confirms winners, and stops on convergence or configured caps.

Important current behavior: `run_trial` calls `cross_validate` without a
`gnn_type` argument, so it uses the trainer default `"gcn"`. The search space
does not search the GAT or hybrid backbones even though the normal launcher can
run them. It searches hyperparameters around the GCN path.

## 11. `selftest.py`

`check(gnn_type)` builds an `ICPBGCN` with synthetic tensors, creates a small
tree and mask, checks that logits have shape `(6, 4)`, performs a backward
pass, counts parameters, and prints the hybrid layer's mean ASAG gate when
applicable. `main()` runs `check` for `gcn`, `gat`, and `hybrid`.

This verifies model wiring without downloading data or a transformer. It does
not verify dataset parsing, embedding downloads, full training, or accuracy.

## 12. `apply_update.py` and Snapshots

`apply_update.py` is an installer, not part of inference or training. Its
functions are:

- `main()` parses `--dest` and `--dry-run`.
- It checks for the `update/` payload, optionally asks before installing into
	an unrecognized folder, backs up existing `model.py`, `trainer.py`, and
	`main.py` into a timestamped folder, and copies four files from `update/`.

`data_loader.py` is deliberately unchanged by the installer. The active root
files and `update/` payload currently have matching hashes. The
`backup_20260824_140050/` files have different hashes and represent the prior
GCN-only implementation.

## 13. `context.py` and Tree Scripts

`context.py` creates an AI-oriented snapshot rather than documenting model
behavior. `human_size` formats byte counts; `file_sha1` hashes binary files;
`classify` labels paths as text, binary, or unknown; `is_excluded_dir` and
`is_sample_dir` control traversal; `read_text` reads a capped preview;
`count_lines` counts lines; `build_tree` writes a directory tree; and
`dump_contents` writes text contents, binary metadata, and sampled dataset
previews. `main()` parses the root/output arguments and writes `context.txt`.

`tree.ps1` and `tree.bat` are simpler Windows alternatives. Both skip common
generated folders, limit dataset listings, and write `tree.txt`.

## 14. What the Project Produces

The normal training path prints fold metrics and aggregate accuracy/F1 values
to the console. It does not save a trained model checkpoint, prediction file,
confusion matrix, or final reusable inference artifact. The experiment runner
does save trial logs, JSON/CSV ledgers, generation state, and confirmed metric
summaries, but it also does not save a winning model checkpoint.

## 15. Important Accuracy and Reproducibility Notes

- `main.py` stores seed 42 in `Config`, but the normal launcher does not call a
	seed-setting function before training. Initialization, dropout, DropEdge,
	and DataLoader shuffling can therefore vary between runs.
- The experiment runner does seed trials, but its `source_fingerprint` looks
	for `source_text`, `text`, or `source_tweet`; `RumorEvent` exposes source
	text through `posts`. Its fingerprint can therefore omit source text and
	reuse an embedding cache after text changes.
- The loader writes `adj_td[parent, child] = 1` and `adj_bu[child, parent] = 1`.
	GCN normalization is effectively insensitive to direction after the matrix
	is treated as a graph, but GAT interprets each row as the node attending to
	its columns. The direction names should therefore be treated carefully when
	analyzing GAT behavior.
- Cascades larger than `max_nodes` are truncated. With the default 512, nodes
	and edges beyond that prefix are not represented in a sample.
- Source embeddings are cached before cross-validation and are not fine-tuned
	during classifier training; only the GNN, projections, fusion, and head are
	trained.
- The held-out fold is used for early stopping and reported as validation/test
	metrics. There is no separate untouched test split in the normal launcher.
- Older documentation may say every post has a BERT vector, use `[CLS]`, use
	two GCN layers, or use flat concatenation. Those statements describe an
	earlier design, not the active root code.

## 16. One-Sentence End-to-End Summary

Raw Twitter15/Twitter16 labels, source text, and propagation trees are parsed
into events; source posts become cached transformer vectors while tree nodes
become engineered structural tensors and directional adjacency matrices; a
three-layer bidirectional GCN, GAT, or ASAG hybrid extracts propagation
evidence; gated attention combines it with source semantics and graph summary
features; and a four-logit MLP is trained with stratified five-fold
cross-validation to classify the rumor event.
