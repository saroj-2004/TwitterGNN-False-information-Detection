# ICP-BGCN - Python Implementation

Implementation of "Integrating Message Content and Propagation Path for
Enhanced False Information Detection Using Bidirectional Graph Convolutional
Neural Networks" (Hu et al., Applied Sciences 2025).

This repo trains a model to classify rumor events on Twitter datasets. Each
event is a thread: a source tweet plus replies. The model combines:

1) Text meaning from BERT (turns text into numeric vectors)
2) Propagation structure from a bidirectional graph convolutional network (GCN)

The final prediction is one of 4 classes:
Non-Rumor, False Rumor, True Rumor, Unverified.

-------------------------------------------------------------------------------

## Quick answers (beginner-friendly)

### Is BERT embeddings text-to-number conversion?
Yes. BERT converts each post into a 768-dimensional vector. This vector is a
numeric summary of the text meaning. In this code we keep the [CLS] token vector
as the embedding for each post.

### Does the graph show nodes and how info spreads?
Yes. Each node is a post in the thread. A directed edge goes from parent post
to child reply. Top-Down edges follow source -> replies, Bottom-Up edges reverse
that direction.

### Where is the GCN implemented?
In [model.py](model.py), inside `GCNLayer`, `BiGCN`, and `ICPBGCN`.
The `BiGCN` class runs two GCNs (top-down and bottom-up) over the propagation
graph. `ICPBGCN` then fuses the graph feature with the source-post BERT vector.

-------------------------------------------------------------------------------

## Architecture overview

```
Source post + replies
                      |
                      v  BERT (bert-base-uncased)
Node feature matrix X  (N x 768)
                      |
                      |-- Top-Down GCN --> H_TD (N x 128) --\
                      |                                     |-- MeanPool --> hp (256,)
                      |-- Bottom-Up GCN --> H_BU (N x 128) --/
                                                                                                                                                                               |
Source post BERT [CLS] ------------------------> S (768,)
                                                                                                                                                                               |
                                                                                                                                     concat(hp, S) -> FC -> Softmax -> label
```

Each GCN direction runs 2 layers with:
- DropEdge (randomly drops edges during training)
- Root-node feature augmentation (the source post features are injected into
       each layer to strengthen the original rumor content)

-------------------------------------------------------------------------------

## File guide

| File | Purpose |
|------|---------|
| main.py | Menu-driven entry point: loads data, runs BERT, k-fold CV, prints results |
| data_loader.py | Parse dataset, build graphs, compute BERT embeddings, loaders |
| model.py | DropEdge, BiGCN, ICPBGCN (model definition) |
| trainer.py | Training loop, early stopping, metrics, cross-validation |
| requirements.txt | Python dependencies |

-------------------------------------------------------------------------------

## How the data flows

1) `python main.py` opens a small menu first
2) You choose the dataset and training settings
3) `load_dataset()` reads `label.txt` and each `tree/<eid>.txt` file
4) `compute_bert_embeddings()` encodes each post with BERT
5) `RumorDataset` pads the node features and adjacency matrices
6) `BiGCN` extracts graph-based propagation features
7) `ICPBGCN` fuses graph features + source-post BERT embedding
8) The classifier predicts one of 4 rumor categories

-------------------------------------------------------------------------------

## Where each step lives in code

### Dataset parsing and graph construction
- `load_dataset()` and `_parse_tree_file()` in [data_loader.py](data_loader.py)
- Graph edges built as adjacency matrices in `RumorDataset.__getitem__()`

### BERT text embeddings
- `compute_bert_embeddings()` in [data_loader.py](data_loader.py)
- Uses HuggingFace `BertTokenizer` and `BertModel`
- Caches embeddings to a .pkl file for faster re-runs

### GCN layers and propagation features
- `GCNLayer` and `BiGCN` in [model.py](model.py)
- `BiGCN` runs a 2-layer GCN in two directions:
       - Top-Down (source -> replies)
       - Bottom-Up (replies -> source)
- Outputs are mean-pooled to form the propagation vector `hp`

### Fusion and classification
- `ICPBGCN.forward()` in [model.py](model.py)
- Concats `hp` with the source post embedding `S`
- Linear layer outputs class logits

### Training and evaluation
- `train_fold()` and `cross_validate()` in [trainer.py](trainer.py)
- Early stopping based on validation loss
- Metrics: Accuracy, per-class F1, Macro-F1

-------------------------------------------------------------------------------

## Setup

```bash
pip install -r requirements.txt
```

GPU is strongly recommended for BERT encoding. Training the GCN itself is fast
on CPU once embeddings are cached.

-------------------------------------------------------------------------------

## Dataset format

Download Twitter15 / Twitter16 from the source referenced in the paper and
arrange as:

```
data/
       Twitter15/
              label.txt
              tree/
                     12345.txt
                     ...
```

### label.txt format
```
123456789    non-rumor
987654321    false
```

### tree/<eid>.txt format (one line per parent->child relation)
```
0:0    none:none    uid0:uid0    source post text here
0:1    1234:5678    uid0:uid1    first reply text here
1:2    5678:6789    uid1:uid2    reply to reply text here
```

Columns:
1) parent_idx:child_idx (root has parent==child==0)
2) parent_time:child_time
3) parent_userid:child_userid
4) post text

Alternative separator supported: `0->1`.

-------------------------------------------------------------------------------

## Usage

Run the project with:
```bash
python main.py
```

The launcher shows a menu after startup:
1. Twitter15 with paper defaults
2. Twitter16 with paper defaults
3. Custom settings
4. Exit

The default classifier dropout is now `0.2`, which matches the paper setting.

-------------------------------------------------------------------------------

## Paper hyperparameters

| Parameter | Value |
|-----------|-------|
| Hidden dim | 64 |
| Epochs | 200 |
| Batch size | 128 |
| Learning rate | 0.0005 |
| Dropout | 0.2 |
| DropEdge | 0.2 |
| Optimizer | Adam |
| CV folds | 5 |
| Early-stop patience | 10 |
| BERT | bert-base-uncased |

-------------------------------------------------------------------------------

## Expected results (from paper)

| Dataset | Accuracy | Macro-F1 |
|---------|----------|----------|
| Twitter15 | 89.7% | - |
| Twitter16 | 91.7% | - |
| Pheme | 84.4% | - |
| SemEval-17 | 78.5% | 79.2% |
