# TwitterGNN — Deployment & Visualization Application

A separate deployment and visualization app for the **TwitterGNN** college minor project.
The trained model is NOT modified — this app imports it as-is for inference.

---

## Project Overview

| Item | Detail |
|------|--------|
| **Training dataset** | Twitter15 |
| **Demonstration dataset** | Twitter16 |
| **Model** | HYBRID GCN + GAT (ASAG — Adaptive Structural-Attentional Gate) |
| **Text encoder** | `cardiffnlp/twitter-roberta-base` |
| **Best checkpoint** | `best_hybrid_fold1.pth` (Acc 0.8423, Macro-F1 0.8431) |
| **Classes** | Non-Rumor · False Rumor · True Rumor · Unverified |

---

## Architecture

```
Source Tweet
     ↓
Twitter-RoBERTa (768-D, mean pooling)
     ↓
Propagation Tree → Node Structural Features (16-D each)
     ↓
Bidirectional ASAG layers (Top-Down + Bottom-Up)
  GCN branch: symmetric-normalised neighbourhood averaging
  GAT branch: multi-head masked graph attention
  ASAG gate:  per-node learned blend of GCN + GAT
     ↓
Attention Pooling → 256-D propagation representation
     ↓
Gated Cross-Attention (propagation ↔ content)
     +
Global cascade features (12-D)
     ↓
MLP → 4-class softmax
```

---

## Folder Structure

```
twitterGNN-deploy/
├── backend/
│   ├── main.py            # FastAPI application
│   ├── model_loader.py    # Loads GNN + RoBERTa once at startup
│   ├── inference.py       # Event loading + inference pipeline
│   ├── preprocess.py      # Imports original training code (no copy)
│   ├── requirements.txt
│   └── test_inference.py  # Standalone test script
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── index.css
        ├── main.jsx
        └── components/
            ├── EventSelector.jsx
            ├── EventDetails.jsx
            ├── PredictionCard.jsx
            ├── ConfidenceChart.jsx
            ├── PropagationGraph.jsx
            ├── GraphStatistics.jsx
            ├── ModelPipeline.jsx
            ├── LoadingState.jsx
            └── ErrorState.jsx
```

> **Original training project** is at `../twitterGNN/` (sibling directory).
> `preprocess.py` adds it to `sys.path` — nothing is copied or duplicated.

---

## Checkpoint Location

The checkpoint must be at:

```
../twitterGNN/best_hybrid_fold1.pth
```

i.e. the original training directory. Do NOT move or copy it.

---

## Installation — Backend

```bash
cd backend
pip install -r requirements.txt
```

Requirements: FastAPI, uvicorn, torch, transformers, networkx, numpy, scipy

---

## Installation — Frontend

```bash
cd frontend
npm install
```

---

## Starting the Backend

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The first startup takes ~30s to load RoBERTa. After that, inference is fast.

---

## Starting the Frontend

```bash
cd frontend
npm run dev
```

Open http://localhost:3000

---

## How Twitter16 Events Are Loaded

The backend reads from `../twitterGNN/data/Twitter16/`:

- `label.txt` — event IDs and ground-truth class labels
- `source_tweets.txt` — source tweet texts keyed by tweet ID
- `tree/<eid>.txt` — propagation tree per event

Only events that have a corresponding tree file are exposed via the API.

---

## How Inference Works

1. Parse the tree file to get `posts`, `edges`, `node_times`, `node_uids`
2. Encode the source post with Twitter-RoBERTa (attention-masked mean pooling)
3. Build 16-dim structural node features using `_build_features()`
4. Build top-down and bottom-up adjacency matrices
5. Compute 12-dim global cascade features
6. Forward pass through ICPBGCN (gnn_type="hybrid")
7. Softmax over 4 classes → probabilities and prediction

---

## How Graph Visualization Works

The frontend receives:

```json
{
  "graph": {
    "nodes": [{"id":"0","depth":0,"relative_time":0.0,"is_source":true,"out_degree":5}],
    "edges": [{"source":"0","target":"1"}]
  }
}
```

An SVG-based renderer draws the propagation tree using a BFS layered layout.
- Source node is coloured by prediction class
- Hover each node for depth, timing, and degree information
- Zoom and pan controls available

---

## ASAG Gate Values

The HYBRID model exposes `last_gate` from each `HybridGCNGATLayer`.
These are **honest** scalar mean gate values per layer:

- gate → 1.0: the model trusted GAT attention for this layer
- gate → 0.0: the model trusted GCN structural averaging

These are real model outputs from trained weights. No fabricated attention scores are shown.

---

## The Four Classes

| Index | Class | Meaning |
|-------|-------|---------|
| 0 | Non-Rumor | Verified factual information |
| 1 | False Rumor | Confirmed false information |
| 2 | True Rumor | Confirmed true rumor |
| 3 | Unverified | Cannot be verified |

---

## API Endpoints

```
GET  /api/health              Server health + device info
GET  /api/events              List all Twitter16 events with ground-truth labels
GET  /api/events/{event_id}   Event metadata + graph (no inference)
POST /api/predict/{event_id}  Full GNN inference result
```

Swagger UI available at: http://localhost:8000/docs

---

## Limitations

1. **Cross-dataset generalization**: The model was trained on Twitter15 and demonstrated on Twitter16. Accuracy on Twitter16 is not guaranteed to match Twitter15 cross-validation results.
2. **No reply text**: The dataset contains no reply tweet text. All propagation nodes use structural/temporal features only.
3. **Ground-truth labels**: Twitter16 labels are shown separately as "Dataset Ground Truth" and are never mixed with model predictions.
4. **Node importance**: True per-node attention weights are not stored by the trained model. Only layer-level mean ASAG gate values are exposed.
5. **Checkpoint dependency**: The original `twitterGNN/` directory must remain as a sibling folder (the backend imports from it directly).
