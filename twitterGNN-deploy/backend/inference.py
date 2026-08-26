"""
inference.py
============
Phase 4 — Core inference engine.

Loads Twitter16 events and produces structured inference results for one event:
  - Source tweet text
  - Real propagation graph (nodes + edges from the tree file)
  - Graph statistics
  - Softmax probabilities from the trained HYBRID model
  - Ground-truth label (if available from label.txt)
"""

import os
import logging
from typing import Dict, List, Optional, Any

import numpy as np
import torch

from preprocess import (
    _parse_label_file,
    _parse_tree_file,
    _build_features,
    _mean_pool,
    CLASS_NAMES,
    STRUCT_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    _TRAINING_ROOT,
)
from model_loader import get_gnn_model, get_roberta, get_device

logger = logging.getLogger(__name__)

# ── Dataset path ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(_TRAINING_ROOT, "data", "Twitter16")
LABEL_FILE = os.path.join(DATA_DIR, "label.txt")
SOURCE_TWEETS_FILE = os.path.join(DATA_DIR, "source_tweets.txt")
TREE_DIR = os.path.join(DATA_DIR, "tree")

MAX_NODES = 512

# ── Cached dataset metadata (loaded once) ─────────────────────────────────────
_labels: Optional[Dict[str, int]] = None
_source_tweets: Optional[Dict[str, str]] = None
_event_ids: Optional[List[str]] = None


def _load_metadata() -> None:
    global _labels, _source_tweets, _event_ids

    if _labels is not None:
        return  # already loaded

    if not os.path.isfile(LABEL_FILE):
        raise FileNotFoundError(f"label.txt not found at: {LABEL_FILE}")
    if not os.path.isdir(TREE_DIR):
        raise FileNotFoundError(f"tree/ directory not found at: {TREE_DIR}")

    _labels = _parse_label_file(LABEL_FILE)

    _source_tweets = {}
    if os.path.isfile(SOURCE_TWEETS_FILE):
        with open(SOURCE_TWEETS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t", 1)
                if len(parts) == 2:
                    _source_tweets[parts[0]] = parts[1]

    # Only keep events that have a tree file
    _event_ids = [
        eid for eid in _labels
        if os.path.isfile(os.path.join(TREE_DIR, f"{eid}.txt"))
    ]
    logger.info(f"Twitter16: {len(_event_ids)} events with tree files loaded.")


def get_event_list() -> List[Dict[str, Any]]:
    """Return list of {event_id, ground_truth_label, ground_truth_index}."""
    _load_metadata()
    result = []
    for eid in _event_ids:
        label_idx = _labels.get(eid, -1)
        result.append({
            "event_id": eid,
            "ground_truth_index": label_idx,
            "ground_truth_label": CLASS_NAMES[label_idx] if 0 <= label_idx < 4 else "Unknown",
        })
    return result


def get_event_meta(event_id: str) -> Dict[str, Any]:
    """
    Return event metadata + propagation graph structure WITHOUT running inference.
    """
    _load_metadata()
    if event_id not in _labels:
        raise ValueError(f"Event '{event_id}' not found in Twitter16 label.txt")

    tree_path = os.path.join(TREE_DIR, f"{event_id}.txt")
    if not os.path.isfile(tree_path):
        raise FileNotFoundError(f"Tree file not found: {tree_path}")

    posts, edges, node_times, node_uids = _parse_tree_file(
        tree_path, tweet_texts=_source_tweets
    )
    if not posts:
        raise ValueError(f"Event '{event_id}' tree is empty or malformed.")

    source_text = posts[0] if posts else ""
    n_real = min(len(posts), MAX_NODES)

    graph_data = _build_graph_json(posts, edges, node_times, n_real)
    stats = _compute_stats(edges, node_times, n_real)
    label_idx = _labels.get(event_id, -1)

    return {
        "event_id": event_id,
        "source_text": source_text,
        "ground_truth_index": label_idx,
        "ground_truth_label": CLASS_NAMES[label_idx] if 0 <= label_idx < 4 else "Unknown",
        "graph": graph_data,
        "statistics": stats,
    }


def run_inference(event_id: str) -> Dict[str, Any]:
    """
    Full inference pipeline for one Twitter16 event:
      1. Parse tree file
      2. Encode source text with RoBERTa (mean pooling)
      3. Build structural node features + global cascade features
      4. Build top-down / bottom-up adjacency matrices
      5. Forward pass through the trained HYBRID model
      6. Return structured result
    """
    _load_metadata()
    if event_id not in _labels:
        raise ValueError(f"Event '{event_id}' not found in Twitter16 label.txt")

    tree_path = os.path.join(TREE_DIR, f"{event_id}.txt")
    if not os.path.isfile(tree_path):
        raise FileNotFoundError(f"Tree file not found: {tree_path}")

    posts, edges, node_times, node_uids = _parse_tree_file(
        tree_path, tweet_texts=_source_tweets
    )
    if not posts:
        raise ValueError(f"Event '{event_id}' tree is empty or malformed.")

    source_text = posts[0] if posts else ""
    if not source_text.strip():
        raise ValueError(f"Event '{event_id}' has empty source text.")

    n_real = min(len(posts), MAX_NODES)
    device = get_device()

    # ── Step 2: RoBERTa embedding ──────────────────────────────────────────────
    tokenizer, roberta = get_roberta()
    enc = tokenizer(
        [source_text],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        out = roberta(**enc)
    src_bert = _mean_pool(out.last_hidden_state, enc["attention_mask"])  # (1, 768)

    # ── Step 3: Structural + global features ──────────────────────────────────
    feats, glob = _build_features(node_times, edges, node_uids, n_real)

    # ── Step 4: Adjacency matrices (padded to MAX_NODES) ──────────────────────
    x = torch.zeros(1, MAX_NODES, STRUCT_FEAT_DIM, device=device)
    x[0, :n_real] = torch.from_numpy(feats).to(device)

    adj_td = torch.zeros(1, MAX_NODES, MAX_NODES, device=device)
    adj_bu = torch.zeros(1, MAX_NODES, MAX_NODES, device=device)
    for p, c in edges:
        if p < n_real and c < n_real:
            adj_td[0, p, c] = 1.0
            adj_bu[0, c, p] = 1.0

    mask = torch.zeros(1, MAX_NODES, dtype=torch.bool, device=device)
    mask[0, :n_real] = True

    glob_t = torch.from_numpy(glob).unsqueeze(0).to(device)  # (1, 12)

    # ── Step 5: Forward pass ──────────────────────────────────────────────────
    model = get_gnn_model()
    with torch.no_grad():
        logits = model(x, adj_td, adj_bu, src_bert, glob_t, mask=mask)  # (1, 4)

    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    pred_idx = int(torch.argmax(logits, dim=-1).item())
    confidence = float(probs[pred_idx])

    # ── Step 6: Collect ASAG gate values (honest explainability) ──────────────
    gate_values = _collect_gate_values(model)

    # ── Build response ─────────────────────────────────────────────────────────
    label_idx = _labels.get(event_id, -1)
    graph_data = _build_graph_json(posts, edges, node_times, n_real)
    stats = _compute_stats(edges, node_times, n_real)

    return {
        "event_id": event_id,
        "source_text": source_text,
        "prediction": CLASS_NAMES[pred_idx],
        "prediction_index": pred_idx,
        "confidence": confidence,
        "probabilities": {
            name: round(float(p), 6)
            for name, p in zip(CLASS_NAMES, probs)
        },
        "ground_truth_index": label_idx,
        "ground_truth_label": CLASS_NAMES[label_idx] if 0 <= label_idx < 4 else "Unknown",
        "graph": graph_data,
        "statistics": stats,
        "explainability": gate_values,
    }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_graph_json(
    posts: List[str],
    edges: List[tuple],
    node_times: List[float],
    n_real: int,
) -> Dict[str, Any]:
    """Convert the raw tree data into a frontend-friendly graph dict."""

    # Compute depth via BFS
    from collections import deque
    children: List[List[int]] = [[] for _ in range(n_real)]
    for p, c in edges:
        if 0 <= p < n_real and 0 <= c < n_real:
            children[p].append(c)

    depth = [0] * n_real
    visited = [False] * n_real
    if n_real > 0:
        visited[0] = True
        dq = deque([0])
        while dq:
            u = dq.popleft()
            for v in children[u]:
                if not visited[v]:
                    visited[v] = True
                    depth[v] = depth[u] + 1
                    dq.append(v)

    nodes = []
    for i in range(n_real):
        t = node_times[i] if i < len(node_times) else 0.0
        try:
            t = float(t)
            if not np.isfinite(t) or t < 0:
                t = 0.0
        except Exception:
            t = 0.0
        nodes.append({
            "id": str(i),
            "depth": depth[i],
            "relative_time": round(t, 4),
            "is_source": (i == 0),
            "out_degree": len(children[i]),
        })

    graph_edges = [
        {"source": str(p), "target": str(c)}
        for p, c in edges
        if 0 <= p < n_real and 0 <= c < n_real
    ]

    return {"nodes": nodes, "edges": graph_edges}


def _compute_stats(
    edges: List[tuple],
    node_times: List[float],
    n_real: int,
) -> Dict[str, Any]:
    """Compute graph statistics from the actual event data."""
    if n_real == 0:
        return {"num_nodes": 0, "num_edges": 0, "depth": 0,
                "avg_branching": 0, "cascade_duration": 0}

    # Build children for depth computation
    from collections import deque
    children: List[List[int]] = [[] for _ in range(n_real)]
    out_deg = [0] * n_real
    for p, c in edges:
        if 0 <= p < n_real and 0 <= c < n_real:
            children[p].append(c)
            out_deg[p] += 1

    depth_arr = [0] * n_real
    visited = [False] * n_real
    if n_real > 0:
        visited[0] = True
        dq = deque([0])
        while dq:
            u = dq.popleft()
            for v in children[u]:
                if not visited[v]:
                    visited[v] = True
                    depth_arr[v] = depth_arr[u] + 1
                    dq.append(v)

    max_depth = max(depth_arr) if n_real > 0 else 0
    valid_times = [
        float(t) for t in node_times[:n_real]
        if np.isfinite(float(t)) and float(t) >= 0
    ]
    cascade_duration = max(valid_times) if valid_times else 0.0

    internal_nodes = sum(1 for d in out_deg if d > 0)
    avg_branching = (
        round(sum(out_deg) / internal_nodes, 2) if internal_nodes > 0 else 0
    )

    return {
        "num_nodes": n_real,
        "num_edges": len([e for e in edges if e[0] < n_real and e[1] < n_real]),
        "depth": max_depth,
        "avg_branching": avg_branching,
        "cascade_duration": round(cascade_duration, 2),
    }


def _collect_gate_values(model) -> Dict[str, Any]:
    """
    Collect ASAG gate values from HybridGCNGATLayer.last_gate.
    These are HONEST values from the trained model (mean gate across nodes/channels).
    gate -> 1.0 means 'trusts GAT attention', gate -> 0.0 means 'trusts GCN structure'.
    """
    try:
        from preprocess import ICPBGCN
        from model import HybridGCNGATLayer

        gate_vals = {}
        for name, module in model.named_modules():
            if isinstance(module, HybridGCNGATLayer) and module.last_gate is not None:
                gate_vals[name] = round(float(module.last_gate), 4)

        return {
            "available": len(gate_vals) > 0,
            "description": (
                "Mean ASAG gate value per layer. "
                "Values closer to 1.0 indicate the model trusted GAT attention; "
                "values closer to 0.0 indicate GCN structural averaging was preferred."
            ),
            "gate_values": gate_vals,
        }
    except Exception as e:
        return {"available": False, "description": str(e), "gate_values": {}}
