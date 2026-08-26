"""
Data loading and preprocessing for ICP-BGCN.

IMPORTANT — what this dataset actually contains
─────────────────────────────────────────────────────────────────────
The Twitter15/16 release (Ma et al. 2017) does NOT include the text of
reply tweets — only the source post text (source_tweets.txt). Each tree
file gives, per node, only:

    ['user_id', 'tweet_id', 'post_time_delay_in_minutes']

So the only content signal is the SOURCE post. The reply nodes carry
*propagation* signal: who reposted, how deep, how fast, how broad.

This loader therefore builds, for every node, an engineered feature
vector from the cascade structure + timing, and keeps the source post's
transformer embedding as a separate content branch.

────────────────────────────────────────────────────────────────────
UPGRADES (same data — nothing new mined):
  1. Content branch now uses a Twitter-domain transformer
     (cardiffnlp/twitter-roberta-base by default) via AutoModel, with
     attention-masked MEAN pooling instead of a raw [CLS] vector.
     Domain-matched embeddings + mean pooling are consistently stronger
     than generic bert-base [CLS] for short social text.
  2. Richer per-node structural features (10 -> 16): subtree size,
     response delay from parent, relative branching, inter-arrival.
  3. Richer graph-level features (6 -> 12): timing dispersion, unique
     users, direct-reply fraction, structural virality.
  4. compute_class_weights() for imbalance-aware training.
All new features are DERIVED from the existing tree files — no external
user/account data is required.

Node structural features (STRUCT_FEAT_DIM = 16):
    log1p(time), time/maxtime, log1p(depth), depth/maxdepth,
    log1p(out_degree), out_degree/N, time_rank/N,
    user_repeat_count/N, is_leaf, is_root,
    log1p(subtree_size), subtree_size/N,
    log1p(response_delay), response_delay/maxtime,
    out_degree/(max_out_degree+1), inter_arrival/maxtime

Graph-level features (GLOBAL_FEAT_DIM = 12):
    log1p(N), log1p(max_time), log1p(max_depth), edges/N,
    log1p(breadth), leaf_fraction,
    log1p(mean_response_delay), log1p(time_std),
    log1p(max_out_degree), unique_users/N,
    depth_over_N (structural virality), direct_reply_fraction
"""

import os
import pickle
import ast
from collections import deque
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# AutoTokenizer / AutoModel let us swap in ANY HuggingFace encoder
# (bert-base-uncased, cardiffnlp/twitter-roberta-base, vinai/bertweet-base …)
# without changing the pooling code below.
from transformers import AutoTokenizer, AutoModel

# ─────────────────────────────────────────────
# Label mapping
# ─────────────────────────────────────────────
LABEL_STR_TO_INT: Dict[str, int] = {
    "non-rumor": 0, "nr": 0,
    "false": 1,     "fr": 1, "false rumor": 1,
    "true": 2,      "tr": 2, "true rumor": 2,
    "unverified": 3, "ur": 3,
}
CLASS_NAMES = ["Non-Rumor", "False Rumor", "True Rumor", "Unverified"]
NUM_CLASSES = 4

STRUCT_FEAT_DIM = 16   # per-node engineered features  (was 10)
GLOBAL_FEAT_DIM = 12   # per-graph engineered features  (was 6)


# ─────────────────────────────────────────────
# Event data structure
# ─────────────────────────────────────────────

class RumorEvent:
    """Holds raw data for a single information event (source post + replies)."""

    __slots__ = ("eid", "label", "posts", "edges", "node_times", "node_uids")

    def __init__(
        self,
        eid: str,
        label: int,
        posts: List[str],
        edges: List[Tuple[int, int]],
        node_times: List[float],
        node_uids: List[str],
    ):
        self.eid = eid
        self.label = label
        self.posts = posts
        self.edges = edges
        self.node_times = node_times
        self.node_uids = node_uids

    def __repr__(self):
        return (f"RumorEvent(eid={self.eid}, label={CLASS_NAMES[self.label]}, "
                f"n_posts={len(self.posts)}, n_edges={len(self.edges)})")


# ─────────────────────────────────────────────
# Dataset file parsers
# ─────────────────────────────────────────────

def _parse_label_file(path: str) -> Dict[str, int]:
    """Parse label.txt → {eid: label_int}."""
    labels: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            parts = text.split("\t")
            if len(parts) >= 2:
                eid = parts[0].strip()
                raw = parts[-1].strip().lower()
                if raw in LABEL_STR_TO_INT:
                    labels[eid] = LABEL_STR_TO_INT[raw]
                continue
            if ":" in text:
                left, right = [p.strip() for p in text.split(":", 1)]
                left_l = left.lower()
                right_l = right.lower()
                if left_l in LABEL_STR_TO_INT:
                    labels[right] = LABEL_STR_TO_INT[left_l]
                elif right_l in LABEL_STR_TO_INT:
                    labels[left] = LABEL_STR_TO_INT[right_l]
    return labels


def _parse_tree_file(
    path: str,
    tweet_texts: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[Tuple[int, int]], List[float], List[str]]:
    """
    Parse <eid>.txt tree file.

    Twitter15/16 format (each node is a tuple [uid, tweet_id, time_delay]):
        ['ROOT', 'ROOT', '0.0']->['uid', 'tid', '0.0']
        ['uid', 'tid', '0.0']->['uid2', 'tid2', '0.45']

    Returns:
        posts       – text per node (only the root/source has real text)
        edges       – directed (parent_idx, child_idx)
        node_times  – post time delay (minutes) per node
        node_uids   – user id per node
    """
    if tweet_texts is not None:
        node_index: Dict[str, int] = {}
        posts: List[str] = []
        node_times: List[float] = []
        node_uids: List[str] = []
        edges: List[Tuple[int, int]] = []

        def ensure_node(tweet_id: str, uid: str, t: float) -> int:
            if tweet_id not in node_index:
                node_index[tweet_id] = len(posts)
                posts.append(tweet_texts.get(tweet_id, ""))
                node_times.append(t)
                node_uids.append(uid)
            return node_index[tweet_id]

        def to_float(s: str) -> float:
            try:
                return float(s)
            except (ValueError, TypeError):
                return 0.0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text or "->" not in text:
                    continue
                left_raw, right_raw = [p.strip() for p in text.split("->", 1)]
                try:
                    left = ast.literal_eval(left_raw)
                    right = ast.literal_eval(right_raw)
                except (ValueError, SyntaxError):
                    continue

                if not isinstance(right, list) or len(right) < 3:
                    continue
                child_tid = str(right[1])
                child_idx = ensure_node(child_tid, str(right[0]), to_float(right[2]))

                if isinstance(left, list) and len(left) >= 3 and left[0] != "ROOT":
                    parent_tid = str(left[1])
                    parent_idx = ensure_node(parent_tid, str(left[0]), to_float(left[2]))
                    edges.append((parent_idx, child_idx))

        return posts, edges, node_times, node_uids

    # Fallback legacy format (p:c \t ptime:ctime \t ...) — text-bearing
    raw_posts: Dict[int, str] = {}
    raw_times: Dict[int, float] = {}
    raw_edges: List[Tuple[int, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            idx_raw = parts[0]
            idx_parts = idx_raw.split("->") if "->" in idx_raw else idx_raw.split(":")
            if len(idx_parts) != 2:
                continue
            try:
                pidx = int(idx_parts[0]); cidx = int(idx_parts[1])
            except ValueError:
                continue
            ctime = 0.0
            if len(parts) > 1 and ":" in parts[1]:
                try:
                    ctime = float(parts[1].split(":")[1])
                except (ValueError, IndexError):
                    ctime = 0.0
            text = "\t".join(parts[3:]).strip() if len(parts) > 3 else ""
            if cidx not in raw_posts:
                raw_posts[cidx] = text
                raw_times[cidx] = ctime
            if pidx != cidx:
                raw_edges.append((pidx, cidx))

    if not raw_posts:
        return [], [], [], []
    sorted_indices = sorted(raw_posts.keys())
    remap = {old: new for new, old in enumerate(sorted_indices)}
    posts = [raw_posts[i] for i in sorted_indices]
    node_times = [raw_times[i] for i in sorted_indices]
    node_uids = ["" for _ in sorted_indices]
    edges = [(remap[p], remap[c]) for p, c in raw_edges if p in remap and c in remap]
    return posts, edges, node_times, node_uids


def load_dataset(data_dir: str, dataset_name: str = "Twitter15") -> List[RumorEvent]:
    """Load all events for a Twitter15 / Twitter16 dataset split."""
    dataset_dir = os.path.join(data_dir, dataset_name)
    label_file = os.path.join(dataset_dir, "label.txt")
    tree_dir = os.path.join(dataset_dir, "tree")
    source_tweets_file = os.path.join(dataset_dir, "source_tweets.txt")

    if not os.path.isfile(label_file):
        raise FileNotFoundError(f"label.txt not found at: {label_file}")
    if not os.path.isdir(tree_dir):
        raise FileNotFoundError(f"tree/ directory not found at: {tree_dir}")

    labels = _parse_label_file(label_file)
    tweet_texts: Optional[Dict[str, str]] = None
    if os.path.isfile(source_tweets_file):
        tweet_texts = {}
        with open(source_tweets_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t", 1)
                if len(parts) == 2:
                    tweet_texts[parts[0]] = parts[1]

    events: List[RumorEvent] = []
    for eid, label in tqdm(labels.items(), desc=f"Loading {dataset_name}"):
        tree_path = os.path.join(tree_dir, f"{eid}.txt")
        if not os.path.isfile(tree_path):
            continue
        posts, edges, node_times, node_uids = _parse_tree_file(tree_path, tweet_texts=tweet_texts)
        if not posts:
            continue
        events.append(RumorEvent(eid, label, posts, edges, node_times, node_uids))

    print(f"Loaded {len(events)} events from {dataset_name}.")
    return events


# ─────────────────────────────────────────────
# Transformer embedding extraction (source post only carries text)
# ─────────────────────────────────────────────

def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-masked mean pooling over the token dimension.

    Better sentence representation than a raw [CLS]/<s> vector for short
    social-media text, and works for BERT- and RoBERTa-family encoders alike.
    """
    mask = attention_mask.unsqueeze(-1).float()          # (B, T, 1)
    summed = (last_hidden * mask).sum(dim=1)             # (B, H)
    counts = mask.sum(dim=1).clamp(min=1e-6)             # (B, 1)
    return summed / counts


def compute_bert_embeddings(
    events: List[RumorEvent],
    model_name: str = "cardiffnlp/twitter-roberta-base",
    cache_path: Optional[str] = None,
    batch_size: int = 32,
    max_length: int = 128,
    device: Optional[torch.device] = None,
    pooling: str = "mean",           # "mean" (recommended) or "cls"
) -> Dict[str, torch.Tensor]:
    """
    Encode the SOURCE post of every event with a transformer encoder and
    return a pooled sentence embedding. Reply tweets carry no text in this
    dataset, so only the source embedding is computed/stored
    (cache shape: eid → (1, hidden_dim)).
    """
    if cache_path and os.path.isfile(cache_path):
        print(f"Loading cached embeddings from {cache_path} …")
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and len(cached) > 0:
            return cached
        print("Cached embeddings are empty; recomputing.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Encoding SOURCE posts with '{model_name}' ({pooling} pooling) on {device} …")
    # use_fast=False keeps compatibility with BERTweet if the user swaps it in.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()

    def encode_texts(texts: List[str]) -> torch.Tensor:
        out_vecs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i: i + batch_size]
            chunk = [t if t.strip() else " " for t in chunk]
            enc = tokenizer(chunk, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(device)
            with torch.no_grad():
                out = encoder(**enc)
            if pooling == "cls":
                vec = out.last_hidden_state[:, 0, :]
            else:
                vec = _mean_pool(out.last_hidden_state, enc["attention_mask"])
            out_vecs.append(vec.cpu())
        return torch.cat(out_vecs, dim=0)

    eids = [e.eid for e in events]
    source_texts = [e.posts[0] if e.posts else "" for e in events]
    embeddings: Dict[str, torch.Tensor] = {}
    for i in tqdm(range(0, len(eids), batch_size), desc="Encoding (source posts)"):
        chunk_eids = eids[i: i + batch_size]
        chunk_txt = source_texts[i: i + batch_size]
        vecs = encode_texts(chunk_txt)
        for j, eid in enumerate(chunk_eids):
            embeddings[eid] = vecs[j: j + 1]  # (1, H)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(embeddings, f)
        print(f"Saved embeddings to {cache_path}")

    return embeddings


def get_embedding_dim(bert_embeddings: Dict[str, torch.Tensor]) -> int:
    """Infer embedding width from the cache (768 for base models)."""
    return next(iter(bert_embeddings.values())).size(-1)


# ─────────────────────────────────────────────
# Structural / temporal feature engineering  (all DERIVED from tree data)
# ─────────────────────────────────────────────

def _build_features(
    times: List[float],
    edges: List[Tuple[int, int]],
    uids: List[str],
    n: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (n, STRUCT_FEAT_DIM) node features and (GLOBAL_FEAT_DIM,) graph
    features from cascade structure and timing.
    """
    # Sanitise times: some tree files contain negative / NaN delays, which
    # would make log1p produce NaN and poison the loss. Clamp to >= 0.
    def _clean_time(v: float) -> float:
        v = float(v)
        if not np.isfinite(v) or v < 0.0:
            return 0.0
        return v

    times = [_clean_time(times[i]) if i < len(times) else 0.0 for i in range(n)]

    children: List[List[int]] = [[] for _ in range(n)]
    parent: List[int] = [-1] * n
    out_deg = [0] * n
    for p, c in edges:
        if 0 <= p < n and 0 <= c < n:
            children[p].append(c)
            out_deg[p] += 1
            parent[c] = p

    # depth via BFS from root (node 0)
    depth = [0] * n
    visited = [False] * n
    order_bfs: List[int] = []
    if n > 0:
        visited[0] = True
        dq = deque([0])
        while dq:
            u = dq.popleft()
            order_bfs.append(u)
            for v in children[u]:
                if not visited[v]:
                    visited[v] = True
                    depth[v] = depth[u] + 1
                    dq.append(v)

    max_depth = max(depth) if n > 0 else 0
    max_time = max(times) if n > 0 else 0.0
    max_out_deg = max(out_deg) if n > 0 else 0

    # subtree size (post-order over BFS ordering, reversed)
    subtree = [1] * n
    for u in reversed(order_bfs):
        p = parent[u]
        if p >= 0:
            subtree[p] += subtree[u]

    # response delay from parent (minutes); root delay = 0
    response_delay = [0.0] * n
    for i in range(n):
        p = parent[i]
        if p >= 0:
            response_delay[i] = max(0.0, times[i] - times[p])

    # temporal rank (order of appearance) + inter-arrival gap
    order = sorted(range(n), key=lambda i: times[i])
    rank = [0] * n
    inter_arrival = [0.0] * n
    prev_t = 0.0
    for r, i in enumerate(order):
        rank[i] = r
        inter_arrival[i] = max(0.0, times[i] - prev_t)
        prev_t = times[i]

    # user repeat counts
    uid_count: Dict[str, int] = {}
    for i in range(n):
        u = uids[i] if i < len(uids) else ""
        uid_count[u] = uid_count.get(u, 0) + 1

    feats = np.zeros((n, STRUCT_FEAT_DIM), dtype=np.float32)
    for i in range(n):
        t = times[i]
        u = uids[i] if i < len(uids) else ""
        feats[i] = [
            np.log1p(t),                              # 1  absolute timing
            t / (max_time + 1e-6),                    # 2  relative timing
            np.log1p(depth[i]),                       # 3  absolute depth
            depth[i] / (max_depth + 1),               # 4  relative depth
            np.log1p(out_deg[i]),                     # 5  absolute out-degree
            out_deg[i] / n,                           # 6  relative out-degree
            rank[i] / n,                              # 7  arrival rank
            uid_count[u] / n,                         # 8  user repetition
            1.0 if out_deg[i] == 0 else 0.0,          # 9  is_leaf
            1.0 if i == 0 else 0.0,                   # 10 is_root
            np.log1p(subtree[i]),                     # 11 subtree size (NEW)
            subtree[i] / n,                           # 12 relative subtree (NEW)
            np.log1p(response_delay[i]),              # 13 delay from parent (NEW)
            response_delay[i] / (max_time + 1e-6),    # 14 relative delay (NEW)
            out_deg[i] / (max_out_deg + 1),           # 15 relative branching (NEW)
            inter_arrival[i] / (max_time + 1e-6),     # 16 inter-arrival gap (NEW)
        ]

    n_leaves = sum(1 for i in range(n) if out_deg[i] == 0)
    breadth = n / (max_depth + 1)
    mean_delay = float(np.mean(response_delay)) if n > 0 else 0.0
    time_std = float(np.std(times)) if n > 0 else 0.0
    unique_users = len(uid_count)
    n_direct = sum(1 for i in range(n) if depth[i] == 1)

    glob = np.array([
        np.log1p(n),                       # 1  cascade size
        np.log1p(max_time),                # 2  lifetime
        np.log1p(max_depth),               # 3  max depth
        len(edges) / n,                    # 4  edge density
        np.log1p(breadth),                 # 5  breadth
        n_leaves / n,                      # 6  leaf fraction
        np.log1p(mean_delay),              # 7  mean response delay (NEW)
        np.log1p(time_std),                # 8  timing dispersion (NEW)
        np.log1p(max_out_deg),             # 9  peak branching (NEW)
        unique_users / n,                  # 10 unique-user ratio (NEW)
        max_depth / n,                     # 11 structural virality (NEW)
        n_direct / n,                      # 12 direct-reply fraction (NEW)
    ], dtype=np.float32)

    # Final guard: never let NaN/inf reach the model.
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    glob = np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, glob


# ─────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────

class RumorDataset(Dataset):
    """
    Each sample:
        x        : (max_nodes, STRUCT_FEAT_DIM)  structural node features
        adj_td   : (max_nodes, max_nodes)
        adj_bu   : (max_nodes, max_nodes)
        mask     : (max_nodes,) bool
        src_bert : (bert_dim,)  source-post pooled embedding
        glob     : (GLOBAL_FEAT_DIM,)  graph-level features
        label    : scalar long
    """

    def __init__(
        self,
        events: List[RumorEvent],
        bert_embeddings: Dict[str, torch.Tensor],
        max_nodes: int = 512,
    ):
        self.events = events
        self.bert_embeddings = bert_embeddings
        self.max_nodes = max_nodes
        sample_emb = next(iter(bert_embeddings.values()))
        self.bert_dim = sample_emb.size(-1)

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        event = self.events[idx]
        n_real = min(len(event.posts), self.max_nodes)

        feats, glob = _build_features(
            event.node_times, event.edges, event.node_uids, n_real
        )

        x = torch.zeros(self.max_nodes, STRUCT_FEAT_DIM)
        x[:n_real] = torch.from_numpy(feats)

        adj_td = torch.zeros(self.max_nodes, self.max_nodes)
        adj_bu = torch.zeros(self.max_nodes, self.max_nodes)
        for p, c in event.edges:
            if p < n_real and c < n_real:
                adj_td[p, c] = 1.0
                adj_bu[c, p] = 1.0

        mask = torch.zeros(self.max_nodes, dtype=torch.bool)
        mask[:n_real] = True

        src_bert = self.bert_embeddings[event.eid][0]  # (bert_dim,)

        return {
            "x": x,
            "adj_td": adj_td,
            "adj_bu": adj_bu,
            "mask": mask,
            "src_bert": src_bert,
            "glob": torch.from_numpy(glob),
            "label": torch.tensor(event.label, dtype=torch.long),
        }


# ─────────────────────────────────────────────
# Class-weight helper (imbalance-aware training, no new data)
# ─────────────────────────────────────────────

def compute_class_weights(events: List[RumorEvent], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse-frequency class weights, normalised to mean 1.0."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for e in events:
        counts[e.label] += 1
    counts = np.clip(counts, 1.0, None)
    weights = counts.sum() / (num_classes * counts)      # inverse frequency
    weights = weights / weights.mean()                   # normalise
    return torch.tensor(weights, dtype=torch.float32)


# ─────────────────────────────────────────────
# k-fold split helper
# ─────────────────────────────────────────────

def kfold_split(
    events: List[RumorEvent],
    k: int = 5,
    seed: int = 42,
) -> List[Tuple[List[RumorEvent], List[RumorEvent]]]:
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    labels = [e.label for e in events]
    folds = []
    for train_idx, test_idx in skf.split(events, labels):
        train = [events[i] for i in train_idx]
        test = [events[i] for i in test_idx]
        folds.append((train, test))
    return folds


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────

def make_loaders(
    train_events: List[RumorEvent],
    test_events: List[RumorEvent],
    bert_embeddings: Dict[str, torch.Tensor],
    max_nodes: int = 512,
    batch_size: int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = RumorDataset(train_events, bert_embeddings, max_nodes)
    test_ds = RumorDataset(test_events, bert_embeddings, max_nodes)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)
    return train_dl, test_dl
