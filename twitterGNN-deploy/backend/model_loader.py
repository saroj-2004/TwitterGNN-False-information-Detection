"""
model_loader.py
===============
Loads the trained ICPBGCN HYBRID model and the Twitter-RoBERTa encoder ONCE
at application startup. All inference requests share these singletons.

Hyperparameters match exactly what best_hybrid_fold1.pth was trained with:
  bert_dim=768, proj_dim=64, hidden_dim=128, out_dim=128,
  num_classes=4, gnn_type='hybrid', gat_heads=4,
  dropout=0.3, drop_edge_rate=0.2, attn_dropout=0.1
"""

import os
import logging
import torch
from transformers import AutoTokenizer, AutoModel

from preprocess import ICPBGCN, _TRAINING_ROOT

logger = logging.getLogger(__name__)

# ── Checkpoint path ────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.path.join(_TRAINING_ROOT, "best_hybrid_fold1.pth")

# ── Exact hyperparameters used during training ─────────────────────────────────
MODEL_KWARGS = dict(
    struct_dim=16,
    global_dim=12,
    bert_dim=768,
    proj_dim=64,
    hidden_dim=128,
    out_dim=128,
    num_classes=4,
    gnn_type="hybrid",
    gat_heads=4,
    dropout=0.3,
    drop_edge_rate=0.2,
    attn_dropout=0.1,
)

ROBERTA_MODEL_NAME = "cardiffnlp/twitter-roberta-base"

# ── Singletons populated by load_all() ────────────────────────────────────────
_gnn_model: ICPBGCN | None = None
_roberta_tokenizer = None
_roberta_model = None
_device: torch.device | None = None


def get_device() -> torch.device:
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def load_all() -> None:
    """
    Called once at FastAPI startup.
    Loads the GNN checkpoint and the RoBERTa encoder into memory.
    """
    global _gnn_model, _roberta_tokenizer, _roberta_model

    device = get_device()
    logger.info(f"Device: {device}")

    # ── 1. Load GNN ────────────────────────────────────────────────────────────
    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Place best_hybrid_fold1.pth in the original twitterGNN directory."
        )

    logger.info(f"Loading GNN checkpoint: {CHECKPOINT_PATH}")
    model = ICPBGCN(**MODEL_KWARGS)
    state = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    # Checkpoints may have been saved as full model or state_dict
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    _gnn_model = model
    logger.info("GNN model loaded and set to eval mode.")

    # ── 2. Load RoBERTa ────────────────────────────────────────────────────────
    logger.info(f"Loading RoBERTa tokenizer/model: {ROBERTA_MODEL_NAME}")
    try:
        _roberta_tokenizer = AutoTokenizer.from_pretrained(
            ROBERTA_MODEL_NAME, use_fast=True
        )
    except Exception:
        _roberta_tokenizer = AutoTokenizer.from_pretrained(
            ROBERTA_MODEL_NAME, use_fast=False
        )
    _roberta_model = AutoModel.from_pretrained(ROBERTA_MODEL_NAME).to(device).eval()
    logger.info("RoBERTa loaded and set to eval mode.")


def get_gnn_model() -> ICPBGCN:
    if _gnn_model is None:
        raise RuntimeError("GNN model not loaded. Call load_all() first.")
    return _gnn_model


def get_roberta():
    if _roberta_tokenizer is None or _roberta_model is None:
        raise RuntimeError("RoBERTa not loaded. Call load_all() first.")
    return _roberta_tokenizer, _roberta_model
