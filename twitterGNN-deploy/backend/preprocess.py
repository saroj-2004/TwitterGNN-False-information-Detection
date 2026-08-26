"""
preprocess.py
=============
Re-exports the original training project's preprocessing logic into the
deployment application without copying or duplicating any code.

IMPORTANT: This module adds the original twitterGNN training directory to
sys.path so we can import from model.py and data_loader.py directly.
Any change to the training code is automatically picked up here.
"""

import sys
import os

# ── Locate the original training project ──────────────────────────────────────
# This file lives at: twitterGNN-deploy/backend/preprocess.py
# The original project lives at:  ../../../twitterGNN  (sibling directory)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAINING_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "twitterGNN"))

if _TRAINING_ROOT not in sys.path:
    sys.path.insert(0, _TRAINING_ROOT)

# ── Re-export everything the deployment needs from the original code ───────────
from data_loader import (
    LABEL_STR_TO_INT,
    CLASS_NAMES,
    NUM_CLASSES,
    STRUCT_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    RumorEvent,
    _parse_label_file,
    _parse_tree_file,
    _build_features,
    _mean_pool,
    load_dataset,
)

from model import ICPBGCN

__all__ = [
    "LABEL_STR_TO_INT",
    "CLASS_NAMES",
    "NUM_CLASSES",
    "STRUCT_FEAT_DIM",
    "GLOBAL_FEAT_DIM",
    "RumorEvent",
    "_parse_label_file",
    "_parse_tree_file",
    "_build_features",
    "_mean_pool",
    "load_dataset",
    "ICPBGCN",
    "_TRAINING_ROOT",
]
