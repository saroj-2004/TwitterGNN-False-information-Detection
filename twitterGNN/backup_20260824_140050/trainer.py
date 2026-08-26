"""
Training and evaluation utilities for ICP-BGCN.

Improvements over the baseline:
  - AdamW with weight decay instead of plain Adam
  - Cosine annealing with warm restarts LR schedule
  - Gradient clipping to prevent exploding gradients
  - Label smoothing cross-entropy
  - Early stopping on Macro-F1 (not val_loss — more stable signal)
  - Patience default raised to 20

NEW (same data — imbalance-aware, no extra mining):
  - Class-weighted loss (inverse-frequency) computed from the training
    split, combined with label smoothing.
  - Optional focal loss for hard/minority examples.
"""

import copy
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from model import ICPBGCN
from data_loader import CLASS_NAMES, NUM_CLASSES, STRUCT_FEAT_DIM, GLOBAL_FEAT_DIM


# ─────────────────────────────────────────────
# Loss functions
# ─────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Multi-class focal loss with optional class weights and label smoothing.

    Focuses training on hard / minority examples — useful for the skewed
    rumor classes without needing any extra data.
    """

    def __init__(self, gamma: float = 1.5, weight: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weight,
                             label_smoothing=self.label_smoothing, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def build_criterion(
    class_weights: Optional[torch.Tensor],
    label_smoothing: float,
    use_focal: bool,
    focal_gamma: float,
    device: torch.device,
) -> nn.Module:
    w = class_weights.to(device) if class_weights is not None else None
    if use_focal:
        return FocalLoss(gamma=focal_gamma, weight=w, label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)


# ─────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────

def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    f1_per_class = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)),
                            average=None, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    metrics: Dict[str, float] = {"acc": acc, "macro_f1": macro_f1}
    for i, name in enumerate(CLASS_NAMES):
        metrics[f"f1_{name}"] = float(f1_per_class[i])
    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    parts = [f"Acc={metrics['acc']:.4f}", f"Macro-F1={metrics['macro_f1']:.4f}"]
    for name in CLASS_NAMES:
        parts.append(f"F1({name[:2]})={metrics[f'f1_{name}']:.4f}")
    return "  ".join(parts)


# ─────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────

def _run_epoch(
    model: ICPBGCN,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    criterion: nn.Module,
    device: torch.device,
    train: bool = True,
    grad_clip: float = 0.0,
) -> Tuple[float, List[int], List[int]]:
    model.train(train)
    total_loss = 0.0
    all_true: List[int] = []
    all_pred: List[int] = []

    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            x        = batch["x"].to(device)
            adj_td   = batch["adj_td"].to(device)
            adj_bu   = batch["adj_bu"].to(device)
            mask     = batch["mask"].to(device)
            src_bert = batch["src_bert"].to(device)
            glob     = batch["glob"].to(device)
            labels   = batch["label"].to(device)

            logits = model(x, adj_td, adj_bu, src_bert, glob, mask)
            loss = criterion(logits, labels)

            if train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    mean_loss = total_loss / max(len(all_true), 1)
    return mean_loss, all_true, all_pred


# ─────────────────────────────────────────────
# Single fold training
# ─────────────────────────────────────────────

def train_fold(
    model: ICPBGCN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 200,
    lr: float = 5e-4,
    patience: int = 20,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    label_smoothing: float = 0.05,
    class_weights: Optional[torch.Tensor] = None,
    use_focal: bool = False,
    focal_gamma: float = 1.5,
    verbose: bool = True,
) -> Tuple[ICPBGCN, Dict[str, float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = build_criterion(class_weights, label_smoothing, use_focal, focal_gamma, device)
    # Cosine restarts: warms up then decays every T_0 epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=1, eta_min=1e-6
    )

    best_macro_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: Dict[str, float] = {}
    no_improve_count = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, _, _ = _run_epoch(
            model, train_loader, optimizer, criterion, device,
            train=True, grad_clip=grad_clip,
        )
        scheduler.step(epoch)

        val_loss, y_true, y_pred = _run_epoch(
            model, val_loader, None, criterion, device, train=False,
        )
        val_metrics = compute_metrics(y_true, y_pred)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch:3d}/{epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"{format_metrics(val_metrics)}  ({elapsed:.1f}s)"
            )

        # Early stopping on Macro-F1 (more stable than val_loss with label smoothing)
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = val_metrics
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                if verbose:
                    print(f"  Early stop at epoch {epoch} (no Macro-F1 improvement for {patience} epochs).")
                break

    model.load_state_dict(best_state)
    return model, best_metrics


# ─────────────────────────────────────────────
# 5-fold cross-validation
# ─────────────────────────────────────────────

def cross_validate(
    folds_data: List[Tuple[DataLoader, DataLoader]],
    bert_dim: int = 768,
    proj_dim: int = 64,
    hidden_dim: int = 128,
    out_dim: int = 128,
    num_classes: int = NUM_CLASSES,
    drop_edge_rate: float = 0.2,
    dropout: float = 0.3,
    device: Optional[torch.device] = None,
    epochs: int = 200,
    lr: float = 5e-4,
    patience: int = 20,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    label_smoothing: float = 0.05,
    fold_class_weights: Optional[List[torch.Tensor]] = None,
    use_focal: bool = False,
    focal_gamma: float = 1.5,
    verbose: bool = True,
) -> Dict[str, float]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (train_loader, val_loader) in enumerate(folds_data, start=1):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold_idx} / {len(folds_data)}")
        print(f"{'='*60}")

        model = ICPBGCN(
            struct_dim=STRUCT_FEAT_DIM,
            global_dim=GLOBAL_FEAT_DIM,
            bert_dim=bert_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_classes=num_classes,
            drop_edge_rate=drop_edge_rate,
            dropout=dropout,
        ).to(device)

        cw = fold_class_weights[fold_idx - 1] if fold_class_weights is not None else None

        _, metrics = train_fold(
            model, train_loader, val_loader, device,
            epochs=epochs, lr=lr, patience=patience,
            weight_decay=weight_decay, grad_clip=grad_clip,
            label_smoothing=label_smoothing,
            class_weights=cw, use_focal=use_focal, focal_gamma=focal_gamma,
            verbose=verbose,
        )
        fold_metrics.append(metrics)

        print(f"\n  Fold {fold_idx} best: {format_metrics(metrics)}")

    all_keys = fold_metrics[0].keys()
    agg: Dict[str, float] = {}
    import numpy as np
    for k in all_keys:
        vals = [m[k] for m in fold_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"]  = float(np.std(vals))

    print(f"\n{'='*60}")
    print(f"  5-FOLD SUMMARY")
    print(f"{'='*60}")
    print(f"  Accuracy  : {agg['acc_mean']:.4f} ± {agg['acc_std']:.4f}")
    print(f"  Macro-F1  : {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}")
    for name in CLASS_NAMES:
        k = f"f1_{name}"
        print(f"  F1-{name:13s}: {agg[f'{k}_mean']:.4f} ± {agg[f'{k}_std']:.4f}")

    return agg


# ─────────────────────────────────────────────
# Standalone evaluation
# ─────────────────────────────────────────────

def evaluate(
    model: ICPBGCN,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    criterion = nn.CrossEntropyLoss()
    loss, y_true, y_pred = _run_epoch(model, loader, None, criterion, device, train=False)
    metrics = compute_metrics(y_true, y_pred)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print(f"Test Loss: {loss:.4f}  |  {format_metrics(metrics)}")
    return metrics
