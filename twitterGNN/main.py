"""
main.py — Entry point for ICP-BGCN / ICP-BGAT training, evaluation, and
GCN-vs-GAT comparison.

Run:
    python main.py

Everything is pre-tuned: you only choose the dataset and which propagation
backbone to run (GCN, GAT, or BOTH for a head-to-head comparison on identical
features). All optimal hyper-parameters are hardcoded below.
"""

from dataclasses import dataclass, field
import os
import re


# ════════════════════════════════════════════════════════════════════
#  HARDCODED OPTIMUM CONFIG  (tuned for Twitter15/16, no reply text)
# ════════════════════════════════════════════════════════════════════
@dataclass
class Config:
    data_dir: str = "./data"
    dataset: str = "Twitter15"

    # Content branch (source post only carries text in this dataset)
    bert_model: str = "cardiffnlp/twitter-roberta-base"
    pooling: str = "mean"
    bert_dim: int = 768
    max_seq_len: int = 128
    bert_batch: int = 32

    # Graph / features
    max_nodes: int = 512
    num_classes: int = 4

    # Shared model width
    proj_dim: int = 64
    hidden_dim: int = 128
    out_dim: int = 128
    dropout: float = 0.3
    drop_edge: float = 0.2

    # GAT-specific
    gat_heads: int = 4
    attn_dropout: float = 0.1

    # Optimisation (shared)
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    use_focal: bool = False
    focal_gamma: float = 1.5
    k_folds: int = 5
    epochs: int = 200
    patience: int = 25
    seed: int = 42
    num_workers: int = 0
    quiet: bool = False

    # Per-backbone overrides (GAT likes a slightly gentler LR and smaller
    # batches because dense multi-head attention over padded graphs is heavier).
    lr_by_backbone: dict = field(default_factory=lambda: {"gcn": 5e-4, "gat": 3e-4, "hybrid": 3e-4})
    batch_by_backbone: dict = field(default_factory=lambda: {"gcn": 128, "gat": 64, "hybrid": 64})


def _prompt_choice(prompt: str, options: list) -> int:
    while True:
        print(prompt)
        for i, opt in enumerate(options, start=1):
            print(f"  {i}. {opt}")
        raw = input("Select an option: ").strip()
        try:
            sel = int(raw)
        except ValueError:
            print("Enter a number from the menu.\n"); continue
        if 1 <= sel <= len(options):
            return sel
        print("Choice out of range.\n")


def _run_backbone(gnn_type, cfg, events, bert_embeddings, bert_dim, device):
    """Run 5-fold CV for one backbone and return the aggregated metrics dict."""
    from data_loader import kfold_split, make_loaders, compute_class_weights
    from trainer import cross_validate

    batch_size = cfg.batch_by_backbone[gnn_type]
    lr = cfg.lr_by_backbone[gnn_type]

    folds = kfold_split(events, k=cfg.k_folds, seed=cfg.seed)
    folds_data = []
    fold_class_weights = [] if cfg.use_class_weights else None
    for train_events, test_events in folds:
        train_loader, test_loader = make_loaders(
            train_events, test_events, bert_embeddings,
            max_nodes=cfg.max_nodes, batch_size=batch_size, num_workers=cfg.num_workers,
        )
        folds_data.append((train_loader, test_loader))
        if cfg.use_class_weights:
            fold_class_weights.append(compute_class_weights(train_events, num_classes=cfg.num_classes))

    print(f"\n{'#'*64}")
    print(f"#  BACKBONE = {gnn_type.upper()}   (lr={lr}, batch={batch_size})")
    print(f"{'#'*64}")

    return cross_validate(
        folds_data,
        bert_dim=bert_dim,
        proj_dim=cfg.proj_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        num_classes=cfg.num_classes,
        drop_edge_rate=cfg.drop_edge,
        dropout=cfg.dropout,
        device=device,
        epochs=cfg.epochs,
        lr=lr,
        patience=cfg.patience,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        label_smoothing=cfg.label_smoothing,
        fold_class_weights=fold_class_weights,
        use_focal=cfg.use_focal,
        focal_gamma=cfg.focal_gamma,
        gnn_type=gnn_type,
        gat_heads=cfg.gat_heads,
        attn_dropout=cfg.attn_dropout,
        verbose=not cfg.quiet,
    )


def main():
    import torch
    from data_loader import load_dataset, compute_bert_embeddings, get_embedding_dim

    print("\nICP-BGCN / ICP-BGAT launcher  (optimum settings hardcoded)\n")
    ds_choice = _prompt_choice("Dataset:", ["Twitter15", "Twitter16"])
    dataset = "Twitter15" if ds_choice == 1 else "Twitter16"

    bk_choice = _prompt_choice(
        "Propagation backbone:",
        ["GCN (Bidirectional GCN)",
         "GAT (Bidirectional GAT)",
         "HYBRID (ASAG: adaptive GCN+GAT blend)",
         "Compare ALL THREE (GCN, GAT, HYBRID head-to-head)"],
    )
    backbones = {1: ["gcn"], 2: ["gat"], 3: ["hybrid"],
                 4: ["gcn", "gat", "hybrid"]}[bk_choice]

    cfg = Config(dataset=dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    events = load_dataset(cfg.data_dir, cfg.dataset)
    print(f"Total events: {len(events)}")

    # BERT embeddings depend only on encoder/pooling — computed once, shared by
    # both backbones (so 'compare both' pays this cost a single time).
    os.makedirs("cache", exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9]+", "-", cfg.bert_model)
    cache = os.path.join("cache", f"{cfg.dataset}_{tag}_{cfg.pooling}.pkl")
    bert_embeddings = compute_bert_embeddings(
        events, model_name=cfg.bert_model, cache_path=cache,
        batch_size=cfg.bert_batch, max_length=cfg.max_seq_len,
        device=device, pooling=cfg.pooling,
    )
    bert_dim = get_embedding_dim(bert_embeddings)

    results = {}
    for gnn_type in backbones:
        results[gnn_type] = _run_backbone(gnn_type, cfg, events, bert_embeddings, bert_dim, device)

    # ── Final report / comparison ──
    print(f"\n{'='*64}")
    print(f"  FINAL RESULTS — {cfg.dataset}")
    print(f"{'='*64}")
    header = f"  {'Backbone':<10}{'Accuracy':<22}{'Macro-F1':<22}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for gnn_type in backbones:
        agg = results[gnn_type]
        acc = f"{agg['acc_mean']:.4f} ± {agg['acc_std']:.4f}"
        mf1 = f"{agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}"
        print(f"  {gnn_type.upper():<10}{acc:<22}{mf1:<22}")

    if len(backbones) >= 2:
        print("  " + "-" * (len(header) - 2))
        best = max(backbones, key=lambda g: results[g]["macro_f1_mean"])
        base = "gcn" if "gcn" in backbones else backbones[0]
        for g in backbones:
            if g == base:
                continue
            d_acc = results[g]["acc_mean"] - results[base]["acc_mean"]
            d_f1 = results[g]["macro_f1_mean"] - results[base]["macro_f1_mean"]
            print(f"  Δ ({g.upper()} − {base.upper()}):  "
                  f"Accuracy {d_acc:+.4f}   Macro-F1 {d_f1:+.4f}")
        print(f"  → Best Macro-F1: {best.upper()}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
