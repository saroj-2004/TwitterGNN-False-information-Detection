"""
main.py — Entry point for ICP-BGCN training and evaluation.

Run:
    python main.py
"""

from dataclasses import dataclass
import os
import re


@dataclass
class Config:
    data_dir: str = "./data"
    dataset: str = "Twitter15"
    # UPGRADE: Twitter-domain encoder by default (still 768-dim, free on HF).
    # Alternatives you can drop in: "vinai/bertweet-base", "bert-base-uncased".
    bert_model: str = "cardiffnlp/twitter-roberta-base"
    pooling: str = "mean"          # "mean" (recommended) or "cls"
    bert_cache: str | None = None
    max_nodes: int = 512
    max_seq_len: int = 128
    bert_dim: int = 768
    proj_dim: int = 64             # structural-feature → GCN projection dim
    hidden_dim: int = 128          # GCN hidden dim
    out_dim: int = 128             # GCN output dim
    num_classes: int = 4
    drop_edge: float = 0.2
    dropout: float = 0.3           # UPGRADE: 0.5 → 0.3 (0.5 was under-fitting)
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    label_smoothing: float = 0.05  # UPGRADE: lighter smoothing alongside class weights
    use_class_weights: bool = True # UPGRADE: imbalance-aware loss
    use_focal: bool = False        # optional: focus on hard/minority classes
    focal_gamma: float = 1.5
    k_folds: int = 5
    epochs: int = 200
    batch_size: int = 128
    lr: float = 5e-4
    patience: int = 20
    seed: int = 42
    bert_batch: int = 32
    num_workers: int = 0
    device: str | None = None
    quiet: bool = False


def _prompt_choice(prompt: str, options: list[str]) -> str:
    while True:
        print(prompt)
        for index, option in enumerate(options, start=1):
            print(f"  {index}. {option}")
        choice = input("Select an option: ").strip()
        try:
            selected = int(choice)
        except ValueError:
            print("Enter a number from the menu.\n")
            continue
        if 1 <= selected <= len(options):
            return options[selected - 1]
        print("Choice out of range.\n")


def _prompt_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input(f"{prompt} {suffix}: ").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer with y or n.\n")


def _prompt_int(prompt: str, default: int) -> int:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            print("Enter a whole number.\n")


def _prompt_float(prompt: str, default: float) -> float:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print("Enter a valid number.\n")


def _build_config() -> Config:
    print("\nICP-BGCN interactive launcher\n")
    menu_choice = _prompt_choice(
        "Choose how you want to run training:",
        [
            "Twitter15 with upgraded defaults",
            "Twitter16 with upgraded defaults",
            "Custom settings",
            "Exit",
        ],
    )

    if menu_choice == "Exit":
        raise SystemExit(0)

    config = Config(dataset="Twitter15" if menu_choice.startswith("Twitter15") else "Twitter16")

    if menu_choice == "Custom settings":
        config.data_dir = input("Data directory [./data]: ").strip() or config.data_dir
        config.dataset = _prompt_choice("Dataset:", ["Twitter15", "Twitter16"])
        config.bert_model = input(f"Encoder model [{config.bert_model}]: ").strip() or config.bert_model
        config.pooling = _prompt_choice("Pooling:", ["mean", "cls"])
        config.proj_dim = _prompt_int("Struct projection dim", config.proj_dim)
        config.hidden_dim = _prompt_int("Hidden dim", config.hidden_dim)
        config.out_dim = _prompt_int("Out dim", config.out_dim)
        config.epochs = _prompt_int("Epochs", config.epochs)
        config.batch_size = _prompt_int("Batch size", config.batch_size)
        config.lr = _prompt_float("Learning rate", config.lr)
        config.patience = _prompt_int("Patience", config.patience)
        config.drop_edge = _prompt_float("DropEdge", config.drop_edge)
        config.dropout = _prompt_float("Dropout", config.dropout)
        config.weight_decay = _prompt_float("Weight decay", config.weight_decay)
        config.grad_clip = _prompt_float("Gradient clip", config.grad_clip)
        config.label_smoothing = _prompt_float("Label smoothing", config.label_smoothing)
        config.use_class_weights = _prompt_yes_no("Use class-weighted loss?", default=True)
        config.use_focal = _prompt_yes_no("Use focal loss?", default=False)
        if config.use_focal:
            config.focal_gamma = _prompt_float("Focal gamma", config.focal_gamma)

    if _prompt_yes_no("Use the default embedding cache location?", default=True):
        config.bert_cache = None
    else:
        config.bert_cache = input("Embedding cache path: ").strip() or None

    return config


def main():
    args = _build_config()

    from data_loader import (
        load_dataset,
        compute_bert_embeddings,
        kfold_split,
        make_loaders,
        compute_class_weights,
        get_embedding_dim,
    )
    from trainer import cross_validate
    import torch

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    events = load_dataset(args.data_dir, args.dataset)
    print(f"Total events: {len(events)}")

    cache = args.bert_cache
    if cache is None:
        os.makedirs("cache", exist_ok=True)
        # Include a model tag so switching encoders never reuses stale vectors.
        tag = re.sub(r"[^A-Za-z0-9]+", "-", args.bert_model)
        cache = os.path.join("cache", f"{args.dataset}_{tag}_{args.pooling}.pkl")

    bert_embeddings = compute_bert_embeddings(
        events,
        model_name=args.bert_model,
        cache_path=cache,
        batch_size=args.bert_batch,
        max_length=args.max_seq_len,
        device=device,
        pooling=args.pooling,
    )
    # Infer embedding width from the cache (robust if you swap encoders).
    bert_dim = get_embedding_dim(bert_embeddings)

    folds = kfold_split(events, k=args.k_folds, seed=args.seed)

    folds_data = []
    fold_class_weights = [] if args.use_class_weights else None
    for train_events, test_events in folds:
        train_loader, test_loader = make_loaders(
            train_events, test_events, bert_embeddings,
            max_nodes=args.max_nodes,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        folds_data.append((train_loader, test_loader))
        if args.use_class_weights:
            fold_class_weights.append(
                compute_class_weights(train_events, num_classes=args.num_classes)
            )

    agg = cross_validate(
        folds_data,
        bert_dim=bert_dim,
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        num_classes=args.num_classes,
        drop_edge_rate=args.drop_edge,
        dropout=args.dropout,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        label_smoothing=args.label_smoothing,
        fold_class_weights=fold_class_weights,
        use_focal=args.use_focal,
        focal_gamma=args.focal_gamma,
        verbose=not args.quiet,
    )

    print("\nFinal averaged results:")
    print(f"  Accuracy : {agg['acc_mean']:.4f} ± {agg['acc_std']:.4f}")
    print(f"  Macro-F1 : {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}")


if __name__ == "__main__":
    main()
