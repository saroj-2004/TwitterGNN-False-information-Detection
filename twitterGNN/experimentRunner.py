#!/usr/bin/env python3
"""Unbounded generational hyperparameter search for ICP-BGCN.

Drop this file in the project root, next to main.py, model.py, trainer.py,
and data_loader.py, then just leave it running:

    python experiment_runner.py --dataset Twitter15

It searches generation after generation and STOPS ON ITS OWN once it's
confident it has found the optimum: every few generations it re-trains the
current best config(s) at full fidelity across several seeds ("confirmation
run"), and once several of those confirmation rounds in a row fail to
improve the result by a meaningful margin, it declares convergence and
stops (see --convergence-patience / --min-improvement / --min-generations
below). Optional --hours / --max-trials / --max-generations exist as hard
ceilings if you also want one, but they're off by default. Every single
trial is checkpointed as it finishes, so stopping and restarting the exact
same command just resumes -- nothing is lost, nothing is repeated.

HOW THE SEARCH WORKS (generational, multiscale)
-------------------------------------------------
Generation 0 (WIDE SCAN)
    A large batch of random configurations covering the whole search space
    (encoder, pooling, sequence length, node cap, batch size, GCN width,
    dropout, drop-edge, lr, weight decay, label smoothing, class weights,
    focal loss) is trained at low fidelity (few epochs, few folds) just to
    get a fast, noisy read on the whole space.

Generation 1, 2, 3, ...  (BREED + RAMP)
    Each generation:
      * fidelity (epochs/folds/patience) is ramped up a bit further, until
        it hits the configured maximum and then stays there;
      * the current best configs ("elites") are re-evaluated at the new,
        higher fidelity;
      * a batch of "children" is created by locally perturbing the elites
        -- this is the multiscale part: same search, centered on and
        zoomed into whatever region is currently winning;
      * a handful of brand-new, fully random configs are injected too, so
        the search never fully commits to one region and can still escape
        a local optimum it wandered into early on.
    This repeats forever.

CONFIRMATION RUNS
    Every few generations (--confirm-every), the current best config(s) are
    re-trained at MAX fidelity across several random seeds and averaged.
    This is written to CONFIRMED_BEST.txt / CONFIRMED_BEST.json and is what
    you should actually trust and use -- provisional single-seed numbers
    from the generational loop can be lucky, the confirmation run is not.

BERT embeddings are cached per (encoder, pooling, max_seq_len), not per
trial, since the embeddings don't depend on the GCN hyperparameters --
dozens of trials sharing an encoder only pay that cost once.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from data_loader import (
    compute_bert_embeddings,
    compute_class_weights,
    get_embedding_dim,
    kfold_split,
    load_dataset,
    make_loaders,
)
from trainer import cross_validate


# =====================================================================
# Search space
# =====================================================================

@dataclass(frozen=True)
class Config:
    encoder: str = "cardiffnlp/twitter-roberta-base"
    pooling: str = "mean"
    max_seq_len: int = 128
    max_nodes: int = 512
    batch_size: int = 128
    proj_dim: int = 64
    hidden_dim: int = 128
    out_dim: int = 128
    dropout: float = 0.30
    drop_edge: float = 0.20
    lr: float = 5e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    use_focal: bool = False
    focal_gamma: float = 1.5


POOLINGS = ["mean", "cls"]
SEQ_LENS = [64, 96, 128, 160]
MAX_NODES = [256, 384, 512, 768]
BATCH_SIZES = [16, 32, 64, 96, 128]
PROJ_DIMS = [32, 48, 64, 96, 128, 160]
HIDDEN_DIMS = [48, 64, 96, 128, 160, 192, 256, 320]
LABEL_SMOOTHINGS = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _perturb_choice(rng: random.Random, current: int, options: list[int]) -> int:
    """Move at most one step away from `current` within `options`, or stay."""
    if current not in options:
        return rng.choice(options)
    idx = options.index(current)
    if rng.random() < 0.45:
        return current
    step = rng.choice([-1, 1])
    new_idx = int(_clip(idx + step, 0, len(options) - 1))
    return options[new_idx]


def sample_config(
    rng: random.Random,
    encoders: list[str],
    base: Optional[Config] = None,
) -> Config:
    """Sample a config. `base=None` samples from the full wide search space.
    A `base` given samples a local neighbour of it (used to breed children
    around whatever is currently winning)."""

    if base is None:
        pooling = rng.choice(POOLINGS)
        encoder = rng.choice(encoders)
        max_seq_len = rng.choice(SEQ_LENS)
        max_nodes = rng.choice(MAX_NODES)
        batch_size = rng.choice(BATCH_SIZES)
        proj_dim = rng.choice(PROJ_DIMS)
        hd = rng.choice(HIDDEN_DIMS)
        dropout = round(rng.uniform(0.05, 0.65), 3)
        drop_edge = round(rng.uniform(0.00, 0.45), 3)
        lr = round(10 ** rng.uniform(-4.5, -2.5), 6)
        weight_decay = round(10 ** rng.uniform(-6.5, -2.8), 8)
        label_smoothing = rng.choice(LABEL_SMOOTHINGS)
        use_class_weights = rng.random() < 0.80
        use_focal = rng.random() < 0.35
        focal_gamma = round(rng.uniform(0.8, 3.5), 2) if use_focal else 1.5
    else:
        pooling = base.pooling if rng.random() < 0.85 else rng.choice(POOLINGS)
        encoder = base.encoder if rng.random() < 0.90 else rng.choice(encoders)
        max_seq_len = base.max_seq_len if rng.random() < 0.85 else rng.choice(SEQ_LENS)
        max_nodes = base.max_nodes if rng.random() < 0.85 else rng.choice(MAX_NODES)
        batch_size = _perturb_choice(rng, base.batch_size, BATCH_SIZES)
        proj_dim = _perturb_choice(rng, base.proj_dim, PROJ_DIMS)
        hd = _perturb_choice(rng, base.hidden_dim, HIDDEN_DIMS)
        dropout = round(_clip(base.dropout + rng.uniform(-0.08, 0.08), 0.03, 0.70), 3)
        drop_edge = round(_clip(base.drop_edge + rng.uniform(-0.08, 0.08), 0.0, 0.50), 3)
        lr = round(_clip(base.lr * (2 ** rng.uniform(-0.7, 0.7)), 2e-5, 5e-3), 6)
        weight_decay = round(
            _clip(base.weight_decay * (10 ** rng.uniform(-0.5, 0.5)), 1e-7, 8e-3), 8
        )
        label_smoothing = base.label_smoothing if rng.random() < 0.7 else rng.choice(LABEL_SMOOTHINGS)
        use_class_weights = base.use_class_weights if rng.random() < 0.85 else rng.random() < 0.8
        use_focal = base.use_focal if rng.random() < 0.85 else rng.random() < 0.35
        focal_gamma = (
            round(_clip(base.focal_gamma + rng.uniform(-0.3, 0.3), 0.5, 4.0), 2)
            if use_focal
            else base.focal_gamma
        )

    return Config(
        encoder=encoder, pooling=pooling, max_seq_len=max_seq_len, max_nodes=max_nodes,
        batch_size=batch_size, proj_dim=proj_dim, hidden_dim=hd, out_dim=hd,
        dropout=dropout, drop_edge=drop_edge, lr=lr, weight_decay=weight_decay,
        label_smoothing=label_smoothing, use_class_weights=use_class_weights,
        use_focal=use_focal, focal_gamma=focal_gamma,
    )


def config_id(cfg: Config) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# =====================================================================
# Plumbing: logging, seeding, caching, fingerprints
# =====================================================================

class Tee:
    """Mirror output to the console and a log file."""

    def __init__(self, *streams: Any):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        primary = self.streams[0] if self.streams else None
        return bool(primary and hasattr(primary, "isatty") and primary.isatty())

    def fileno(self) -> int:
        primary = self.streams[0] if self.streams else None
        if primary is None or not hasattr(primary, "fileno"):
            raise OSError("Tee stream has no file descriptor")
        return primary.fileno()

    @property
    def encoding(self) -> str:
        primary = self.streams[0] if self.streams else None
        return getattr(primary, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str:
        primary = self.streams[0] if self.streams else None
        return getattr(primary, "errors", None) or "strict"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_tag(value: str) -> str:
    short = value.rsplit("/", 1)[-1]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in short)


def _event_value(event: Any, names: tuple[str, ...], default: str = "") -> str:
    for name in names:
        if hasattr(event, name):
            return str(getattr(event, name))
    return default


def source_fingerprint(events: list[Any]) -> str:
    h = hashlib.sha256()

    def event_id(event: Any) -> str:
        return _event_value(event, ("event_id", "eid", "id", "source_id"))

    for event in sorted(events, key=event_id):
        h.update(event_id(event).encode("utf-8"))
        h.update(b"\0")
        text = _event_value(event, ("source_text", "text", "source_tweet"))
        h.update(text.encode("utf-8", errors="replace"))
        h.update(b"\n")

    return h.hexdigest()[:16]


def embedding_cache_path(
    cache_dir: Path, dataset: str, encoder: str, pooling: str,
    max_seq_len: int, fingerprint: str,
) -> Path:
    """Cache keyed ONLY by what actually changes the embeddings, so every
    trial sharing an encoder/pooling/seq-len reuses the same cache file
    instead of recomputing BERT features from scratch."""
    filename = f"{dataset}__{safe_tag(encoder)}__{pooling}__len{max_seq_len}__{fingerprint}.pkl"
    return cache_dir / filename


def metric(metrics: dict[str, Any], *names: str, default: float = float("nan")) -> float:
    for name in names:
        if name in metrics:
            try:
                return float(metrics[name])
            except (TypeError, ValueError):
                pass
    return default


# =====================================================================
# Trial execution
# =====================================================================

def run_trial(
    trial_id: str, cfg: Config, tag: str, epochs: int, folds: int, patience: int,
    seed: int, events: list[Any], args: argparse.Namespace, run_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    started = time.time()
    log_path = run_dir / "logs" / f"{trial_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        tee = Tee(sys.stdout, log_file)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            print("\n" + "=" * 88)
            print(f"TRIAL: {trial_id}  TAG: {tag}  SEED: {seed}")
            print(f"STARTED: {datetime.now().isoformat(timespec='seconds')}")
            print(f"FIDELITY: epochs={epochs} folds={folds} patience={patience}")
            print(json.dumps(asdict(cfg), indent=2))
            print("=" * 88)

            fingerprint = source_fingerprint(events)
            emb_cache = embedding_cache_path(
                run_dir / "cache", args.dataset, cfg.encoder, cfg.pooling,
                cfg.max_seq_len, fingerprint,
            )
            emb_cache.parent.mkdir(parents=True, exist_ok=True)

            embeddings = compute_bert_embeddings(
                events, model_name=cfg.encoder, cache_path=str(emb_cache),
                batch_size=args.bert_batch, max_length=cfg.max_seq_len,
                device=device, pooling=cfg.pooling,
            )
            bert_dim = get_embedding_dim(embeddings)
            folds_split = kfold_split(events, k=folds, seed=seed)

            fold_loaders = []
            fold_weights = []
            for fold_no, (train_events, test_events) in enumerate(folds_split, start=1):
                print(
                    f"Preparing fold {fold_no}/{folds}: "
                    f"train={len(train_events)}, held_out={len(test_events)}"
                )
                loaders = make_loaders(
                    train_events, test_events, embeddings, max_nodes=cfg.max_nodes,
                    batch_size=cfg.batch_size, num_workers=args.workers,
                )
                fold_loaders.append(loaders)
                fold_weights.append(
                    compute_class_weights(train_events) if cfg.use_class_weights else None
                )

            metrics = cross_validate(
                folds_data=fold_loaders, bert_dim=bert_dim, proj_dim=cfg.proj_dim,
                hidden_dim=cfg.hidden_dim, out_dim=cfg.out_dim, drop_edge_rate=cfg.drop_edge,
                dropout=cfg.dropout, device=device, epochs=epochs, lr=cfg.lr,
                patience=patience, weight_decay=cfg.weight_decay, grad_clip=args.grad_clip,
                label_smoothing=cfg.label_smoothing, fold_class_weights=fold_weights,
                use_focal=cfg.use_focal, focal_gamma=cfg.focal_gamma, verbose=not args.quiet,
            )

            elapsed = time.time() - started
            result = {
                "status": "completed",
                "id": trial_id,
                "base_id": config_id(cfg),
                "tag": tag,
                "seed": seed,
                "dataset": args.dataset,
                "epochs": epochs,
                "folds": folds,
                "patience": patience,
                "device": str(device),
                "bert_dim": bert_dim,
                "accuracy": metric(metrics, "acc_mean", "acc", "accuracy"),
                "macro_f1": metric(metrics, "macro_f1_mean", "macro_f1", "macro-f1", "f1_macro"),
                "elapsed_seconds": round(elapsed, 2),
                "completed_at": datetime.now().isoformat(timespec="seconds"),
                "log_file": str(log_path),
                "cache_file": str(emb_cache),
                "config": asdict(cfg),
                "all_metrics": metrics,
            }

            print("\nRESULT")
            print(json.dumps(result, indent=2, default=str))
            return result


def make_failed_result(
    trial_id: str, cfg: Config, tag: str, seed: int, epochs: int, folds: int,
    patience: int, args: argparse.Namespace, device: torch.device, run_dir: Path,
    exc: Exception,
) -> dict[str, Any]:
    return {
        "status": "failed",
        "id": trial_id,
        "base_id": config_id(cfg),
        "tag": tag,
        "seed": seed,
        "dataset": args.dataset,
        "epochs": epochs,
        "folds": folds,
        "patience": patience,
        "device": str(device),
        "accuracy": "",
        "macro_f1": "",
        "elapsed_seconds": "",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "log_file": str(run_dir / "logs" / f"{trial_id}.log"),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "config": asdict(cfg),
    }


# =====================================================================
# Trial bookkeeping (resumable JSON/CSV ledger, grows across all generations)
# =====================================================================

def load_trials(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_trials(trials: list[dict[str, Any]], run_dir: Path) -> None:
    json_path = run_dir / "trials.json"
    csv_path = run_dir / "trials.csv"
    tmp_path = run_dir / "trials.json.tmp"

    tmp_path.write_text(json.dumps(trials, indent=2, default=str), encoding="utf-8")
    tmp_path.replace(json_path)

    fields = [
        "status", "id", "base_id", "tag", "seed", "epochs", "folds",
        "accuracy", "macro_f1", "elapsed_seconds", "completed_at", "log_file",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for item in trials:
            writer.writerow({key: item.get(key, "") for key in fields})


def _score(trial: dict[str, Any], key: str) -> float:
    try:
        value = float(trial.get(key, -1.0))
        return -1.0 if np.isnan(value) else value
    except (TypeError, ValueError):
        return -1.0


def completed_ids(trials: list[dict[str, Any]]) -> set[str]:
    return {t["id"] for t in trials if t.get("status") == "completed"}


def completed(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [t for t in trials if t.get("status") == "completed"]


def rank(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(trials, key=lambda t: (_score(t, "macro_f1"), _score(t, "accuracy")), reverse=True)


def best_config_per_base_id(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Latest/best fidelity result seen so far for each distinct config."""
    best: dict[str, dict[str, Any]] = {}
    for t in rank(trials):
        bid = t["base_id"]
        if bid not in best:
            best[bid] = t
    return best


def print_leaderboard(trials: list[dict[str, Any]], title: str, top_n: int = 12) -> None:
    done = rank(list(best_config_per_base_id(trials).values()))
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    if not done:
        print("No completed trials yet.")
        return
    for i, t in enumerate(done[:top_n], start=1):
        print(
            f"{i:>2}. [{t.get('tag', '?'):<10}] {t['id']:<26} "
            f"Macro-F1={_score(t, 'macro_f1'):.4f}  "
            f"Accuracy={_score(t, 'accuracy'):.4f}  "
            f"(epochs={t.get('epochs')} folds={t.get('folds')})"
        )


# =====================================================================
# Fidelity ramp
# =====================================================================

def fidelity_for_generation(gen: int, args: argparse.Namespace) -> tuple[int, int, int]:
    """Linearly ramp epochs/folds/patience from min -> max over
    --ramp-generations, then hold at max forever after."""
    t = 1.0 if args.ramp_generations <= 0 else min(1.0, gen / args.ramp_generations)
    epochs = int(round(args.min_epochs + t * (args.max_epochs - args.min_epochs)))
    folds = int(round(args.min_folds + t * (args.max_folds - args.min_folds)))
    patience = int(round(args.min_patience + t * (args.max_patience - args.min_patience)))
    return epochs, folds, patience


# =====================================================================
# Running a batch of (config, seed) trials, with resume + optional caps
# =====================================================================

class StopSearch(Exception):
    """Raised internally when a hard cap (time/trials/generations) is hit."""


def run_batch(
    tag: str, plan: list[tuple[Config, int]], epochs: int, folds: int, patience: int,
    events: list[Any], args: argparse.Namespace, run_dir: Path, device: torch.device,
    trials: list[dict[str, Any]], deadline: float, max_trials: int,
) -> list[dict[str, Any]]:
    done_ids = completed_ids(trials)
    total = len(plan)

    for index, (cfg, seed) in enumerate(plan, start=1):
        trial_id = f"{config_id(cfg)}_{tag}_seed{seed}"
        if trial_id in done_ids and not args.rerun:
            print(f"[{tag} {index}/{total}] SKIP (already done): {trial_id}")
            continue

        if deadline != float("inf") and time.time() >= deadline:
            print(f"\n[{tag}] Time budget reached. Stopping the search.")
            raise StopSearch()
        if max_trials > 0 and len(completed(trials)) >= max_trials:
            print(f"\n[{tag}] Trial cap ({max_trials}) reached. Stopping the search.")
            raise StopSearch()

        eta = "no limit" if deadline == float("inf") else f"~{(deadline - time.time()) / 3600:.1f} h left"
        print(f"\n[{tag} {index}/{total}] RUN: {trial_id}  ({eta})")
        set_seed(seed)

        try:
            result = run_trial(trial_id, cfg, tag, epochs, folds, patience, seed, events, args, run_dir, device)
        except KeyboardInterrupt:
            print("\nInterrupted. Completed trials are already saved. Rerun the same command to resume.")
            save_trials(trials, run_dir)
            print_leaderboard(trials, "LEADERBOARD (interrupted)")
            raise
        except Exception as exc:  # noqa: BLE001 - log and keep the search alive
            result = make_failed_result(trial_id, cfg, tag, seed, epochs, folds, patience, args, device, run_dir, exc)
            print(result["traceback"])

        trials = [t for t in trials if t.get("id") != trial_id]
        trials.append(result)
        save_trials(trials, run_dir)
        print_leaderboard(trials, f"LEADERBOARD (after {tag})")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return trials


# =====================================================================
# Confirmation runs: full-fidelity, multi-seed, on the current best
# =====================================================================

def run_confirmation(
    trials: list[dict[str, Any]], events: list[Any], args: argparse.Namespace,
    run_dir: Path, device: torch.device, deadline: float, max_trials: int,
) -> tuple[list[dict[str, Any]], Optional[float]]:
    """Returns (trials, confirmed_macro_f1). confirmed_macro_f1 is None if
    no confirmation could be computed (e.g. nothing completed yet)."""
    top = rank(list(best_config_per_base_id(trials).values()))[: args.confirm_topk]
    if not top:
        return trials, None

    seeds = [args.seed + 1000 + i for i in range(args.confirm_seeds)]
    plan = [(Config(**t["config"]), seed) for t in top for seed in seeds]

    print("\n" + "#" * 88)
    print(f"CONFIRMATION RUN: top {len(top)} config(s) x {len(seeds)} seed(s) at max fidelity")
    print("#" * 88)

    trials = run_batch(
        "confirm", plan, args.max_epochs, args.max_folds, args.max_patience,
        events, args, run_dir, device, trials, deadline, max_trials,
    )
    confirmed_f1 = write_confirmed_best(trials, run_dir)
    return trials, confirmed_f1


def write_confirmed_best(trials: list[dict[str, Any]], run_dir: Path) -> Optional[float]:
    confirm_trials = completed([t for t in trials if t.get("tag") == "confirm"])
    if not confirm_trials:
        return None

    groups: dict[str, list[dict[str, Any]]] = {}
    for t in confirm_trials:
        groups.setdefault(t["base_id"], []).append(t)

    aggregated = []
    for base_id, group in groups.items():
        accs = [_score(t, "accuracy") for t in group]
        f1s = [_score(t, "macro_f1") for t in group]
        aggregated.append(
            {
                **rank(group)[0],
                "accuracy": round(float(np.mean(accs)), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                "accuracy_std": round(float(np.std(accs)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
                "n_seeds": len(group),
            }
        )
    aggregated = rank(aggregated)
    best = aggregated[0]

    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "macro_f1_mean": best["macro_f1"],
        "macro_f1_std": best["macro_f1_std"],
        "accuracy_mean": best["accuracy"],
        "accuracy_std": best["accuracy_std"],
        "n_seeds": best["n_seeds"],
        "config": best["config"],
        "log_file": best.get("log_file", ""),
        "runner_up_configs": [a["config"] for a in aggregated[1:3]],
    }
    (run_dir / "CONFIRMED_BEST.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "CONFIRMED best configuration (full fidelity, averaged over seeds)",
        f"Last updated : {payload['updated_at']}",
        f"Macro-F1     : {payload['macro_f1_mean']:.6f}  (+/- {payload['macro_f1_std']:.4f}, n={payload['n_seeds']} seeds)",
        f"Accuracy     : {payload['accuracy_mean']:.6f}  (+/- {payload['accuracy_std']:.4f})",
        "Config:",
        json.dumps(payload["config"], indent=2),
    ]
    (run_dir / "CONFIRMED_BEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nCONFIRMED_BEST.txt updated -> Macro-F1={payload['macro_f1_mean']:.4f} Accuracy={payload['accuracy_mean']:.4f}")
    return payload["macro_f1_mean"]


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unbounded generational hyperparameter search for ICP-BGCN."
    )
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--dataset", choices=["Twitter15", "Twitter16"], default="Twitter15")
    parser.add_argument("--output-dir", default="experiment_runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--encoders", default="cardiffnlp/twitter-roberta-base,bert-base-uncased",
        help="Comma-separated HF model names to sample from.",
    )

    # The search stops on its own once it has CONVERGED (see below). These
    # are just extra safety valves in case you also want a hard ceiling.
    parser.add_argument("--hours", type=float, default=0.0, help="0 = no time ceiling (default).")
    parser.add_argument("--max-trials", type=int, default=0, help="0 = no trial ceiling (default).")
    parser.add_argument("--max-generations", type=int, default=0, help="0 = no generation ceiling (default).")

    # Convergence-based stopping (this is what actually ends the run).
    parser.add_argument(
        "--min-generations", type=int, default=10,
        help="Never declare convergence before at least this many generations have run, "
             "so it doesn't stop on early noise.",
    )
    parser.add_argument(
        "--convergence-patience", type=int, default=4,
        help="Stop once this many CONSECUTIVE confirmation rounds in a row fail to improve "
             "the confirmed Macro-F1 by more than --min-improvement.",
    )
    parser.add_argument(
        "--min-improvement", type=float, default=0.003,
        help="Minimum absolute Macro-F1 gain in a confirmation round to count as real "
             "progress (and reset the convergence counter). Default 0.003 = 0.3 points.",
    )

    # Generation sizing
    parser.add_argument("--gen0-trials", type=int, default=120, help="Size of the initial wide random scan.")
    parser.add_argument("--gen-size", type=int, default=30, help="Children bred from elites each generation.")
    parser.add_argument("--elite-size", type=int, default=10, help="How many top configs to breed children from.")
    parser.add_argument("--fresh-inject", type=int, default=8, help="Brand-new random configs injected each generation.")

    # Fidelity ramp (low -> high over the first --ramp-generations generations, then held at max)
    parser.add_argument("--ramp-generations", type=int, default=8)
    parser.add_argument("--min-epochs", type=int, default=12)
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--min-folds", type=int, default=2)
    parser.add_argument("--max-folds", type=int, default=5)
    parser.add_argument("--min-patience", type=int, default=6)
    parser.add_argument("--max-patience", type=int, default=25)

    # Confirmation runs
    parser.add_argument("--confirm-every", type=int, default=3, help="Generations between confirmation runs.")
    parser.add_argument("--confirm-topk", type=int, default=2)
    parser.add_argument("--confirm-seeds", type=int, default=3)

    parser.add_argument("--bert-batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke test: tiny generation sizes and fidelities, 2 generations, to sanity-check the pipeline.",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# Main
# =====================================================================

def main() -> int:
    args = parse_args()
    device = select_device(args.device)
    encoders = [e.strip() for e in args.encoders.split(",") if e.strip()]

    if args.quick:
        args.gen0_trials = 4
        args.gen_size = 2
        args.elite_size = 2
        args.fresh_inject = 1
        args.ramp_generations = 1
        args.min_epochs, args.max_epochs = 3, 5
        args.min_folds, args.max_folds = 2, 2
        args.min_patience, args.max_patience = 3, 5
        args.confirm_every = 1
        args.confirm_seeds = 1
        args.max_generations = 2
        args.min_generations = 1
        args.convergence_patience = 1
        args.min_improvement = 0.0

    run_dir = Path(args.output_dir) / args.dataset
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_path = run_dir / "trials.json"
    gen_state_path = run_dir / "generation_state.json"

    trials = load_trials(trials_path)
    gen_state = {"next_generation": 0, "best_confirmed_f1": None, "stale_rounds": 0}
    if gen_state_path.exists():
        try:
            gen_state = json.loads(gen_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    deadline = time.time() + args.hours * 3600 if args.hours > 0 else float("inf")

    print(f"Device        : {device}")
    if device.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(device)}")
    print(f"Dataset       : {args.dataset}")
    print(f"Output        : {run_dir.resolve()}")
    print(f"Encoders      : {encoders}")
    print(f"Time ceiling  : {'none' if deadline == float('inf') else f'{args.hours} h'}")
    print(f"Trial ceiling : {'none' if args.max_trials <= 0 else args.max_trials}")
    print(f"Gen ceiling   : {'none' if args.max_generations <= 0 else args.max_generations}")
    print(
        f"Stops when    : {args.convergence_patience} confirmation rounds in a row improve "
        f"Macro-F1 by < {args.min_improvement}, after at least {args.min_generations} generations"
    )
    print(f"Resuming from : generation {gen_state['next_generation']} ({len(completed(trials))} trials already done)")

    events = load_dataset(args.data_dir, args.dataset)
    print(f"Events        : {len(events)}")

    rng = random.Random(args.seed + gen_state["next_generation"])  # keeps resumes reasonably varied

    best_confirmed_f1 = gen_state.get("best_confirmed_f1")
    stale_rounds = gen_state.get("stale_rounds", 0)
    converged = False

    try:
        gen = gen_state["next_generation"]
        while args.max_generations <= 0 or gen < args.max_generations:
            epochs, folds, patience = fidelity_for_generation(gen, args)

            if gen == 0:
                configs = [sample_config(rng, encoders) for _ in range(args.gen0_trials)]
                tag = "gen0"
            else:
                elites = rank(list(best_config_per_base_id(trials).values()))[: args.elite_size]
                configs = [Config(**t["config"]) for t in elites]  # re-check elites at new fidelity
                pool = elites or rank(list(best_config_per_base_id(trials).values()))
                for _ in range(args.gen_size):
                    if pool:
                        base = Config(**rng.choice(pool)["config"])
                        configs.append(sample_config(rng, encoders, base=base))
                    else:
                        configs.append(sample_config(rng, encoders))
                for _ in range(args.fresh_inject):
                    configs.append(sample_config(rng, encoders))
                tag = f"gen{gen}"

            plan = [(cfg, args.seed) for cfg in configs]
            print(f"\n{'#' * 88}\nGENERATION {gen}  (tag={tag}, epochs={epochs}, folds={folds}, patience={patience}, trials={len(plan)})\n{'#' * 88}")

            trials = run_batch(tag, plan, epochs, folds, patience, events, args, run_dir, device, trials, deadline, args.max_trials)

            if args.confirm_every > 0 and gen % args.confirm_every == 0:
                trials, confirmed_f1 = run_confirmation(trials, events, args, run_dir, device, deadline, args.max_trials)

                if confirmed_f1 is not None:
                    if best_confirmed_f1 is None or confirmed_f1 > best_confirmed_f1 + args.min_improvement:
                        print(
                            f"\nProgress: confirmed Macro-F1 improved "
                            f"{('N/A' if best_confirmed_f1 is None else f'{best_confirmed_f1:.4f}')} -> "
                            f"{confirmed_f1:.4f}. Convergence counter reset."
                        )
                        best_confirmed_f1 = confirmed_f1
                        stale_rounds = 0
                    else:
                        stale_rounds += 1
                        print(
                            f"\nNo meaningful improvement this round "
                            f"(confirmed={confirmed_f1:.4f}, best={best_confirmed_f1:.4f}, "
                            f"threshold={args.min_improvement}). "
                            f"Stale rounds: {stale_rounds}/{args.convergence_patience}."
                        )

                gen_state["best_confirmed_f1"] = best_confirmed_f1
                gen_state["stale_rounds"] = stale_rounds

                if gen + 1 >= args.min_generations and stale_rounds >= args.convergence_patience:
                    print(
                        f"\n{'*' * 88}\nCONVERGED: Macro-F1 has plateaued at {best_confirmed_f1:.4f} for "
                        f"{stale_rounds} confirmation rounds in a row. Stopping the search.\n{'*' * 88}"
                    )
                    converged = True

            gen += 1
            gen_state["next_generation"] = gen
            gen_state_path.write_text(json.dumps(gen_state, indent=2), encoding="utf-8")

            if converged:
                break

    except StopSearch:
        pass
    except KeyboardInterrupt:
        print("\nStopped by user.")

    trials, _ = run_confirmation(trials, events, args, run_dir, device, float("inf"), 0)
    save_trials(trials, run_dir)
    print_leaderboard(trials, "FINAL OVERALL LEADERBOARD", top_n=20)
    print(f"\nSee {run_dir / 'CONFIRMED_BEST.txt'} for the trustworthy final answer.")
    if not converged:
        print("Rerun the exact same command any time to keep searching -- it resumes automatically.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user. Rerun the same command to resume from the last checkpoint.")
        raise SystemExit(130)