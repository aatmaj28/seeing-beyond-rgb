"""Train the SmallResNet CNN on one input mode, then evaluate it on the test set once.

    python models/cnn/train.py --mode rgb
    python models/cnn/train.py --mode all --epochs 30 --lr 1e-3 --batch-size 128
    python models/cnn/train.py --mode rgb_idx --quick     # 1 epoch on a few batches (smoke test)

Per epoch we track train loss/accuracy and val loss/accuracy/macro F1. The
checkpoint with the best val macro F1 is kept, and only that model is
evaluated on the test set, exactly once.

Outputs for a full run:
    checkpoints/cnn_{mode}.pt                   best checkpoint (gitignored)
    outputs/results/cnn_{mode}.json             final metrics and run settings
    outputs/results/cnn_{mode}_history.csv      per-epoch metrics
    outputs/results/summary.csv                 one row per (model, mode), shared by all models
    outputs/figures/cnn_{mode}_confusion.png    normalized test confusion matrix
    outputs/figures/cnn_{mode}_curves.png       loss and accuracy per epoch

A --quick run writes the same files under outputs/quick/ (gitignored) and
checkpoints/cnn_{mode}_quick.pt, so smoke tests never overwrite real results.

A --seed-run (used by scripts/run_cnn_seeds.py) adds _seed{seed} to the
checkpoint, JSON, and history names, and skips summary.csv and the figures;
the aggregate step of run_cnn_seeds.py builds those from all seeds.

The result JSON is always written last, so it only exists for a finished run.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from torch import nn  # noqa: E402

# Make the repository root importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.cnn.model import SmallResNet, count_parameters  # noqa: E402
from src.constants import CLASS_NAMES, MODE_CHANNELS, MODES, NUM_CLASSES  # noqa: E402
from src.data.dataset import get_dataloaders  # noqa: E402
from src.utils import PROJECT_ROOT, get_device, get_path, load_config, set_seed  # noqa: E402

MODEL_NAME = "cnn"
QUICK_BATCHES = 5          # batches per split in --quick mode
WEIGHT_DECAY = 1e-4
# The last three columns are filled in for models run with several seeds (mean +- std);
# they stay empty for single runs of other models.
SUMMARY_COLUMNS = ["model", "mode", "test_accuracy", "test_macro_f1", "train_time_seconds",
                   "test_accuracy_std", "test_macro_f1_std", "n_seeds"]

# Chart colors: two categorical slots (train, val), text inks, and chart chrome.
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL_BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the SmallResNet CNN on one input mode.")
    parser.add_argument("--mode", required=True, choices=MODES, help="input mode")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=None,
                        help="DataLoader workers (default: value in configs/default.yaml)")
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke test: 1 epoch on {QUICK_BATCHES} batches per split")
    parser.add_argument("--seed-run", action="store_true",
                        help="one run of a multi-seed experiment: add _seed{seed} to the output names "
                             "and skip summary.csv and figures (see scripts/run_cnn_seeds.py)")
    return parser.parse_args(argv)


def run_epoch(model, loader, device, criterion, optimizer=None, max_batches=None):
    """One pass over `loader`. Trains when an optimizer is given, otherwise evaluates.

    Returns (mean loss, true labels, predicted labels) as NumPy arrays.
    Loss and predictions are accumulated on the device and copied back once
    at the end, which avoids a GPU/MPS sync on every batch.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    labels, preds = [], []
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * len(y)
            labels.append(y)
            preds.append(logits.detach().argmax(dim=1))
    y_true = torch.cat(labels).cpu().numpy()
    y_pred = torch.cat(preds).cpu().numpy()
    return total_loss.item() / len(y_true), y_true, y_pred


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=range(NUM_CLASSES), zero_division=0))


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------
def update_summary(path, row):
    """Insert or replace the row for (row["model"], row["mode"]) in summary.csv.

    Rows from other models are left untouched, so every teammate can write
    to the same file. Columns missing from `row` stay empty for a new row and
    keep their old value for a replaced row.
    """
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        match = (df["model"] == row["model"]) & (df["mode"] == row["mode"])
        if match.any():
            for key, value in row.items():
                df.loc[match, key] = value
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    columns = SUMMARY_COLUMNS + [c for c in df.columns if c not in SUMMARY_COLUMNS]
    df = df.reindex(columns=columns)
    df["n_seeds"] = df["n_seeds"].astype("Int64")   # write 3, not 3.0 (empty stays empty)
    df.to_csv(path, index=False)


def write_json_atomic(path, data):
    """Write JSON to a temporary file, then rename it, so `path` is never half-written."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _style_axes(ax):
    """Recessive chart chrome: hairline grid, light axis lines, secondary-ink ticks."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)


def plot_curves(history, best_epoch, mode, path):
    """Two panels: loss and accuracy per epoch, train vs. val, with the best epoch marked."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = history["epoch"]
    marker = "o" if len(history) < 3 else None  # a 1-epoch run would otherwise draw nothing
    panels = [("Loss", "train_loss", "val_loss"), ("Accuracy", "train_acc", "val_acc")]
    for ax, (title, train_col, val_col) in zip(axes, panels):
        for col, color, label in ((train_col, TRAIN_COLOR, "train"), (val_col, VAL_COLOR, "val")):
            ax.plot(epochs, history[col], color=color, linewidth=2, marker=marker, label=label)
        ax.axvline(best_epoch, color=AXIS, linestyle="--", linewidth=1, label=f"best epoch ({best_epoch})")

        # Direct labels at the line ends (text ink), pushed apart if the lines end close together.
        end_train, end_val = history[train_col].iloc[-1], history[val_col].iloc[-1]
        lo, hi = ax.get_ylim()
        nudge = 6 if abs(end_train - end_val) < 0.05 * (hi - lo) else 0
        train_up = end_train >= end_val
        for end, label, up in ((end_train, "train", train_up), (end_val, "val", not train_up)):
            ax.annotate(label, (epochs.iloc[-1], end), xytext=(6, nudge if up else -nudge),
                        textcoords="offset points", va="center", fontsize=9, color=INK_SECONDARY)

        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Epoch", color=INK_SECONDARY, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
        _style_axes(ax)
    fig.suptitle(f"CNN, {mode} mode: training curves", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, mode, test_acc, test_f1, path):
    """Confusion matrix normalized by true class (each row sums to 1)."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if norm[i, j] >= 0.005:  # label only non-empty cells
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if norm[i, j] > 0.5 else INK)
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=45, ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=9, color=INK)
    ax.set_xlabel("Predicted class", color=INK_SECONDARY)
    ax.set_ylabel("True class", color=INK_SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Share of true class", color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.set_title(f"CNN, {mode} mode: test confusion matrix (row-normalized)\n"
                 f"accuracy {test_acc:.4f}, macro F1 {test_f1:.4f}", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    config = load_config()
    config["seed"] = args.seed            # also seeds the train loader's shuffling
    set_seed(args.seed)
    device = get_device()

    epochs = 1 if args.quick else args.epochs
    max_batches = QUICK_BATCHES if args.quick else None
    tag = f"{MODEL_NAME}_{args.mode}" + (f"_seed{args.seed}" if args.seed_run else "")

    if args.quick:
        results_dir = PROJECT_ROOT / "outputs" / "quick" / "results"
        figures_dir = PROJECT_ROOT / "outputs" / "quick" / "figures"
        checkpoint_path = PROJECT_ROOT / "checkpoints" / f"{tag}_quick.pt"
    else:
        results_dir = PROJECT_ROOT / "outputs" / "results"
        figures_dir = get_path(config, "figures_dir")
        checkpoint_path = PROJECT_ROOT / "checkpoints" / f"{tag}.pt"
    for folder in (results_dir, figures_dir, checkpoint_path.parent):
        folder.mkdir(parents=True, exist_ok=True)

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        args.mode, batch_size=args.batch_size, augment_train=True,
        num_workers=args.num_workers, config=config,
    )

    # Model, loss, optimizer, schedule
    in_channels = len(MODE_CHANNELS[args.mode])
    model = SmallResNet(in_channels, num_classes=NUM_CLASSES).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Mode: {args.mode} ({in_channels} channels) | device: {device} | "
          f"parameters: {n_params:,} | epochs: {epochs}{' (quick)' if args.quick else ''}")

    # Training loop
    history = []
    best_f1, best_epoch = -1.0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, y_tr, p_tr = run_epoch(model, train_loader, device, criterion, optimizer, max_batches)
        val_loss, y_val, p_val = run_epoch(model, val_loader, device, criterion, None, max_batches)
        scheduler.step()

        row = {
            "epoch": epoch, "lr": lr,
            "train_loss": train_loss, "train_acc": accuracy(y_tr, p_tr),
            "val_loss": val_loss, "val_acc": accuracy(y_val, p_val), "val_macro_f1": macro_f1(y_val, p_val),
            "epoch_seconds": time.time() - t0,
        }
        history.append(row)

        is_best = row["val_macro_f1"] > best_f1
        if is_best:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "mode": args.mode,
                        "in_channels": in_channels, "val_macro_f1": best_f1, "args": vars(args)},
                       checkpoint_path)
        print(f"epoch {epoch:2d}/{epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f} | "
              f"{row['epoch_seconds']:.1f}s{'  *best' if is_best else ''}", flush=True)
    train_time = time.time() - start

    # Test: load the best checkpoint and evaluate exactly once.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    _, y_test, p_test = run_epoch(model, test_loader, device, criterion, None, max_batches)
    test_acc, test_f1 = accuracy(y_test, p_test), macro_f1(y_test, p_test)
    per_class = f1_score(y_test, p_test, average=None, labels=range(NUM_CLASSES), zero_division=0)
    cm = confusion_matrix(y_test, p_test, labels=range(NUM_CLASSES))

    # Save everything. The JSON goes last: it marks the run as finished.
    history_df = pd.DataFrame(history)
    history_df.to_csv(results_dir / f"{tag}_history.csv", index=False)

    if not args.seed_run:
        update_summary(results_dir / "summary.csv", {
            "model": MODEL_NAME, "mode": args.mode,
            "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4),
            "train_time_seconds": round(train_time, 1),
            "test_accuracy_std": None, "test_macro_f1_std": None, "n_seeds": 1,
        })
        plot_confusion(cm, args.mode, test_acc, test_f1, figures_dir / f"{tag}_confusion.png")
        plot_curves(history_df, best_epoch, args.mode, figures_dir / f"{tag}_curves.png")

    result = {
        "model": MODEL_NAME,
        "architecture": "SmallResNet",
        "mode": args.mode,
        "in_channels": in_channels,
        "params": n_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "per_class_f1": {name: round(float(f), 4) for name, f in zip(CLASS_NAMES, per_class)},
        "confusion_matrix": cm.tolist(),
        "train_time_seconds": round(train_time, 1),
        "seed": args.seed,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": WEIGHT_DECAY,
        "device": str(device),
        "quick": args.quick,
    }
    write_json_atomic(results_dir / f"{tag}.json", result)

    print(f"Best epoch {best_epoch} (val macro F1 {best_f1:.4f}) | "
          f"TEST accuracy {test_acc:.4f}, macro F1 {test_f1:.4f} | train time {train_time / 60:.1f} min")
    print(f"Results in {results_dir.relative_to(PROJECT_ROOT)}/"
          + ("" if args.seed_run else f" and {figures_dir.relative_to(PROJECT_ROOT)}/"))
    return result


if __name__ == "__main__":
    main()
