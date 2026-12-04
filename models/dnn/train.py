"""Train the MLP on one input mode and seed, then evaluate it on the test set once.

    python models/dnn/train.py --mode rgb --seed 42
    python models/dnn/train.py --mode all --seed 43
    python models/dnn/train.py --mode rgb_idx --quick     # 1 epoch on a few batches (smoke test)

Same protocol as the CNN (models/cnn/train.py), for a fair comparison: AdamW
(lr 1e-3, weight decay 1e-4), cosine schedule, 30 epochs, batch size 128, the
same flips / 90-degree rotations, the checkpoint with the best val macro F1,
and one evaluation on the test set. The seed changes only weight
initialization, augmentation and batch order; the split is the fixed seed 42 one.

Outputs for a full run:
    checkpoints/dnn_{mode}_seed{seed}.pt                best checkpoint (gitignored)
    outputs/results/dnn_{mode}_seed{seed}.json          final metrics and run settings (written last)
    outputs/results/dnn_{mode}_seed{seed}_history.csv   per-epoch metrics
Seeds are combined by models/dnn/aggregate.py. A --quick run writes under outputs/quick/.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

# Make the repository root importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.cnn.train import (  # noqa: E402
    QUICK_BATCHES, WEIGHT_DECAY, accuracy, macro_f1, run_epoch, write_json_atomic,
)
from models.dnn.model import MLP, count_parameters  # noqa: E402
from src.constants import CLASS_NAMES, MODE_CHANNELS, MODES, NUM_CLASSES  # noqa: E402
from src.data.dataset import get_dataloaders  # noqa: E402
from src.utils import PROJECT_ROOT, get_device, load_config, set_seed  # noqa: E402

MODEL_NAME = "dnn"
HIDDEN = (512, 256)
DROPOUT = 0.3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the MLP on one input mode.")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=None,
                        help="DataLoader workers (default: value in configs/default.yaml)")
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke test: 1 epoch on {QUICK_BATCHES} batches per split")
    return parser.parse_args(argv)


def run_paths(mode, seed, quick):
    """(results_dir, json path, history path, checkpoint path) for one run."""
    tag = f"{MODEL_NAME}_{mode}_seed{seed}"
    results_dir = PROJECT_ROOT / "outputs" / ("quick" if quick else "") / "results"
    checkpoint = PROJECT_ROOT / "checkpoints" / f"{tag}{'_quick' if quick else ''}.pt"
    return results_dir, results_dir / f"{tag}.json", results_dir / f"{tag}_history.csv", checkpoint


def main(argv=None):
    args = parse_args(argv)
    config = load_config()
    config["seed"] = args.seed            # also seeds the train loader's shuffling
    set_seed(args.seed)
    device = get_device()

    epochs = 1 if args.quick else args.epochs
    max_batches = QUICK_BATCHES if args.quick else None
    results_dir, json_path, history_path, checkpoint_path = run_paths(args.mode, args.seed, args.quick)
    for folder in (results_dir, checkpoint_path.parent):
        folder.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        args.mode, batch_size=args.batch_size, augment_train=True,
        num_workers=args.num_workers, config=config,
    )
    in_channels = len(MODE_CHANNELS[args.mode])
    model = MLP(in_channels, num_classes=NUM_CLASSES, hidden=HIDDEN, dropout=DROPOUT).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    print(f"DNN | mode: {args.mode} ({in_channels} channels) | seed {args.seed} | device: {device} | "
          f"parameters: {n_params:,} | epochs: {epochs}{' (quick)' if args.quick else ''}", flush=True)

    history, best_f1, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, y_tr, p_tr = run_epoch(model, train_loader, device, criterion, optimizer, max_batches)
        val_loss, y_val, p_val = run_epoch(model, val_loader, device, criterion, None, max_batches)
        scheduler.step()
        row = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": accuracy(y_tr, p_tr),
               "val_loss": val_loss, "val_acc": accuracy(y_val, p_val), "val_macro_f1": macro_f1(y_val, p_val),
               "epoch_seconds": time.time() - t0}
        history.append(row)
        is_best = row["val_macro_f1"] > best_f1
        if is_best:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "mode": args.mode,
                        "in_channels": in_channels, "val_macro_f1": best_f1, "args": vars(args)}, checkpoint_path)
        print(f"epoch {epoch:2d}/{epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f} | "
              f"{row['epoch_seconds']:.1f}s{'  *best' if is_best else ''}", flush=True)
    train_time = time.time() - start

    # Test: load the best checkpoint and evaluate exactly once.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state"])
    _, y_test, p_test = run_epoch(model, test_loader, device, criterion, None, max_batches)
    test_acc, test_f1 = accuracy(y_test, p_test), macro_f1(y_test, p_test)
    per_class = f1_score(y_test, p_test, average=None, labels=range(NUM_CLASSES), zero_division=0)
    cm = confusion_matrix(y_test, p_test, labels=range(NUM_CLASSES))

    pd.DataFrame(history).to_csv(history_path, index=False)
    result = {
        "model": MODEL_NAME, "architecture": f"MLP {list(HIDDEN)}, batch norm, ReLU, dropout {DROPOUT}",
        "mode": args.mode, "in_channels": in_channels, "params": n_params, "epochs": epochs,
        "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4),
        "per_class_f1": {name: round(float(f), 4) for name, f in zip(CLASS_NAMES, per_class)},
        "confusion_matrix": cm.tolist(), "train_time_seconds": round(train_time, 1),
        "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size, "weight_decay": WEIGHT_DECAY,
        "device": str(device), "quick": args.quick,
    }
    write_json_atomic(json_path, result)   # written last: marks the run as finished
    print(f"Best epoch {best_epoch} (val macro F1 {best_f1:.4f}) | TEST accuracy {test_acc:.4f}, "
          f"macro F1 {test_f1:.4f} | train time {train_time / 60:.1f} min", flush=True)
    return result


if __name__ == "__main__":
    main()
