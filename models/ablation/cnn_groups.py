"""CNN band-group ablation: train the CNN on `all` with one band group removed.

    python models/ablation/cnn_groups.py --group red_edge
    python models/ablation/cnn_groups.py --group swir --quick     # smoke test

Exactly the seed 42 recipe of models/cnn/train.py (SmallResNet, AdamW lr 1e-3 and
weight decay 1e-4, cosine schedule, 30 epochs, batch size 128, flips / 90-degree
rotations, best checkpoint by val macro F1, one test evaluation), on the 13 bands
minus one group. The result is compared with the saved seed 42 `all` run
(outputs/results/cnn_all.json) by models/ablation/aggregate.py. Single-seed
differences below about 0.2 points of macro F1 are within run-to-run noise.

Outputs: outputs/results/ablation_cnn_drop_{group}.json (written last) and
_history.csv; checkpoints/ablation_cnn_drop_{group}.pt (gitignored).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.ablation.bands import BAND_GROUPS, bands_without  # noqa: E402
from models.cnn.model import SmallResNet, count_parameters  # noqa: E402
from models.cnn.train import (  # noqa: E402
    QUICK_BATCHES, WEIGHT_DECAY, accuracy, macro_f1, run_epoch, write_json_atomic,
)
from src.constants import CLASS_NAMES, NUM_CLASSES, SPLITS  # noqa: E402
from src.data.dataset import EuroSATDataset  # noqa: E402
from src.data.normalize import get_mean_std, load_stats  # noqa: E402
from src.utils import PROJECT_ROOT, get_device, load_config, set_seed  # noqa: E402

SEED, EPOCHS, LR, BATCH_SIZE = 42, 30, 1e-3, 128   # the seed 42 CNN settings


class BandSubsetDataset(EuroSATDataset):
    """EuroSATDataset in `all` mode, but serving only the given bands (normalized with train stats)."""

    def __init__(self, split, bands, normalize=True, augment=False, config=None):
        config = config or load_config()
        super().__init__(split, "all", normalize=normalize, augment=augment, config=config)
        self.channel_names = list(bands)
        if normalize:
            self.mean, self.std = get_mean_std(self.channel_names, load_stats(config))


def band_subset_loaders(bands, config, batch_size=BATCH_SIZE, num_workers=None):
    """Train / val / test loaders built like src.data.dataset.get_dataloaders, for a band subset."""
    num_workers = config["loader"]["num_workers"] if num_workers is None else num_workers
    generator = torch.Generator().manual_seed(config["seed"])
    loaders = []
    for split in SPLITS:
        is_train = split == "train"
        dataset = BandSubsetDataset(split, bands, augment=is_train, config=config)
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=is_train,
                                  generator=generator if is_train else None, num_workers=num_workers,
                                  pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0))
    return tuple(loaders)


def run_paths(group, quick):
    tag = f"ablation_cnn_drop_{group}"
    results_dir = PROJECT_ROOT / "outputs" / ("quick" if quick else "") / "results"
    checkpoint = PROJECT_ROOT / "checkpoints" / f"{tag}{'_quick' if quick else ''}.pt"
    return results_dir, results_dir / f"{tag}.json", results_dir / f"{tag}_history.csv", checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CNN on all bands minus one group.")
    parser.add_argument("--group", required=True, choices=list(BAND_GROUPS))
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    config = load_config()
    config["seed"] = SEED
    set_seed(SEED)
    device = get_device()
    epochs = 1 if args.quick else EPOCHS
    max_batches = QUICK_BATCHES if args.quick else None
    results_dir, json_path, history_path, checkpoint_path = run_paths(args.group, args.quick)
    for folder in (results_dir, checkpoint_path.parent):
        folder.mkdir(parents=True, exist_ok=True)

    bands = bands_without(BAND_GROUPS[args.group])
    train_loader, val_loader, test_loader = band_subset_loaders(bands, config, num_workers=args.num_workers)
    model = SmallResNet(len(bands), num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    print(f"CNN ablation | without {args.group} ({' '.join(BAND_GROUPS[args.group])}) | {len(bands)} bands | "
          f"device: {device} | parameters: {count_parameters(model):,} | epochs: {epochs}", flush=True)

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
        if row["val_macro_f1"] > best_f1:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "bands": bands}, checkpoint_path)
        print(f"epoch {epoch:2d}/{epochs} | train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f} "
              f"F1 {row['val_macro_f1']:.4f} | {row['epoch_seconds']:.1f}s"
              f"{'  *best' if best_epoch == epoch else ''}", flush=True)
    train_time = time.time() - start

    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state"])
    _, y_test, p_test = run_epoch(model, test_loader, device, criterion, None, max_batches)
    per_class = f1_score(y_test, p_test, average=None, labels=range(NUM_CLASSES), zero_division=0)
    pd.DataFrame(history).to_csv(history_path, index=False)
    result = {
        "model": "cnn", "experiment": "band group ablation", "mode": "all", "dropped_group": args.group,
        "dropped_bands": BAND_GROUPS[args.group], "bands": bands, "in_channels": len(bands),
        "epochs": epochs, "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(accuracy(y_test, p_test), 4), "test_macro_f1": round(macro_f1(y_test, p_test), 4),
        "per_class_f1": {name: round(float(f), 4) for name, f in zip(CLASS_NAMES, per_class)},
        "confusion_matrix": confusion_matrix(y_test, p_test, labels=range(NUM_CLASSES)).tolist(),
        "train_time_seconds": round(train_time, 1), "seed": SEED, "lr": LR, "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY, "device": str(device), "quick": args.quick,
    }
    write_json_atomic(json_path, result)   # written last: marks the run as finished
    print(f"Best epoch {best_epoch} | TEST accuracy {result['test_accuracy']:.4f}, macro F1 "
          f"{result['test_macro_f1']:.4f} | train time {train_time / 60:.1f} min", flush=True)
    return result


if __name__ == "__main__":
    main()
