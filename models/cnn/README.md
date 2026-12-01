# CNN (SmallResNet)

A small ResNet-style convolutional network trained on raw pixels for each input mode:
`rgb` (3 channels), `all` (13 bands), and `rgb_idx` (RGB + NDVI, NDWI, NDBI).
Data comes from the shared pipeline (`src.data.dataset.get_dataloaders`), so the CNN uses the same
splits, normalization, and augmentation as every other model.

## Files

| File | What it does |
|------|--------------|
| `model.py` | `SmallResNet(in_channels, num_classes=10)`. Run `python -m models.cnn.model` to print parameter counts. |
| `train.py` | Trains one mode, keeps the best checkpoint by val macro F1, evaluates it on the test set once, and saves results and figures. |
| `../../scripts/run_cnn_all.py` | Runs `train.py` for `rgb`, `all`, and `rgb_idx`, one after another. |
| `../../tests/test_cnn.py` | Forward pass for 3 / 13 / 6 channels (output `(batch, 10)`), parameter count, and the summary.csv update. |

## Model

| Part | Layers | Output (for a 64 x 64 input) |
|------|--------|------------------------------|
| Stem | 3x3 conv (32 filters), BN, ReLU | 32 x 64 x 64 |
| Stage 1 | 2 basic residual blocks, 32 channels | 32 x 64 x 64 |
| Stage 2 | 2 blocks, 64 channels, stride 2 at the start | 64 x 32 x 32 |
| Stage 3 | 2 blocks, 128 channels, stride 2 | 128 x 16 x 16 |
| Stage 4 | 2 blocks, 256 channels, stride 2 | 256 x 8 x 8 |
| Head | global average pooling, dropout 0.3, linear | 10 |

There are about 2.8M parameters. Only the first convolution depends on the number of input channels:
2,797,610 for `rgb`, 2,800,490 for `all`, and 2,798,474 for `rgb_idx`.

## Training setup

- AdamW (lr 1e-3, weight decay 1e-4), cosine learning-rate schedule over all epochs, cross-entropy loss.
- 30 epochs, batch size 128, seed 42.
- Training augmentation: random horizontal and vertical flips and 90 degree rotations. Val and test are
  never augmented.
- Each epoch logs train loss/accuracy and val loss/accuracy/macro F1. The checkpoint with the best val
  macro F1 is kept, and only that model is evaluated on the test set, exactly once.
- Device: CUDA, then Apple MPS, then CPU (`src.utils.get_device`).

## How to run

Run from the repository root, after `python scripts/prepare_data.py`:

```bash
python scripts/run_cnn_all.py                    # all three modes, 30 epochs each
python models/cnn/train.py --mode all            # a single mode
python models/cnn/train.py --mode rgb --epochs 10 --lr 5e-4 --batch-size 64 --seed 0
python models/cnn/train.py --mode rgb --quick    # smoke test: 1 epoch on 5 batches
pytest -q tests/test_cnn.py
```

On an Apple M5 (MPS), one epoch takes about 50 to 70 s (it slows as the laptop heats up). The full run
of 3 modes x 30 epochs took 100 minutes. A `--quick` run writes its outputs to `outputs/quick/` (gitignored), so it never
overwrites real results.

## Outputs (per mode)

| File | Contents |
|------|----------|
| `outputs/results/cnn_{mode}.json` | Model, mode, input channels, params, epochs, best epoch, test accuracy, test macro F1, per-class F1, confusion matrix, training time, seed, and hyperparameters |
| `outputs/results/cnn_{mode}_history.csv` | Per-epoch learning rate, train loss/accuracy, val loss/accuracy/macro F1, and epoch time |
| `outputs/results/summary.csv` | One row per (model, mode): test accuracy, test macro F1, and training time. Shared with the other models. |
| `outputs/figures/cnn_{mode}_confusion.png` | Test confusion matrix, normalized by true class |
| `outputs/figures/cnn_{mode}_curves.png` | Train and val loss and accuracy per epoch, with the best epoch marked |
| `checkpoints/cnn_{mode}.pt` | Best checkpoint (gitignored) |

Other models can add their rows to `summary.csv` with `models.cnn.train.update_summary(path, row)`.
It replaces the row for the same (model, mode) and leaves every other row untouched.

## Results

Test set (4,050 images). One run per mode, seed 42, 30 epochs, Apple M5 (MPS).

| Mode | Channels | Test accuracy | Test macro F1 | Test errors | Best epoch | Best val macro F1 | Train time |
|------|----------|---------------|---------------|-------------|------------|-------------------|------------|
| `rgb` | 3 | 0.9765 | 0.9758 | 95 | 29 | 0.9795 | 28.5 min |
| `all` | 13 | **0.9864** | **0.9859** | 55 | 30 | 0.9847 | 33.7 min |
| `rgb_idx` | 6 | 0.9854 | 0.9849 | 59 | 30 | 0.9854 | 36.2 min |

- **Bands beyond RGB help.** `all` cuts test errors from 95 to 55. `rgb_idx` keeps almost all of that gain
  with only 6 channels. The gap between `all` and `rgb_idx` (4 images) is within run-to-run noise for a
  single seed.
- **Most errors are among the agricultural and vegetation classes:** AnnualCrop and PermanentCrop are
  confused in both directions, along with Pasture -> AnnualCrop and PermanentCrop -> HerbaceousVegetation.
  The extra bands mainly reduce these errors. For example, AnnualCrop -> PermanentCrop drops from 11
  (`rgb`) to 5 (`all`).
- **No sign of overfitting.** Val loss is lowest at the last epoch (`rgb`: second to last), and at the
  best epoch the train/val accuracy gap is under 1 point. The best epochs (29 and 30) suggest the models
  were still improving slightly as the cosine schedule ended.
- **Training time is not a fair cost comparison between modes.** All three modes need almost the same
  compute, since only the first convolution changes. The differences come mostly from the laptop slowing
  down under sustained load: the mean epoch time rose from 57 s to 67 s to 72 s in run order.

Figures: `outputs/figures/cnn_{rgb,all,rgb_idx}_confusion.png` and `outputs/figures/cnn_{rgb,all,rgb_idx}_curves.png`.

## Notes

- Training on MPS is not bit-for-bit deterministic, even with a fixed seed, so a rerun can differ
  slightly in the last decimal places.
- On macOS and Windows, `train.py` keeps everything inside `if __name__ == "__main__":`, because data
  loading workers start fresh processes there.
