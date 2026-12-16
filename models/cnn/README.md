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
| `../../scripts/run_cnn_seeds.py` | Runs seeds 43 and 44 for every mode (resumable), then aggregates all seeds into mean and std. |
| `../../tests/test_cnn.py` | Forward pass for 3 / 13 / 6 channels (output `(batch, 10)`), parameter count, the summary.csv update, and the seed aggregation. |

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
- 30 epochs, batch size 128, seed 42 (plus seeds 43 and 44 for the mean ± std results).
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
python scripts/evaluate.py --all                 # test numbers of the released seed 42 checkpoints (no training)
pytest -q tests/test_cnn.py
```

On an Apple M5 (MPS), one epoch takes about 50 to 70 s (it slows as the laptop heats up). The full run
of 3 modes x 30 epochs took 100 minutes. A `--quick` run writes its outputs to `outputs/quick/` (gitignored), so it never
overwrites real results.

### More seeds (mean +- std)

```bash
caffeinate -i python scripts/run_cnn_seeds.py   # 6 jobs: seeds 43 and 44 for every mode
python scripts/run_cnn_seeds.py --status        # which jobs are done
python scripts/run_cnn_seeds.py --aggregate     # combine whatever runs exist (seed 42 included)
```

- Jobs run in a fixed order (`all` 43, `rgb_idx` 43, `all` 44, `rgb_idx` 44, `rgb` 43, `rgb` 44) with
  the same settings as the seed 42 runs. Each job calls `train.py --seed-run`, which saves its results as
  `cnn_{mode}_seed{seed}.*` and leaves the seed 42 files and `summary.csv` alone.
- **Resumable:** a job is skipped when its result JSON exists. The JSON is written last, after the test
  evaluation, so a job that was cut off midway starts again from scratch on the next call.
- **Fixed split:** the seed only changes model initialization, augmentation, and batch order. The
  train/val/test split is always the seed 42 split in `data/splits/`. Before running, the script checks
  that those files equal a fresh seed 42 split and that the cached arrays match them.
- `caffeinate -i` stops idle sleep but not sleep from closing the lid, so keep the lid open. A run that
  is paused still finishes correctly. The aggregate leaves pauses out of the training time: an epoch
  longer than 3x the run's median epoch is counted at the median.

## Outputs (per mode)

| File | Contents |
|------|----------|
| `outputs/results/cnn_{mode}.json` | Model, mode, input channels, params, epochs, best epoch, test accuracy, test macro F1, per-class F1, confusion matrix, training time, seed, and hyperparameters |
| `outputs/results/cnn_{mode}_history.csv` | Per-epoch learning rate, train loss/accuracy, val loss/accuracy/macro F1, and epoch time |
| `outputs/results/summary.csv` | One row per (model, mode): test accuracy, test macro F1, and training time. Shared with the other models. The CNN rows hold the mean over seeds, plus `test_accuracy_std`, `test_macro_f1_std`, and `n_seeds` (empty for single runs). |
| `outputs/figures/cnn_{mode}_confusion.png` | Test confusion matrix (seed 42), normalized by true class |
| `outputs/figures/cnn_{mode}_curves.png` | Train and val loss and accuracy per epoch (seed 42), with the best epoch marked |
| `checkpoints/cnn_{mode}.pt` | Best checkpoint (gitignored) |
| `outputs/results/cnn_{mode}_seed{seed}.json`, `..._history.csv` | Same as above for seeds 43 and 44 |
| `outputs/results/cnn_seeds_summary.csv` | One row per mode: n_seeds, mean and std of test accuracy and macro F1, and the per-seed values |
| `outputs/figures/cnn_modes_comparison.png` | Mean test macro F1 per mode with std error bars and one dot per seed |

Other models can add their rows to `summary.csv` with `models.cnn.train.update_summary(path, row)`.
It replaces the row for the same (model, mode) and leaves every other row untouched.

## Results

Test set (4,050 images). Three runs per mode (seeds 42, 43, 44), 30 epochs each, Apple M5 (MPS).
Mean ± sample std over the seeds; the per-seed values are in `outputs/results/cnn_seeds_summary.csv`.

| Mode | Channels | Test accuracy | Test macro F1 | Test errors (seed 42 / 43 / 44) | Best epochs |
|------|----------|---------------|---------------|---------------------------------|-------------|
| `rgb` | 3 | 0.9787 ± 0.0019 | 0.9781 ± 0.0020 | 95 / 81 / 83 | 29 / 30 / 26 |
| `rgb_idx` | 6 | 0.9847 ± 0.0022 | 0.9843 ± 0.0021 | 59 / 72 / 55 | 30 / 29 / 30 |
| `all` | 13 | **0.9868 ± 0.0014** | **0.9864 ± 0.0014** | 55 / 58 / 47 | 30 / 28 / 27 |

![Mean test macro F1 per mode](../../outputs/figures/cnn_modes_comparison.png)

- **Bands beyond RGB help, in every seed.** Every `all` and `rgb_idx` run beats every `rgb` run (lowest
  non-RGB macro F1 0.9820, best RGB 0.9796). For the same seed, `all` is 0.6 to 1.0 points above `rgb`,
  and `rgb_idx` 0.2 to 0.9 points above.
- **`all` vs `rgb_idx` is too close to call.** `all` is ahead in all three seeds, but only by 0.1 to 0.3
  points of macro F1 (mean 0.21, about one std, or 4 to 14 test images). With 3 seeds that is not
  significant (paired t-test, p ≈ 0.09). `rgb_idx` gets most of the gain with 6 channels instead of 13.
- **The same classes are confused in every run.** Summed over the seeds, AnnualCrop <-> PermanentCrop is
  the most confused pair in every mode (48 / 43 / 24 test images for `rgb` / `rgb_idx` / `all`),
  followed by PermanentCrop <-> HerbaceousVegetation and AnnualCrop <-> Pasture. Industrial <-> Residential
  is the main confusion outside the vegetation classes. PermanentCrop or AnnualCrop has the lowest
  per-class F1 in all 9 runs. The extra bands remove most of the RGB-only mistakes: Highway <-> River
  drops from 21 to 4-5 and AnnualCrop <-> River from 15 to 3. `all` also halves AnnualCrop <->
  PermanentCrop (48 to 24). One pair goes the other way: Highway <-> Industrial rises from 4 to 11-13.
- **No sign of overfitting.** The best epoch is between 26 and 30 in every run, the val loss reaches its
  minimum in the same range and barely rises after it, and the train/val accuracy gap at the best epoch
  is under 0.8 points. The largest gap between val and test macro F1 is 0.4 points (`rgb_idx` seed 43:
  val 0.9862, test 0.9820).
- **Training time is not a fair cost comparison between modes.** All three modes need almost the same
  compute, since only the first convolution changes. Runs took 28 to 50 min depending on how hot and busy
  the laptop was, not on the mode.

Seed 42 figures: `outputs/figures/cnn_{rgb,all,rgb_idx}_confusion.png` and `outputs/figures/cnn_{rgb,all,rgb_idx}_curves.png`.

## Notes

- Training on MPS is not bit-for-bit deterministic, even with a fixed seed, so a rerun can differ
  slightly in the last decimal places.
- On macOS and Windows, `train.py` keeps everything inside `if __name__ == "__main__":`, because data
  loading workers start fresh processes there.
