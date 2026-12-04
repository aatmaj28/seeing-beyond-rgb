# Seeing Beyond RGB: Multispectral Land Use Classification of Sentinel-2 Satellite Images

CS 6140 Machine Learning, course project.

**Team:** Aatmaj Amol Salunke, Akhilan Anbu, Sai Venkatesh Varun Muruganandam Murali Krishnan

This was a group project for CS 6140 Machine Learning (Fall 2026). We had a lot of fun exploring multispectral satellite imagery and learned a lot along the way.

## Overview

We classify [EuroSAT](https://github.com/phelber/EuroSAT) Sentinel-2 image patches into 10 land use
classes and ask whether spectral bands beyond RGB improve accuracy.

- **Data:** EuroSAT multispectral (MS): 27,000 patches, 64 x 64 pixels, 13 Sentinel-2 bands (uint16).
- **Classes:** AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop,
  Residential, River, SeaLake.
- **Models:** logistic regression, SVM, MLP, CNN.
- **Input modes:** all three are built from the same MS GeoTIFFs, so the comparison is fair.

| Mode      | Channels | Contents                                  |
|-----------|----------|-------------------------------------------|
| `rgb`     | 3        | B04, B03, B02 (red, green, blue)          |
| `all`     | 13       | all Sentinel-2 bands                      |
| `rgb_idx` | 6        | RGB + NDVI, NDWI, NDBI                    |

Spectral indices (a small epsilon in the denominator avoids division by zero):

- NDVI = (B08 - B04) / (B08 + B04): vegetation
- NDWI = (B03 - B08) / (B03 + B08): open water
- NDBI = (B11 - B08) / (B11 + B08): built-up areas

## Setup

Requires Python 3.10 or newer. A GPU is not needed for data preparation.

```bash
git clone https://github.com/aatmaj28/seeing-beyond-rgb.git
cd seeing-beyond-rgb
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Prepare the data (one command)

```bash
python scripts/prepare_data.py
```

This runs the whole pipeline in order and prints sanity checks along the way:

1. **Download** EuroSAT MS (about 2 GB) from the official
   [Zenodo record](https://zenodo.org/records/7711810) and verify its MD5 checksum.
   If Zenodo fails, it falls back to the same archive as hosted by torchgeo.
   The download is skipped if the data already exists.
2. **Split** the data into a stratified 70 / 15 / 15 train / val / test split (seed 42), saved to
   `data/splits/{train,val,test}.csv`.
3. **Cache** each split as a uint16 array (N x 13 x 64 x 64) in `data/processed/`. Datasets
   memory-map these files, so RAM use stays low.
4. **Normalization stats:** per-channel mean / std for the 13 bands and 3 indices, computed on the
   **train split only**, saved to `data/processed/stats.json`.
5. **Band order check**, using the pixel values (see below).
6. **Handcrafted features** for LR / SVM, saved to `data/features/{mode}_{split}.npz`.
7. **Sanity checks:** shapes, dtypes, NaN/inf scan, class counts per split, and mean NDVI per class.

Steps whose outputs already exist are skipped. Use `--force` to rebuild everything after the download.
The first run takes about 10 to 30 minutes, depending on the download speed (the processing
itself takes under a minute). It needs about 7.5 GB of disk: 2 GB for the zip, 2.8 GB for the
GeoTIFFs, and 2.7 GB for the cache.

Optional extras:

```bash
python scripts/visualize_samples.py   # one RGB example per class -> outputs/figures/samples.png
pytest -q                             # fast tests of the pipeline
```

### Split sizes

| Split | Images | Share |
|-------|--------|-------|
| train | 18,900 | 70%   |
| val   | 4,050  | 15%   |
| test  | 4,050  | 15%   |

Every class has the same 70 / 15 / 15 proportions. `prepare_data.py` prints the per-class counts.

### Band order

Inside the EuroSAT MS GeoTIFFs, **B8A is stored last**:

```
B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B8A
```

This matches torchgeo's `EuroSAT.all_band_names`. `prepare_data.py` also checks it on the pixel
values:

- The three smoothest bands are B01, B09, and B10, the 60 m bands upsampled to 10 m.
- The four sharpest are B02, B03, B04, and B08, the native 10 m bands.
- B10 (cirrus) has by far the lowest mean.
- B8A correlates most with B07, its red-edge / NIR neighbour.

If B8A sat between B08 and B09 (as some sources list it), these checks would fail. NDBI uses B11,
so this ordering matters.

The order is defined once, as `BAND_NAMES` in `src/constants.py`. All other code looks bands up by
name, so no band index is hardcoded anywhere else.

## Reproduce all results

Run these from the repository root, in this order: the CNN seed 42 runs and the LR/SVM results are
inputs to the seed aggregation and the band ablation. Times are for an Apple M5 laptop.

```bash
# 0. Setup (see above) and data: download, split, cache, normalization stats, features
python scripts/prepare_data.py                      # 10-30 min, mostly the download

# 1. CNN: seed 42 on rgb, all, rgb_idx, then seeds 43 and 44, then mean +- std
python scripts/run_cnn_all.py                       # about 100 min
caffeinate -i python scripts/run_cnn_seeds.py       # 6 runs, about 3.5-4.5 h, resumable
python scripts/run_cnn_seeds.py --aggregate

# 2. Logistic regression, linear SVM, RBF SVM: grid search on val, one test evaluation
python scripts/run_lr_svm_all.py                    # about 3 min

# 3. DNN (3 seeds per mode) and band ablation (RBF SVM per band and group, CNN per group)
caffeinate -i python scripts/run_dnn_ablation.py    # about 3.5 h, resumable

# 4. Report figures and PDF
python report/make_figures.py
cd report && latexmk -pdf main.tex                  # or: tectonic main.tex

# Tests (fast, no training)
pytest -q
```

On macOS, `caffeinate -i` stops idle sleep during the long runs (keep the lid open). The resumable
scripts skip every run whose result JSON exists, so they can be stopped and started again. Each step
writes its results to `outputs/results/` (all models share `summary.csv`) and its figures to
`outputs/figures/`. Details per model:

- CNN: [models/cnn/README.md](models/cnn/README.md)
- Logistic regression and SVMs: [models/lr_svm/README.md](models/lr_svm/README.md)
- DNN: [models/dnn/README.md](models/dnn/README.md)
- Band ablation: [models/ablation/README.md](models/ablation/README.md)
- Report: [report/README.md](report/README.md)

## Using the data in your model

Run Python from the repository root, so that `src` is importable.

### MLP / CNN: PyTorch DataLoaders

```python
from src.data.dataset import get_dataloaders, EuroSATDataset
from src.utils import get_device, set_seed

set_seed(42)
device = get_device()   # cuda, then mps (Apple Silicon), then cpu

# mode is "rgb" (3 channels), "all" (13) or "rgb_idx" (6)
train_loader, val_loader, test_loader = get_dataloaders("all", batch_size=64)

for x, y in train_loader:      # x: float32 (B, 13, 64, 64), normalized; y: int64 (B,)
    x, y = x.to(device), y.to(device)
    ...

# The other modes work the same way
rgb_loaders = get_dataloaders("rgb")          # x: (B, 3, 64, 64)
idx_loaders = get_dataloaders("rgb_idx")      # x: (B, 6, 64, 64)

# Or use a Dataset directly
ds = EuroSATDataset("val", "rgb_idx", normalize=True, augment=False)
image, label = ds[0]           # (6, 64, 64) float32 tensor, int
print(ds.channel_names)        # ['B04', 'B03', 'B02', 'NDVI', 'NDWI', 'NDBI']
```

Training augmentation (random horizontal / vertical flips and 90 degree rotations) is on by default
for the train loader only. Turn it off with `get_dataloaders(mode, augment_train=False)`.
Validation and test data are never augmented. Batch size and worker count default to
`configs/default.yaml`.

**macOS / Windows:** data loading workers start fresh processes there, so put training code in `.py`
scripts inside an `if __name__ == "__main__":` guard (or pass `num_workers=0`). Linux and Colab are not affected.

### Logistic regression / SVM: handcrafted features

Each channel is summarized by 5 statistics (mean, std, min, max, median), giving
`rgb` = 15, `all` = 65, and `rgb_idx` = 30 features.

```python
from sklearn.preprocessing import StandardScaler
from src.data.features import load_features, feature_names

X_train, y_train = load_features("rgb_idx", "train")   # (18900, 30), (18900,)
X_val, y_val = load_features("rgb_idx", "val")
X_test, y_test = load_features("rgb_idx", "test")
print(feature_names("rgb_idx")[:5])   # ['B04_mean', 'B04_std', 'B04_min', 'B04_max', 'B04_median']

scaler = StandardScaler().fit(X_train)                # fit on train only
X_train, X_val, X_test = (scaler.transform(X) for X in (X_train, X_val, X_test))
```

### Flattened raw pixels (for example, for PCA)

```python
from src.data.features import get_flat_pixels

# (N, C * 64 * 64) float32, normalized with the train stats.
# The full train split in "all" mode is about 4 GB, so use max_samples for a random subset.
X, y = get_flat_pixels("train", "rgb", max_samples=5000)
```

## CNN

A small ResNet-style CNN (about 2.8M parameters) trained on raw pixels for all three input modes.
See [models/cnn/README.md](models/cnn/README.md) for the architecture, training setup, outputs, and results.

```bash
python scripts/run_cnn_all.py                  # rgb, all, rgb_idx: 30 epochs each (about 100 min on an Apple M5)
python models/cnn/train.py --mode all          # a single mode
caffeinate -i python scripts/run_cnn_seeds.py  # seeds 43 and 44 for every mode (resumable)
python scripts/run_cnn_seeds.py --aggregate    # mean +- std over seeds 42, 43, 44
```

Test metrics for every (model, mode) are collected in `outputs/results/summary.csv`. The CNN rows
hold the mean over 3 seeds, with the std in `test_accuracy_std` and `test_macro_f1_std`.

## Logistic regression and SVM

Logistic regression, a linear SVM and an RBF SVM on the handcrafted per-channel features, tuned by
grid search on the validation split. See [models/lr_svm/README.md](models/lr_svm/README.md).

```bash
python scripts/run_lr_svm_all.py                           # 3 models x 3 modes (about 3 minutes)
python models/lr_svm/train.py --model rbf_svm --mode all   # a single run
```

## DNN and band ablation

An MLP on flattened pixels with the CNN's training protocol (3 seeds per mode), and band ablations for
the RBF SVM (per band and per group) and the CNN (per group). See [models/dnn/README.md](models/dnn/README.md)
and [models/ablation/README.md](models/ablation/README.md).

```bash
caffeinate -i python scripts/run_dnn_ablation.py   # resumable: SVM ablation, 9 DNN runs, 5 CNN group runs
python scripts/run_dnn_ablation.py --status        # which jobs are done
```

## Run on Google Colab

Use Colab if you don't want the 7.5 GB dataset on your laptop.

**1. Turn on a GPU (optional).** Go to *Runtime > Change runtime type* and pick a GPU, such as T4. Data
preparation runs fine on CPU. The GPU only speeds up MLP / CNN training, and `get_device()` picks it up
automatically.

**2. Set up and prepare the data** (about 10 to 20 minutes, mostly the download):

```python
!git clone https://github.com/aatmaj28/seeing-beyond-rgb.git
%cd /content/seeing-beyond-rgb
!pip install -q -r requirements.txt
!python scripts/prepare_data.py
```

**3. Load the data:**

```python
from src.data.dataset import get_dataloaders
from src.data.features import load_features
from src.utils import get_device

device = get_device()

for mode in ["rgb", "all", "rgb_idx"]:
    train_loader, val_loader, test_loader = get_dataloaders(mode, batch_size=64)
    x, y = next(iter(train_loader))
    print(mode, x.shape)   # rgb (64, 3, 64, 64) | all (64, 13, 64, 64) | rgb_idx (64, 6, 64, 64)

X_train, y_train = load_features("all", "train")   # (18900, 65), (18900,)
```

**Keeping the data between sessions.** Colab wipes `/content` when the session ends, so every new session
has to re-run `prepare_data.py`. To skip that, save the prepared files (about 2.7 GB) to Google Drive once.
They are all a model needs.

```python
from google.colab import drive
drive.mount("/content/drive")

# Once, after prepare_data.py has finished:
!mkdir -p /content/drive/MyDrive/eurosat_data
!cp -r data/splits data/processed data/features /content/drive/MyDrive/eurosat_data/

# In each new session (after cloning and pip install), instead of running prepare_data.py:
!mkdir -p data && cp -r /content/drive/MyDrive/eurosat_data/* data/
```

Copy the files to the Colab disk rather than reading them from Drive directly. Drive is much slower for
the random reads that data loading makes.

## Reproducibility

- One config file (`configs/default.yaml`) holds every path (relative to the repo root), the seed (42),
  the split ratios, the batch size, and the number of workers.
- The split is stratified, seeded, and saved to CSV, so every model uses exactly the same images.
- Normalization statistics come from the training split only. Val and test reuse them.
- `src.utils.set_seed` seeds Python, NumPy, and PyTorch, and the train loader shuffles with a seeded
  generator.
- Data files are never committed. Anyone can regenerate them with `python scripts/prepare_data.py`.

## Folder structure

```
seeing-beyond-rgb/
├── README.md
├── requirements.txt
├── pytest.ini
├── configs/
│   └── default.yaml          # paths, seed, split ratios, loader settings
├── src/
│   ├── constants.py          # CLASS_NAMES, BAND_NAMES, band lookups, input modes
│   ├── utils.py              # config loading, seeding, device selection
│   └── data/
│       ├── download.py       # download + unzip EuroSAT MS
│       ├── splits.py         # stratified 70/15/15 split -> CSV
│       ├── indices.py        # NDVI, NDWI, NDBI + channel stacking per mode
│       ├── normalize.py      # train-only per-channel mean/std -> stats.json
│       ├── dataset.py        # GeoTIFF reading, .npy cache, EuroSATDataset, get_dataloaders
│       └── features.py       # handcrafted features + flattened pixels
├── scripts/
│   ├── prepare_data.py       # runs the whole data pipeline
│   ├── visualize_samples.py  # sample grid -> outputs/figures/samples.png
│   ├── run_cnn_all.py        # trains the CNN on all three modes
│   ├── run_cnn_seeds.py      # extra CNN seeds (resumable) + mean/std aggregation
│   ├── run_lr_svm_all.py     # trains LR, linear SVM and RBF SVM on all three modes
│   └── run_dnn_ablation.py   # DNN seeds + band ablations (resumable)
├── tests/
│   ├── test_data.py          # pytest checks of the pipeline
│   ├── test_cnn.py           # CNN forward-pass and results-file tests
│   ├── test_lr_svm.py        # LR / SVM training and output-shape tests
│   └── test_dnn_ablation.py  # MLP shapes and band-ablation helpers
├── models/
│   ├── cnn/                  # SmallResNet: model.py, train.py, README.md
│   ├── lr_svm/               # logistic regression and SVMs: train.py, README.md
│   ├── dnn/                  # MLP: model.py, train.py, aggregate.py, README.md
│   └── ablation/             # band ablations: svm_bands.py, cnn_groups.py, aggregate.py
├── report/                   # final report (LaTeX): main.tex, sections/, figures/, main.pdf
├── data/                     # generated, not committed
│   ├── raw/                  #   downloaded zip + GeoTIFFs
│   ├── splits/               #   train.csv, val.csv, test.csv
│   ├── processed/            #   {split}_images.npy, {split}_labels.npy, stats.json
│   └── features/             #   {mode}_{split}.npz
├── checkpoints/              # model checkpoints, not committed
└── outputs/
    ├── results/              #   metrics JSON, per-epoch history, summary.csv, seed summary (committed)
    └── figures/              #   confusion matrices, training curves, mode comparison (committed)
```

## Dataset citation

P. Helber, B. Bischke, A. Dengel, D. Borth. "EuroSAT: A Novel Dataset and Deep Learning Benchmark for
Land Use and Land Cover Classification." *IEEE Journal of Selected Topics in Applied Earth Observations
and Remote Sensing*, 2019.
