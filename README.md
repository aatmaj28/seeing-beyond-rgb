# Seeing Beyond RGB

**Multispectral land use classification of Sentinel-2 satellite images: how much do the bands we cannot see actually help?**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Dataset: EuroSAT MS](https://img.shields.io/badge/dataset-EuroSAT%20MS-2E7D32)

**Team:** Aatmaj Amol Salunke, Akhilan Anbu, Sai Venkatesh Varun Muruganandam Murali Krishnan
**Course:** CS 6140 Machine Learning, Fall 2026 · **Report:** [report/main.pdf](report/main.pdf)

This was a group project for CS 6140 Machine Learning (Fall 2026). We had a lot of fun exploring multispectral satellite imagery and learned a lot along the way.

![One EuroSAT MS patch per class, shown as RGB](report/figures/samples.png)
<sub>One training patch per class (64 x 64 pixels, 10 m per pixel), shown as RGB with a contrast stretch for display. HerbVeg = HerbaceousVegetation, PermCrop = PermanentCrop.</sub>

---

## Contents

[TL;DR](#tldr) · [Dataset](#dataset) · [Pipeline](#pipeline) · [Models](#models) · [Results](#results) · [Band ablation](#band-ablation) · [Reproduce](#reproduce) · [Repository structure](#repository-structure) · [Troubleshooting](#troubleshooting) · [References](#references-and-data-attribution)

## TL;DR

**Question.** RGB classification of EuroSAT is close to solved, but Sentinel-2 records 13 spectral bands. How much do the
non-visible bands (red edge, near infrared, shortwave infrared) improve land use classification, which bands matter, and
can simple models on spectral features catch up with deep models? We train 5 models on 3 inputs (RGB, all 13 bands,
RGB + 3 spectral indices) on one fixed split.

**Headline findings** (test set, 4,050 images, macro F1):

1. **The extra bands help every model,** by very different amounts: from RGB to all 13 bands, macro F1 rises by
   **+19.30** points for logistic regression, **+20.05** for the linear SVM, **+19.85** for the DNN, **+10.18** for the
   RBF SVM, and **+0.83** for the CNN, which is already at 0.9781 on RGB.
2. **The CNN with all 13 bands is best:** macro F1 **0.9864 ± 0.0014**, accuracy 0.9868 ± 0.0014 (mean ± std over 3 seeds).
3. **RGB + NDVI, NDWI, NDBI (6 channels) recovers 75 to 80% of the all-band gain for every model.** For the CNN it is
   within noise of all 13 bands (0.9843 ± 0.0021, paired t-test over seeds p = 0.09).
4. **Handcrafted spectral features close much of the gap, but not all of it:** the best classical model (RBF SVM on all
   bands, 0.9499) beats the DNN on raw pixels but stays below the CNN on RGB alone (0.9781).
5. **No single band is essential.** Removing a whole band group costs the RBF SVM up to 1.53 points (visible), but the CNN
   at most 0.32 points.

## Dataset

[EuroSAT MS](https://github.com/phelber/EuroSAT) (Helber et al., 2019): **27,000** labeled Sentinel-2 patches from 34
European countries, **64 x 64 pixels**, all **13 spectral bands** resampled to 10 m and stored as 16-bit GeoTIFFs. The
values are top-of-atmosphere reflectances (not atmospherically corrected, as in Sentinel-2 Level-1C products).

| Class | Images | Class | Images |
|-------|-------:|-------|-------:|
| AnnualCrop | 3,000 | Pasture | 2,000 |
| Forest | 3,000 | PermanentCrop | 2,500 |
| HerbaceousVegetation | 3,000 | Residential | 3,000 |
| Highway | 2,500 | River | 2,500 |
| Industrial | 2,500 | SeaLake | 3,000 |

**Split.** One stratified 70 / 15 / 15 split with seed 42 (train 18,900, val 4,050, test 4,050), saved to CSV so every
model and every run uses exactly the same images. Each class keeps exactly these proportions. Normalization statistics
come from the training split only.

**Input modes.** All three are built from the same GeoTIFFs, so the comparison is fair:

| Mode | Channels | Contents |
|------|---------:|----------|
| `rgb` | 3 | B04, B03, B02 (red, green, blue) |
| `all` | 13 | all Sentinel-2 bands |
| `rgb_idx` | 6 | RGB + NDVI, NDWI, NDBI |

The indices are per-pixel normalized differences of raw band values ($\epsilon = 10^{-6}$ is added to each denominator):

$$\mathrm{NDVI} = \frac{B08 - B04}{B08 + B04} \qquad \mathrm{NDWI} = \frac{B03 - B08}{B03 + B08} \qquad \mathrm{NDBI} = \frac{B11 - B08}{B11 + B08}$$

NDVI is high for vegetation (strong near infrared, weak red), NDWI for open water (which absorbs near infrared) and NDBI
for built-up surfaces (more shortwave infrared than near infrared).

<details>
<summary><b>Band order: B8A is stored last</b> (click to expand)</summary>

Inside the EuroSAT MS GeoTIFFs the bands are stored as

```
B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B8A
```

which matches torchgeo's `EuroSAT.all_band_names`. `scripts/prepare_data.py` confirms it from the pixel values: the three
smoothest bands are the 60 m bands B01, B09 and B10 (upsampled to 10 m), the four sharpest are the native 10 m bands B02,
B03, B04 and B08, the cirrus band B10 has by far the lowest mean, and the last band correlates most with B07, as expected
for the narrow near-infrared band B8A. If B8A sat between B08 and B09 (as some sources list it), these checks would fail.

The order is defined once, as `BAND_NAMES` in [`src/constants.py`](src/constants.py). All other code looks bands up by
name, so no band index is hardcoded anywhere else.
</details>

## Pipeline

```mermaid
flowchart LR
    A["EuroSAT MS GeoTIFFs<br/>27,000 patches, 13 bands"] --> B["Stratified 70/15/15 split<br/>seed 42, saved to CSV"]
    B --> C["uint16 cache +<br/>train-only normalization"]
    C --> D["Input modes<br/>rgb / all / rgb_idx"]
    D --> E["Handcrafted features<br/>mean, std, min, max, median<br/>per channel"]
    D --> F["Normalized pixels<br/>+ flips and 90° rotations"]
    E --> M1["Logistic regression"]
    E --> M2["Linear SVM"]
    E --> M3["RBF SVM"]
    F --> M4["DNN (MLP)"]
    F --> M5["CNN (small ResNet)"]
    M1 & M2 & M3 & M4 & M5 --> T["Test evaluation<br/>accuracy, macro F1,<br/>confusion matrices"]
    M3 --> X["Band ablation<br/>per band and per group"]
    M5 --> X
```

Every model is selected on the validation split and evaluated on the test split **exactly once**.

## Models

| Model | Input | Key settings | Size |
|-------|-------|--------------|------|
| **Logistic regression** | handcrafted features (15 / 30 / 65 for `rgb` / `rgb_idx` / `all`) | multinomial, L2, lbfgs; C grid 0.01 to 100,000 | 160 / 310 / 660 parameters |
| **Linear SVM** | handcrafted features | `LinearSVC`, squared hinge, one-vs-rest; C grid 0.01 to 1,000 | 160 / 310 / 660 parameters |
| **RBF SVM** | handcrafted features | `SVC`, RBF kernel, one-vs-one; C grid 0.1 to 10,000, gamma in {scale, 0.01, 0.1} | 6,548 / 3,807 / 4,091 support vectors |
| **DNN (MLP)** | flattened normalized pixels | hidden layers 512 and 256, batch norm, ReLU, dropout 0.3 | 6,427,402 / 12,718,858 / 27,398,922 parameters |
| **CNN (small ResNet)** | normalized pixels | 4 stages of 2 residual blocks, widths 32 to 256 | 2,797,610 / 2,798,474 / 2,800,490 parameters |

Sizes are listed for `rgb` / `rgb_idx` / `all`.

- **Classical models** (logistic regression and SVMs): features standardized on the training split only; every grid
  configuration is fitted on train and scored by validation macro F1; the best one is refitted and tested once. The C
  ranges were extended until no selected value was at the upper end of its grid. The fits are deterministic, so each
  configuration is run once. Details: [models/lr_svm/README.md](models/lr_svm/README.md).
- **Deep models** (DNN and CNN) use the same protocol: AdamW (learning rate 1e-3, weight decay 1e-4), cosine schedule,
  30 epochs, batch size 128, random horizontal and vertical flips and 90° rotations, the checkpoint with the best
  validation macro F1, one test evaluation per run, and **3 seeds (42, 43, 44)**. The seed changes only weight
  initialization, augmentation and batch order, never the split. Details: [models/dnn/README.md](models/dnn/README.md),
  [models/cnn/README.md](models/cnn/README.md).

<details>
<summary><b>CNN architecture</b> (click to expand)</summary>

```mermaid
flowchart TD
    I["Input: C x 64 x 64<br/>C = 3 (rgb), 6 (rgb_idx) or 13 (all)"] --> S["Stem: 3x3 conv, 32 filters, BN, ReLU<br/>32 x 64 x 64"]
    S --> L1["Stage 1: 2 basic blocks, 32 channels<br/>32 x 64 x 64"]
    L1 --> L2["Stage 2: 2 basic blocks, 64 channels, stride 2<br/>64 x 32 x 32"]
    L2 --> L3["Stage 3: 2 basic blocks, 128 channels, stride 2<br/>128 x 16 x 16"]
    L3 --> L4["Stage 4: 2 basic blocks, 256 channels, stride 2<br/>256 x 8 x 8"]
    L4 --> P["Global average pooling<br/>256"]
    P --> O["Dropout 0.3, linear<br/>10 classes"]
```

A basic block is two 3x3 convolutions with batch normalization, plus a shortcut (a 1x1 convolution when the shape
changes). Only the first convolution depends on the number of input channels, so the three variants have almost the same
size.
</details>

## Results

Test split (4,050 images). DNN and CNN: mean ± sample standard deviation over seeds 42, 43, 44. Logistic regression and
the SVMs are deterministic and were run once. All numbers come from [`outputs/results/`](outputs/results).

| Model | `rgb` accuracy | `rgb` macro F1 | `rgb_idx` accuracy | `rgb_idx` macro F1 | `all` accuracy | `all` macro F1 |
|-------|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7299 | 0.7214 | 0.8788 | 0.8731 | 0.9183 | 0.9144 |
| Linear SVM | 0.7064 | 0.6883 | 0.8558 | 0.8471 | 0.8965 | 0.8888 |
| RBF SVM | 0.8541 | 0.8481 | 0.9326 | 0.9292 | 0.9521 | 0.9499 |
| DNN (MLP) | 0.7166 ± 0.0011 | 0.7068 ± 0.0023 | 0.8651 ± 0.0026 | 0.8606 ± 0.0029 | 0.9092 ± 0.0019 | 0.9053 ± 0.0016 |
| **CNN** | 0.9787 ± 0.0019 | 0.9781 ± 0.0020 | 0.9847 ± 0.0022 | 0.9843 ± 0.0021 | **0.9868 ± 0.0014** | **0.9864 ± 0.0014** |

<table>
<tr>
<td width="44%"><img src="report/figures/cnn_modes_comparison.png" alt="CNN macro F1 per input mode"></td>
<td>
<b>CNN: test macro F1 per input mode.</b> Bars are the mean over 3 seeds, error bars ± one standard deviation, dots the
individual runs (the y-axis starts at 0.95). Every multispectral run beats every RGB run: the weakest <code>all</code>
or <code>rgb_idx</code> run (0.9820) is above the best <code>rgb</code> run (0.9796). <code>all</code> and
<code>rgb_idx</code> are within noise of each other.
</td>
</tr>
</table>

![CNN confusion matrices for rgb and all](report/figures/cnn_confusion_rgb_all.png)
<sub><b>CNN confusion matrices, seed 42</b> (cell counts, shaded by the share of the true class). Left: <code>rgb</code>,
95 errors. Right: <code>all</code>, 55 errors. The extra bands remove most confusions with water (Highway–River 21 → 5
and AnnualCrop–River 15 → 3 errors, summed over 3 seeds); AnnualCrop–PermanentCrop stays the hardest pair in every mode.</sub>

**Key takeaways**

- **Non-visible bands help every model** (RQ1), most of all the models that cannot use spatial patterns: about +20
  points of macro F1 for logistic regression, the linear SVM and the DNN, against +0.83 for the CNN.
- **The spectral indices are a cheap shortcut:** `rgb_idx` recovers 75 to 80% of the all-band gain for every model with
  6 instead of 13 channels.
- **Spatial structure matters** (RQ3): the per-channel statistics and the flattened DNN input both discard it, and
  Highway (a thin linear structure) is the hardest class for all four of those models, but not for the CNN, whose
  hardest classes are always PermanentCrop or AnnualCrop.

<details>
<summary><b>More figures: best classical model and DNN confusion matrices</b></summary>

| RBF SVM on `all` (best classical model) | DNN on `all`, seed 42 |
|---|---|
| ![RBF SVM confusion matrix on all](outputs/figures/lr_svm_best_all_confusion.png) | ![DNN confusion matrix on all](outputs/figures/dnn_all_confusion.png) |

Row-normalized test confusion matrices. Both models are weakest on Highway. The same figures for `rgb` are in
[`outputs/figures/`](outputs/figures).
</details>

## Band ablation

Which bands matter (RQ2)? We remove bands from the `all` input and measure the drop in test macro F1, using five groups:
visible (B02, B03, B04), red edge (B05, B06, B07, B8A), NIR (B08), SWIR (B11, B12) and atmospheric (B01, B09, B10).

- **RBF SVM:** best `all` setting kept fixed (C = 100, gamma = 0.01); each of the 13 bands and each group removed in turn.
- **CNN:** each group removed in turn and the seed 42 recipe retrained, compared with the seed 42 `all` run (0.9859).
  The CNN's seed-to-seed std on `all` is 0.14 points, so single-seed differences below about 0.2 points are noise.

![Drop in macro F1 when bands are removed](report/figures/ablation_drops.png)
<sub>Drop in test macro F1 (points); positive means worse. Left: RBF SVM, one band at a time. Right: one group at a time.
The two panels have different scales.</sub>

| Removed group | Bands | RBF SVM drop | CNN drop (seed 42) |
|---------------|-------|-------------:|-------------------:|
| visible | B02, B03, B04 | 1.53 | 0.32 |
| red edge | B05, B06, B07, B8A | 0.84 | 0.06 |
| NIR | B08 | 0.09 | 0.28 |
| SWIR | B11, B12 | 0.73 | 0.18 |
| atmospheric | B01, B09, B10 | 0.62 | −0.10 |

- **Single bands are largely redundant:** removing any one band changes the RBF SVM by at most 0.50 points (B02), and
  removing B10 even improves it by 0.31 points.
- **Groups matter more for the RBF SVM than for the CNN.** The groups that `rgb_idx` lacks entirely or partly (red edge,
  SWIR, atmospheric) cost the CNN at most 0.18 points, consistent with `all` and `rgb_idx` being within noise for it, but
  cost the RBF SVM 0.62 to 0.84 points each, consistent with its 2.07-point gap between the two inputs.

Details: [models/ablation/README.md](models/ablation/README.md).

## Reproduce

> **Requirements:** Python **3.12** (the pinned numpy, scipy and tifffile versions need 3.12 or newer), about **8 GB of
> free disk** for the data, and an internet connection for the 1.9 GB dataset download. A GPU is optional. Everything
> below was run on an **Apple M5 laptop** (PyTorch on the MPS backend).
>
> Run all commands from the repository root.

### Quick check (about 10 minutes, plus the dataset download)

```bash
# 1. Setup
git clone https://github.com/aatmaj28/seeing-beyond-rgb.git
cd seeing-beyond-rgb
python3.12 -m venv .venv               # Windows: py -3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # a few minutes (PyTorch is the largest download)

# 2. Data: download (1.9 GB), split, cache, normalization stats, features
python scripts/prepare_data.py         # the download takes 5-30 min; the processing about 1 min

# 3. Tests (fast, no training)
pytest -q

# 4. Logistic regression, linear SVM and RBF SVM on all three modes (9 runs)
python scripts/run_lr_svm_all.py       # about 3 min

# 5. CNN smoke test: 1 epoch on a few batches (writes to outputs/quick/, never to the real results)
python models/cnn/train.py --mode rgb --quick

# 6. Reproduce our CNN test numbers from the released checkpoints, without retraining
python scripts/evaluate.py --all       # about 1 min, downloads 3 x 11 MB from the v1.0 release
```

**What to expect.** In our fresh-clone test (new virtual environment, cached pip packages, archive already
downloaded) the six steps took about 7 minutes. Step 3 reports all tests passing. Step 4 regenerates the 9 LR/SVM result files in
`outputs/results/`; the metrics, selected hyperparameters and confusion matrices should be identical to the committed
ones (only timing fields change, see `git diff outputs/results`). Step 6 prints the seed 42 CNN numbers below and
"All results match the committed seed 42 numbers."

<details>
<summary><b>About the released checkpoints</b></summary>

The [v1.0 release](https://github.com/aatmaj28/seeing-beyond-rgb/releases/tag/v1.0) holds the seed 42 CNN checkpoints
(`cnn_rgb.pt`, `cnn_rgb_idx.pt`, `cnn_all.pt`, best epoch by validation macro F1). `scripts/evaluate.py` downloads them to
`checkpoints/`, checks their SHA-256 hashes, evaluates them on the 4,050 test images, and compares accuracy, macro F1 and
the full confusion matrix with `outputs/results/cnn_{mode}.json`. We verified that the confusion matrices match exactly on
both MPS and CPU. Options: `--mode rgb` for one mode, `--device cpu` to force the CPU, `--checkpoint PATH` for your own file.
</details>

### Full reproduction

Run the steps in this order: the CNN seed 42 runs and the LR/SVM results are inputs to the seed aggregation and the band
ablation. Times are for the Apple M5 laptop; about 10 hours of training in total.

| Step | Command | Time (M5, MPS) | Produces |
|------|---------|---------------:|----------|
| 0 | `python scripts/prepare_data.py` | 5-30 min (download) + 1 min | `data/` (not committed) |
| 1 | `python scripts/run_cnn_all.py` | about 100 min | CNN seed 42 for `rgb`, `all`, `rgb_idx`: `cnn_{mode}.json`, figures |
| 2 | `caffeinate -i python scripts/run_cnn_seeds.py` | about 4.5 h (6 runs) | CNN seeds 43 and 44: `cnn_{mode}_seed{seed}.json` |
| 3 | `python scripts/run_cnn_seeds.py --aggregate` | seconds | `cnn_seeds_summary.csv`, CNN rows of `summary.csv`, comparison chart |
| 4 | `python scripts/run_lr_svm_all.py` | about 3 min | `{logreg,linear_svm,rbf_svm}_{mode}.json` and grids |
| 5 | `caffeinate -i python scripts/run_dnn_ablation.py` | about 3.5 h | DNN seeds, SVM and CNN band ablation, their summaries and figures |
| 6 | `python report/make_figures.py` then `cd report && latexmk -pdf main.tex` | 1 min | report figures and `report/main.pdf` (`tectonic main.tex` also works) |

- **Resumable.** Steps 2 and 5 skip every run whose result JSON already exists, and a run writes that JSON only at the
  very end, so you can stop and restart them at any time (`--status` shows what is done).
- **`caffeinate -i`** is macOS only: it stops idle sleep during long runs (keep the lid open). On Linux and Windows, drop it.
- **Hardware.** `src.utils.get_device()` picks CUDA, then Apple MPS, then CPU, automatically. We only ran on MPS: one CNN
  epoch took 55 to 110 s depending on how hot the laptop was, and a DNN epoch 1 to 5 s. A CUDA GPU should be at least as
  fast; training the CNN on a CPU works but is much slower (we did not time it). The classical models run on the CPU in
  every case.

### Expected results

| What you run | What you should get |
|--------------|---------------------|
| `run_lr_svm_all.py` | Exactly the logistic regression and SVM numbers in the [results table](#results) (the fits are deterministic) |
| `evaluate.py --all` | `rgb` 0.9765 / 0.9758, `rgb_idx` 0.9854 / 0.9849, `all` 0.9864 / 0.9859 (accuracy / macro F1, seed 42) |
| CNN and DNN retraining | Close to the means in the results table, typically within about one standard deviation (0.1 to 0.3 points) |

**Note on determinism.** Training on Apple MPS is not bit-for-bit reproducible, even with fixed seeds, so retrained CNN
and DNN numbers can differ slightly in the last decimals. Other hardware (CUDA, CPU, another chip) can change the
floating-point results slightly as well, which can flip a few test predictions. The split, the normalization statistics
and the evaluation protocol are fixed, so differences stay small.

### Google Colab

<details>
<summary><b>Run everything on Colab instead of a laptop</b></summary>

Use Colab if you don't want the 7.5 GB dataset on your machine. The runtime must use Python 3.12 or newer.

**1. Turn on a GPU (optional).** *Runtime > Change runtime type* > a GPU such as T4. Data preparation runs fine on CPU;
the GPU only speeds up DNN and CNN training, and `get_device()` picks it up automatically.

**2. Set up and prepare the data** (about 10 to 20 minutes, mostly the download):

```python
!git clone https://github.com/aatmaj28/seeing-beyond-rgb.git
%cd /content/seeing-beyond-rgb
!pip install -q -r requirements.txt
!python scripts/prepare_data.py
```

**3. Run any step** from the tables above with `!`, for example `!python scripts/run_lr_svm_all.py` or
`!python scripts/evaluate.py --all`. Or load the data in your own code:

```python
from src.data.dataset import get_dataloaders
from src.data.features import load_features

train_loader, val_loader, test_loader = get_dataloaders("all", batch_size=64)
x, y = next(iter(train_loader))      # x: (64, 13, 64, 64) float32, normalized; y: (64,)
X_train, y_train = load_features("all", "train")   # (18900, 65), (18900,)
```

**Keeping the data between sessions.** Colab wipes `/content` when the session ends. To skip `prepare_data.py` next time,
save the prepared files (about 2.7 GB) to Google Drive once, and copy them back to the Colab disk in each new session
(reading directly from Drive is much slower):

```python
from google.colab import drive
drive.mount("/content/drive")

# Once, after prepare_data.py has finished:
!mkdir -p /content/drive/MyDrive/eurosat_data
!cp -r data/splits data/processed data/features /content/drive/MyDrive/eurosat_data/

# In each new session (after cloning and pip install), instead of running prepare_data.py:
!mkdir -p data && cp -r /content/drive/MyDrive/eurosat_data/* data/
```
</details>

### macOS and Windows: main guard

PyTorch data loading workers start fresh processes on macOS and Windows. All our scripts already wrap their code in
`if __name__ == "__main__":`. If you write your own training code, do the same (or pass `num_workers=0`), otherwise you
get a `RuntimeError` about starting a new process before the current one has finished bootstrapping. Linux and Colab are
not affected.

<details>
<summary><b>Using the data in your own code</b></summary>

Run Python from the repository root, so that `src` is importable.

```python
from src.data.dataset import get_dataloaders, EuroSATDataset
from src.data.features import load_features, feature_names
from src.utils import get_device, set_seed

set_seed(42)
device = get_device()   # cuda, then mps (Apple Silicon), then cpu

# Pixels for the DNN / CNN; mode is "rgb" (3 channels), "all" (13) or "rgb_idx" (6)
train_loader, val_loader, test_loader = get_dataloaders("all", batch_size=64)
ds = EuroSATDataset("val", "rgb_idx", normalize=True, augment=False)
print(ds.channel_names)   # ['B04', 'B03', 'B02', 'NDVI', 'NDWI', 'NDBI']

# Handcrafted features for logistic regression / SVM: 5 statistics per channel
X_train, y_train = load_features("rgb_idx", "train")   # (18900, 30), (18900,)
print(feature_names("rgb_idx")[:5])   # ['B04_mean', 'B04_std', 'B04_min', 'B04_max', 'B04_median']
```

Training augmentation (random flips and 90° rotations) is on for the train loader only; turn it off with
`get_dataloaders(mode, augment_train=False)`. Batch size and worker count default to
[`configs/default.yaml`](configs/default.yaml).
</details>

## Repository structure

```
seeing-beyond-rgb/
├── configs/            # default.yaml: paths, seed, split ratios, loader settings
├── src/                # constants (class and band names), config, seeding, device selection
│   └── data/           # download, split, cache, indices, normalization, datasets, handcrafted features
├── scripts/            # prepare_data, run_* experiment runners, evaluate.py, visualize_samples
├── models/
│   ├── cnn/            # small ResNet: model, training, README
│   ├── lr_svm/         # logistic regression, linear SVM, RBF SVM: training, README
│   ├── dnn/            # MLP: model, training, seed aggregation, README
│   └── ablation/       # band and band-group ablations for the RBF SVM and the CNN, README
├── tests/              # fast pytest checks (no training)
├── outputs/
│   ├── results/        # every result JSON, history CSV and summary table (committed)
│   └── figures/        # confusion matrices, training curves, comparison and ablation charts (committed)
├── report/             # LaTeX report: main.tex, sections/, figures/, references.bib, main.pdf
├── data/               # generated by prepare_data.py, not committed
└── checkpoints/        # trained models, not committed (seed 42 CNNs are in the v1.0 release)
```

## Troubleshooting

<details>
<summary><b>The dataset download fails or is very slow</b></summary>

`prepare_data.py` downloads `EuroSAT_MS.zip` from [Zenodo](https://zenodo.org/records/7711810) and checks its MD5; if that
fails (network error, HTTP error such as 403, or a bad checksum) it falls back to the same archive hosted by torchgeo.
If both fail, download `EuroSAT_MS.zip` in a browser from the Zenodo record and put it at `data/raw/EuroSAT_MS.zip`, then
run `python scripts/prepare_data.py` again: it verifies the checksum and only extracts. Steps whose outputs already exist
are always skipped, and `--force` rebuilds everything after the download.
</details>

<details>
<summary><b>pip cannot find numpy==2.5.5 (or another pinned version)</b></summary>

The pinned versions need Python 3.12 or newer. Check `python --version` inside the virtual environment and recreate it
with `python3.12 -m venv .venv`.
</details>

<details>
<summary><b>Out of memory</b></summary>

- The image cache is memory-mapped, so data loading needs little RAM. If training runs out of (GPU or unified) memory,
  lower the batch size, for example `python models/cnn/train.py --mode all --batch-size 64` (the DNN script takes the
  same option). Results will then differ slightly from ours, which used 128.
- `src.data.features.get_flat_pixels` loads raw pixels into RAM (about 4 GB for the full train split in `all` mode);
  pass `max_samples` to use a subset.
</details>

<details>
<summary><b>Training is slow</b></summary>

- Check which device is used: the first line of every training run prints it (`cuda`, `mps` or `cpu`).
- To check the code without waiting, use `--quick` (1 epoch on a few batches) or `scripts/evaluate.py` with the released
  checkpoints.
- More data loading workers can help on fast GPUs: the training scripts (`models/cnn/train.py`, `models/dnn/train.py`,
  `scripts/run_cnn_all.py`) take `--num-workers 4`; the default comes from `configs/default.yaml`.
- Laptops slow down when hot: our CNN epochs went from 55 s to about 110 s during long runs. The long runners are
  resumable, so they can be split over several sessions.
</details>

<details>
<summary><b>Problems on Apple MPS</b></summary>

- If PyTorch reports an operation that is not implemented for MPS, set `PYTORCH_ENABLE_MPS_FALLBACK=1` to run it on the CPU.
- MPS training is not bit-for-bit reproducible, so retrained numbers can differ in the last decimals (see
  [Expected results](#expected-results)).
- `scripts/evaluate.py --device cpu` evaluates on the CPU to rule out device issues.
- A `RuntimeError` about starting a new process means training code is missing the
  [main guard](#macos-and-windows-main-guard); `--num-workers 0` also avoids it.
</details>

<details>
<summary><b>Building the report</b></summary>

`latexmk -pdf main.tex` inside `report/` needs a LaTeX installation. Without one, use [Tectonic](https://tectonic-typesetting.github.io)
(`tectonic main.tex`) or upload the `report/` folder to Overleaf. See [report/README.md](report/README.md).
</details>

## References and data attribution

**Dataset.** EuroSAT is released under the MIT license by its authors
([github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT)); the data is hosted on
[Zenodo](https://zenodo.org/records/7711810). It is built from Copernicus Sentinel-2 imagery, which is free and open under
EU law; see the [Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
If you use the dataset, please cite:

1. P. Helber, B. Bischke, A. Dengel, D. Borth. **EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
   Land Cover Classification.** *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*,
   12(7):2217–2226, 2019. [doi:10.1109/JSTARS.2019.2918242](https://doi.org/10.1109/JSTARS.2019.2918242)
2. P. Helber, B. Bischke, A. Dengel, D. Borth. **Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land
   Use and Land Cover Classification.** *IGARSS 2018*, pp. 204–207, 2018.
   [doi:10.1109/IGARSS.2018.8519248](https://doi.org/10.1109/IGARSS.2018.8519248)

**Methods we build on** (full list in [report/references.bib](report/references.bib)):

3. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. *CVPR*, 2016.
   [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)
4. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). *ICLR*, 2019.
   [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
5. J. W. Rouse, R. H. Haas, J. A. Schell, D. W. Deering. Monitoring Vegetation Systems in the Great Plains with ERTS (NDVI).
   *Third ERTS-1 Symposium*, NASA, 1974.
6. S. K. McFeeters. The Use of the Normalized Difference Water Index (NDWI) in the Delineation of Open Water Features.
   *International Journal of Remote Sensing*, 17(7):1425–1432, 1996.
   [doi:10.1080/01431169608948714](https://doi.org/10.1080/01431169608948714)
7. Y. Zha, J. Gao, S. Ni. Use of Normalized Difference Built-up Index in Automatically Mapping Urban Areas from TM Imagery
   (NDBI). *International Journal of Remote Sensing*, 24(3):583–594, 2003.
   [doi:10.1080/01431160304987](https://doi.org/10.1080/01431160304987)
