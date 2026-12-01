"""Prepare everything the models need, in one command:

    python scripts/prepare_data.py            # skips steps whose outputs exist
    python scripts/prepare_data.py --force    # rebuild splits, cache, stats, features

Steps:
    1. Download + extract EuroSAT MS        -> data/raw/
    2. Stratified 70/15/15 split (seed 42)  -> data/splits/{train,val,test}.csv
    3. Cache images as uint16 .npy          -> data/processed/{split}_images.npy, _labels.npy
    4. Train-only channel mean/std          -> data/processed/stats.json
    5. Band order check (from the pixel values)
    6. Handcrafted features                 -> data/features/{mode}_{split}.npz
    7. Sanity checks: shapes, dtypes, NaN/inf, class counts, mean NDVI per class
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Make `src` importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import (  # noqa: E402
    ALL_CHANNEL_NAMES, BAND_INDEX, BAND_NAMES, CLASS_NAMES, IMAGE_SIZE,
    MODE_CHANNELS, MODES, NUM_BANDS, NUM_CLASSES, SPLITS,
)
from src.data.dataset import EuroSATDataset, build_cache, cache_exists, load_arrays  # noqa: E402
from src.data.download import download_eurosat  # noqa: E402
from src.data.features import build_features, features_exist, load_features, feature_names  # noqa: E402
from src.data.indices import build_channels  # noqa: E402
from src.data.normalize import (  # noqa: E402
    apply_normalization, compute_channel_stats, get_mean_std, load_stats, save_stats, stats_path,
)
from src.data.splits import class_count_table, load_split, make_splits, splits_exist  # noqa: E402
from src.utils import load_config, set_seed  # noqa: E402


def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def check_band_order(config, n_images=500):
    """Confirm BAND_NAMES matches the files, using known Sentinel-2 behaviour.

    * Resolution: B01, B09, B10 are captured at 60 m and upsampled to 10 m,
      so they are the smoothest bands (smallest difference between
      neighbouring pixels). B02, B03, B04, B08 are native 10 m, so they are
      the sharpest.
    * B10 (cirrus, 1375 nm) is absorbed by water vapour, so near the ground
      it is almost zero: it must have by far the lowest mean.
    * B8A (narrow NIR, 865 nm) must correlate most with its red-edge / NIR
      neighbours (B06, B07, B08).
    If B8A were stored between B08 and B09 instead, these checks would fail.
    """
    stats = load_stats(config)
    means = np.array([stats[b]["mean"] for b in BAND_NAMES])

    images, _ = load_arrays("train", config)
    rng = np.random.default_rng(config["seed"])
    idx = np.sort(rng.choice(len(images), size=min(n_images, len(images)), replace=False))
    sample = images[idx].astype(np.float64)                     # (n, 13, 64, 64)

    # Smoothness: mean |difference between horizontal neighbours| / band std.
    sharpness = np.abs(np.diff(sample, axis=-1)).mean(axis=(0, 2, 3)) / sample.std(axis=(0, 2, 3))
    corr = np.corrcoef(sample.transpose(1, 0, 2, 3).reshape(NUM_BANDS, -1))

    print("Band  train mean  sharpness")
    for i, name in enumerate(BAND_NAMES):
        print(f"  {name}  {means[i]:9.1f}  {sharpness[i]:9.3f}")

    order = np.argsort(sharpness)
    smoothest = {BAND_NAMES[i] for i in order[:3]}
    sharpest = {BAND_NAMES[i] for i in order[-4:]}
    lowest = BAND_NAMES[int(np.argmin(means))]
    b8a = BAND_INDEX["B8A"]
    others = [i for i in range(NUM_BANDS) if i != b8a]
    closest = BAND_NAMES[others[int(np.argmax(corr[b8a, others]))]]

    checks = {
        f"3 smoothest bands {sorted(smoothest)} == 60 m bands [B01, B09, B10]":
            smoothest == {"B01", "B09", "B10"},
        f"4 sharpest bands {sorted(sharpest)} == 10 m bands [B02, B03, B04, B08]":
            sharpest == {"B02", "B03", "B04", "B08"},
        f"lowest-mean band {lowest} == B10 (cirrus)":
            lowest == "B10",
        f"band most correlated with B8A ({closest}) is in [B06, B07, B08]":
            closest in ("B06", "B07", "B08"),
    }
    for text, ok in checks.items():
        print(f"{'OK     ' if ok else 'WARNING'} {text}")
    all_ok = all(checks.values())
    if not all_ok:
        print("WARNING: band order in src/constants.py may not match the GeoTIFFs!")
    return all_ok


def check_arrays(config):
    """Shapes, dtypes, label ranges, and a NaN/inf scan of every channel."""
    stats = load_stats(config)
    mean, std = get_mean_std(ALL_CHANNEL_NAMES, stats)
    eps = config["indices"]["eps"]
    all_ok = True
    for split in SPLITS:
        images, labels = load_arrays(split, config)
        n_rows = len(load_split(split, config))
        shape_ok = images.shape == (n_rows, NUM_BANDS, IMAGE_SIZE, IMAGE_SIZE)
        dtype_ok = images.dtype == np.uint16 and labels.dtype == np.int64
        label_ok = labels.min() >= 0 and labels.max() < NUM_CLASSES and len(labels) == n_rows

        # Scan all 16 channels (13 bands + 3 indices), raw and normalized.
        bad = 0
        for start in range(0, len(images), 512):
            x = build_channels(images[start:start + 512], ALL_CHANNEL_NAMES, eps)
            bad += int((~np.isfinite(x)).sum() + (~np.isfinite(apply_normalization(x, mean, std))).sum())

        ok = shape_ok and dtype_ok and label_ok and bad == 0
        all_ok &= ok
        print(f"{split:5s}: images {images.shape} {images.dtype}, labels {labels.shape} "
              f"{labels.dtype} [{labels.min()}..{labels.max()}], non-finite values: {bad}"
              f"  -> {'OK' if ok else 'PROBLEM'}")

    print("\nOne sample from EuroSATDataset per mode (normalized):")
    for mode in MODES:
        x, y = EuroSATDataset("train", mode, config=config)[0]
        expected = (len(MODE_CHANNELS[mode]), IMAGE_SIZE, IMAGE_SIZE)
        ok = tuple(x.shape) == expected and str(x.dtype) == "torch.float32"
        all_ok &= ok
        print(f"  {mode:8s}: {tuple(x.shape)} {x.dtype}, label={y}, "
              f"min={x.min():.2f} max={x.max():.2f}  -> {'OK' if ok else 'PROBLEM'}")

    print("\nHandcrafted features:")
    for mode in MODES:
        for split in SPLITS:
            X, y = load_features(mode, split, config)
            ok = X.shape[1] == len(feature_names(mode)) and np.isfinite(X).all() and len(X) == len(y)
            all_ok &= ok
            print(f"  {mode:8s} {split:5s}: X {X.shape} {X.dtype}, y {y.shape}  -> {'OK' if ok else 'PROBLEM'}")
    return all_ok


def check_ndvi_per_class(config):
    """Mean NDVI per class on the train split. Forest should be high, SeaLake lowest."""
    X, y = load_features("rgb_idx", "train", config)
    col = feature_names("rgb_idx").index("NDVI_mean")
    ndvi = {name: float(X[y == i, col].mean()) for i, name in enumerate(CLASS_NAMES)}
    ranked = sorted(ndvi, key=ndvi.get, reverse=True)
    for name in ranked:
        print(f"  {name:22s} {ndvi[name]:+.3f}")

    forest_ok = ndvi["Forest"] > 0.5 and ranked.index("Forest") < 3
    sealake_ok = ranked[-1] == "SeaLake"
    print(f"Forest is high (> 0.5 and top 3): {'OK' if forest_ok else 'WARNING'}")
    print(f"SeaLake is the lowest class:      {'OK' if sealake_ok else 'WARNING'}")
    if not (forest_ok and sealake_ok):
        print("WARNING: NDVI pattern is unexpected; check band order and index formulas.")
    return forest_ok and sealake_ok


def main():
    parser = argparse.ArgumentParser(description="Prepare the EuroSAT MS data pipeline.")
    parser.add_argument("--config", default=None, help="path to a YAML config (default: configs/default.yaml)")
    parser.add_argument("--force", action="store_true", help="rebuild splits, cache, stats and features")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    start = time.time()
    rebuild = args.force  # once a step is rebuilt, every later step is rebuilt too

    header("1. Download EuroSAT MS")
    image_root = download_eurosat(config)

    header("2. Stratified train / val / test split")
    if rebuild or not splits_exist(config):
        make_splits(image_root, config)
        rebuild = True
        print("Split CSVs written.")
    else:
        print("Split CSVs already exist, reusing them.")
    splits = {s: load_split(s, config) for s in SPLITS}
    print("\nImages per class and split:")
    print(class_count_table(splits).to_string())

    header("3. Cache images as uint16 .npy (memory-mappable)")
    if rebuild or not cache_exists(config):
        for split in SPLITS:
            build_cache(split, config)
        rebuild = True
    else:
        print("Cache already exists, reusing it.")

    header("4. Normalization stats (train split only)")
    if rebuild or not stats_path(config).exists():
        train_images, _ = load_arrays("train", config)
        channel_stats = compute_channel_stats(train_images, config["indices"]["eps"])
        print(f"Saved {save_stats(channel_stats, len(train_images), config['indices']['eps'], config)}")
        rebuild = True
    else:
        print("stats.json already exists, reusing it.")
    for name, s in load_stats(config).items():
        print(f"  {name:5s} mean={s['mean']:10.4f}  std={s['std']:10.4f}")

    header("5. Band order check")
    band_ok = check_band_order(config)

    header("6. Handcrafted features")
    if rebuild or not features_exist(config):
        build_features(config)
        print("Feature files written.")
    else:
        print("Feature files already exist, reusing them.")

    header("7. Sanity checks: shapes, dtypes, NaN/inf")
    arrays_ok = check_arrays(config)

    header("8. Sanity check: mean NDVI per class (train)")
    ndvi_ok = check_ndvi_per_class(config)

    header("Summary")
    print(f"Band order check : {'OK' if band_ok else 'WARNING'}")
    print(f"Array checks     : {'OK' if arrays_ok else 'PROBLEM'}")
    print(f"NDVI check       : {'OK' if ndvi_ok else 'WARNING'}")
    print(f"Done in {time.time() - start:.0f} s")
    if not arrays_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
