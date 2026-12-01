"""Handcrafted features for the classical models (logistic regression, SVM).

For every channel of an input mode we summarize the 64 x 64 pixels with five
statistics: mean, std, min, max, median. Features are ordered channel by
channel, e.g. for "rgb":
    B04_mean, B04_std, B04_min, B04_max, B04_median, B03_mean, ..., B02_median
which gives rgb = 15, all = 65, rgb_idx = 30 features.

Features use raw channel values (band digital numbers, index values in
[-1, 1]). Scale them before training, e.g. with sklearn's StandardScaler
fitted on the training features only.

Saved to data/features/{mode}_{split}.npz with arrays X, y, feature_names.
"""

import numpy as np
from tqdm import tqdm

from src.constants import ALL_CHANNEL_NAMES, FEATURE_STATS, MODE_CHANNELS, MODES, SPLITS
from src.data.dataset import load_arrays
from src.data.indices import DEFAULT_EPS, build_channels, build_mode_channels
from src.data.normalize import apply_normalization, get_mean_std, load_stats
from src.utils import get_path, load_config


def channel_summary(x):
    """Summary stats of each channel: (N, C, H, W) -> (N, C, 5).

    The last axis follows FEATURE_STATS: mean, std, min, max, median.
    """
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    return np.stack([
        flat.mean(axis=-1),
        flat.std(axis=-1),
        flat.min(axis=-1),
        flat.max(axis=-1),
        np.median(flat, axis=-1),
    ], axis=-1).astype(np.float32)


def compute_all_channel_summaries(images, eps=DEFAULT_EPS, chunk_size=256):
    """Summary stats for all 16 channels (13 bands + 3 indices): (N, 16, 5).

    Computed once per split; each mode then just selects its channels.
    """
    out = np.empty((len(images), len(ALL_CHANNEL_NAMES), len(FEATURE_STATS)), dtype=np.float32)
    for start in tqdm(range(0, len(images), chunk_size), desc="features"):
        x = build_channels(images[start:start + chunk_size], ALL_CHANNEL_NAMES, eps)
        out[start:start + len(x)] = channel_summary(x)
    return out


def feature_names(mode):
    """Names of the features for a mode, e.g. ["B04_mean", "B04_std", ...]."""
    return [f"{ch}_{stat}" for ch in MODE_CHANNELS[mode] for stat in FEATURE_STATS]


def features_path(mode, split, config=None):
    """Location of the feature file for (mode, split)."""
    config = config or load_config()
    return get_path(config, "features_dir") / f"{mode}_{split}.npz"


def features_exist(config=None):
    """True if feature files exist for every mode and split."""
    return all(features_path(m, s, config).exists() for m in MODES for s in SPLITS)


def build_features(config=None):
    """Compute and save handcrafted features for every mode and split."""
    config = config or load_config()
    eps = config["indices"]["eps"]
    get_path(config, "features_dir").mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        images, labels = load_arrays(split, config)
        summaries = compute_all_channel_summaries(images, eps)  # (N, 16, 5)
        for mode in MODES:
            idx = [ALL_CHANNEL_NAMES.index(ch) for ch in MODE_CHANNELS[mode]]
            X = summaries[:, idx, :].reshape(len(labels), -1)
            np.savez(features_path(mode, split, config), X=X, y=labels,
                     feature_names=np.array(feature_names(mode)))


def load_features(mode, split, config=None):
    """Load handcrafted features for a mode and split: returns (X, y).

    X has shape (N, 5 * channels): rgb -> 15, all -> 65, rgb_idx -> 30.
    """
    with np.load(features_path(mode, split, config)) as data:
        return data["X"], data["y"]


def get_flat_pixels(split, mode, normalize=True, max_samples=None, config=None):
    """Raw pixels flattened to one vector per image, e.g. for PCA experiments.

    Returns X of shape (N, C * 64 * 64) float32 and y of shape (N,).
    Memory note: the full train split in "all" mode is about 4 GB as
    float32, so use `max_samples` to work with a random subset.

    Args:
        split: "train", "val" or "test".
        mode: "rgb", "all" or "rgb_idx".
        normalize: standardize channels with the TRAIN mean/std.
        max_samples: if set, a random (seeded) subset of this many images.
    """
    config = config or load_config()
    images, labels = load_arrays(split, config)
    idx = np.arange(len(labels))
    if max_samples is not None and max_samples < len(idx):
        rng = np.random.default_rng(config["seed"])
        idx = np.sort(rng.choice(idx, size=max_samples, replace=False))

    x = build_mode_channels(images[idx], mode, config["indices"]["eps"])
    if normalize:
        mean, std = get_mean_std(MODE_CHANNELS[mode], load_stats(config))
        x = apply_normalization(x, mean, std)
    return x.reshape(len(idx), -1).astype(np.float32, copy=False), labels[idx]
