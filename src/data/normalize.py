"""Per-channel normalization statistics, computed on the TRAIN split only.

We compute a mean and standard deviation for all 13 bands and the 3 indices
(16 channels) over every pixel of every training image, and save them to
data/processed/stats.json. Val and test images are normalized with these
same training statistics, so no information leaks from val/test.
"""

import json

import numpy as np
from tqdm import tqdm

from src.constants import ALL_CHANNEL_NAMES
from src.data.indices import DEFAULT_EPS, build_channels
from src.utils import get_path, load_config


def compute_channel_stats(images, eps=DEFAULT_EPS, chunk_size=256):
    """Mean and std of each of the 16 channels over all pixels of `images`.

    `images` is a (N, 13, H, W) uint16 array (a memory map is fine: we only
    read `chunk_size` images at a time). Sums are accumulated in float64
    for accuracy. Returns {channel_name: {"mean": float, "std": float}}.
    """
    n_channels = len(ALL_CHANNEL_NAMES)
    total = np.zeros(n_channels, dtype=np.float64)
    total_sq = np.zeros(n_channels, dtype=np.float64)
    count = 0
    for start in tqdm(range(0, len(images), chunk_size), desc="channel stats"):
        x = build_channels(images[start:start + chunk_size], ALL_CHANNEL_NAMES, eps)
        x = x.astype(np.float64)
        total += x.sum(axis=(0, 2, 3))
        total_sq += (x ** 2).sum(axis=(0, 2, 3))
        count += x.shape[0] * x.shape[2] * x.shape[3]

    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0.0))
    return {
        name: {"mean": float(m), "std": float(s)}
        for name, m, s in zip(ALL_CHANNEL_NAMES, mean, std)
    }


def stats_path(config=None):
    """Location of stats.json (inside the processed data folder)."""
    config = config or load_config()
    return get_path(config, "processed_dir") / "stats.json"


def save_stats(channel_stats, num_images, eps, config=None):
    """Write the per-channel stats (plus some context) to stats.json."""
    path = stats_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "computed_on": "train",
        "num_images": int(num_images),
        "eps": eps,
        "channels": channel_stats,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_stats(config=None):
    """Load stats.json and return the {channel_name: {"mean", "std"}} dict."""
    with open(stats_path(config)) as f:
        return json.load(f)["channels"]


def get_mean_std(channel_names, channel_stats):
    """Mean and std arrays (float32, shape (C,)) for the given channels, in order."""
    mean = np.array([channel_stats[c]["mean"] for c in channel_names], dtype=np.float32)
    std = np.array([channel_stats[c]["std"] for c in channel_names], dtype=np.float32)
    return mean, std


def apply_normalization(x, mean, std):
    """Standardize a (..., C, H, W) array channel-wise: (x - mean) / std."""
    return (x - mean[:, None, None]) / std[:, None, None]
