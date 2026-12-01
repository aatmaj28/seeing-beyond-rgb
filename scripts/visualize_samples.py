"""Save a grid with one RGB example per class to outputs/figures/samples.png.

    python scripts/visualize_samples.py

The RGB image is built from bands B04 (red), B03 (green), B02 (blue) of the
multispectral GeoTIFFs. Raw Sentinel-2 values are dark when shown directly,
so each channel gets a percentile contrast stretch (limits shared across
the 10 panels) and a mild gamma. The stretch is for display only; it is
never used for training.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import CLASS_NAMES, RGB_BANDS  # noqa: E402
from src.data.dataset import load_arrays  # noqa: E402
from src.data.indices import build_channels  # noqa: E402
from src.utils import get_path, load_config, set_seed  # noqa: E402


def percentile_stretch(rgb, low=0.5, high=99.5, gamma=0.7):
    """Scale (N, 3, H, W) RGB images to [0, 1], channel by channel.

    The low/high percentiles of each channel are computed over ALL the given
    images together. Stretching channels separately removes the blue cast
    from atmospheric haze in the raw top-of-atmosphere values, and sharing
    the limits across images keeps colors comparable between panels (and
    avoids blowing up noise in uniform scenes such as SeaLake). A gamma below
    1 brightens dark scenes (water, forest) so they are not shown as black.
    """
    lo = np.percentile(rgb, low, axis=(0, 2, 3), keepdims=True)
    hi = np.percentile(rgb, high, axis=(0, 2, 3), keepdims=True)
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** gamma


def main():
    config = load_config()
    set_seed(config["seed"])
    images, labels = load_arrays("train", config)
    rng = np.random.default_rng(config["seed"])

    # One random example per class -> (10, 3, 64, 64) RGB, then stretch for display.
    picks = [rng.choice(np.flatnonzero(labels == label)) for label in range(len(CLASS_NAMES))]
    rgb = percentile_stretch(build_channels(images[np.array(picks)], RGB_BANDS))

    fig, axes = plt.subplots(2, 5, figsize=(13, 6))
    for ax, name, img in zip(axes.flat, CLASS_NAMES, rgb):
        ax.imshow(img.transpose(1, 2, 0))   # (H, W, 3) for matplotlib
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.suptitle("EuroSAT MS: one RGB example per class (B04, B03, B02, percentile stretch)")
    fig.tight_layout()

    out_path = get_path(config, "figures_dir") / "samples.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
