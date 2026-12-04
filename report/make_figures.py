"""Build the figures in report/figures/ at the size they are printed in the report.

    python report/make_figures.py

Same data and style as outputs/figures/, redrawn so the labels stay readable on the page:
    samples.png                 one RGB example per class, as one row (same images and stretch
                                as scripts/visualize_samples.py; needs the local data cache,
                                skipped if it is missing)
    cnn_modes_comparison.png    mean test macro F1 per mode, std error bars, one dot per seed
                                (outputs/results/cnn_seeds_summary.csv)
    cnn_confusion_rgb_all.png   seed 42 test confusion matrices for rgb and all
                                (outputs/results/cnn_rgb.json, cnn_all.json)
    ablation_drops.png          drop in test macro F1 per removed band (RBF SVM) and per removed
                                band group (RBF SVM and CNN), from models/ablation/aggregate.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.ablation.aggregate import cnn_table, plot_ablation, svm_table  # noqa: E402
from models.cnn.train import AXIS, GRID, INK, INK_SECONDARY, SEQUENTIAL_BLUES, TRAIN_COLOR  # noqa: E402
from scripts.visualize_samples import percentile_stretch  # noqa: E402
from src.constants import CLASS_NAMES, MODE_CHANNELS, RGB_BANDS  # noqa: E402
from src.data.dataset import cache_exists, load_arrays  # noqa: E402
from src.data.indices import build_channels  # noqa: E402
from src.utils import load_config  # noqa: E402

RESULTS = ROOT / "outputs" / "results"
OUT = Path(__file__).resolve().parent / "figures"
SHORT_NAMES = {"HerbaceousVegetation": "HerbVeg", "PermanentCrop": "PermCrop"}
DPI = 300

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8})


def _style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(axis="y", colors=INK_SECONDARY)
    ax.tick_params(axis="x", length=0, colors=INK)


def samples_strip(path):
    """One training image per class in a single row, picked and stretched as in visualize_samples.py."""
    config = load_config()
    if not cache_exists(config):
        print("Data cache not found: keeping the existing samples.png")
        return
    images, labels = load_arrays("train", config)
    rng = np.random.default_rng(config["seed"])
    picks = [rng.choice(np.flatnonzero(labels == label)) for label in range(len(CLASS_NAMES))]
    rgb = percentile_stretch(build_channels(images[np.array(picks)], RGB_BANDS))

    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(6.5, 0.9))
    for ax, name, img in zip(axes, CLASS_NAMES, rgb):
        ax.imshow(img.transpose(1, 2, 0))
        ax.set_title(SHORT_NAMES.get(name, name), fontsize=6.5, color=INK, pad=2)
        ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.84, wspace=0.06)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def comparison_chart(path):
    """Bars: mean test macro F1 per mode (fewest channels first), std error bars, dots per seed."""
    table = pd.read_csv(RESULTS / "cnn_seeds_summary.csv")
    order = sorted(table["mode"], key=lambda m: len(MODE_CHANNELS[m]))
    table = table.set_index("mode").loc[order]
    seeds = [int(s) for s in table["seeds"].iloc[0].split()]
    means = table["test_macro_f1_mean"].to_numpy()
    stds = table["test_macro_f1_std"].to_numpy()
    per_seed = [[table.loc[m, f"test_macro_f1_seed{s}"] for s in seeds] for m in order]
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    ax.bar(x, means, width=0.56, color=TRAIN_COLOR, zorder=2)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=1, capsize=4, zorder=3)
    for xi, values in zip(x, per_seed):
        offsets = [(-1) ** k * (0.12 + 0.06 * (k // 2)) for k in range(len(values))]
        ax.scatter(xi + np.asarray(offsets), values, s=12, color="#ffffff", edgecolor=INK,
                   linewidth=0.7, zorder=4)
    for xi, mean, std, values in zip(x, means, stds, per_seed):
        ax.annotate(f"{mean:.4f} ± {std:.4f}", (xi, max(mean + std, max(values))), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [f"{m}\n{len(MODE_CHANNELS[m])} channels" for m in order])
    ax.set_ylim(0.95, 0.992)
    ax.set_ylabel("Test macro F1 (axis starts at 0.95)", color=INK_SECONDARY)
    _style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def confusion_pair(path):
    """Seed 42 test confusion matrices (counts) for rgb and all, shaded by share of the true class."""
    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)
    labels = [SHORT_NAMES.get(c, c) for c in CLASS_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95), sharey=True, layout="constrained")
    for ax, mode in zip(axes, ("rgb", "all")):
        result = json.loads((RESULTS / f"cnn_{mode}.json").read_text())
        assert result["seed"] == 42 and not result["quick"]
        cm = np.array(result["confusion_matrix"])
        share = cm / cm.sum(axis=1, keepdims=True)
        image = ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=5.5,
                            color="#ffffff" if share[i, j] > 0.5 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0, colors=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        errors = int(cm.sum() - np.trace(cm))
        ax.set_title(f"{mode}: {errors} errors, macro F1 {result['test_macro_f1']:.4f}",
                     color=INK, loc="left")
        ax.set_xlabel("Predicted class", color=INK_SECONDARY)
    axes[0].set_ylabel("True class", color=INK_SECONDARY)
    cbar = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label("Share of true class", color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples_strip(OUT / "samples.png")
    comparison_chart(OUT / "cnn_modes_comparison.png")
    confusion_pair(OUT / "cnn_confusion_rgb_all.png")
    svm = svm_table()
    if svm is not None:
        plot_ablation(svm, cnn_table(), OUT / "ablation_drops.png", figsize=(6.5, 2.35), fontsize=7, dpi=DPI)
    print(f"Wrote {', '.join(sorted(p.name for p in OUT.glob('*.png')))} to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
