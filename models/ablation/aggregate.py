"""Combine the band ablation results into tables and a bar chart (works with whatever exists).

    python models/ablation/aggregate.py

Reads outputs/results/ablation_svm.json and ablation_cnn_drop_{group}.json, and the seed 42
CNN result on all (cnn_all.json) as the CNN baseline. Writes
    outputs/results/ablation_cnn.csv           per group: test metrics and macro F1 drop vs seed 42 all
    outputs/figures/ablation_drops.png         drop in test macro F1: per band (RBF SVM) and per group
                                               (RBF SVM and CNN)
A positive drop means the model got worse without that band or group. Single-seed CNN
differences below about 0.2 points are within run-to-run noise.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.ablation.bands import BAND_GROUPS, GROUP_LABELS  # noqa: E402
from models.cnn.train import AXIS, GRID, INK, INK_SECONDARY, TRAIN_COLOR, VAL_COLOR  # noqa: E402
from src.utils import PROJECT_ROOT  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
SVM_COLOR, CNN_COLOR = TRAIN_COLOR, VAL_COLOR


def svm_table():
    path = RESULTS_DIR / "ablation_svm.json"
    return pd.DataFrame(json.loads(path.read_text())["rows"]) if path.exists() else None


def cnn_table():
    """One row per finished CNN group ablation, with the drop versus the seed 42 all run."""
    base = json.loads((RESULTS_DIR / "cnn_all.json").read_text())
    rows = []
    for group in BAND_GROUPS:
        path = RESULTS_DIR / f"ablation_cnn_drop_{group}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if r.get("quick"):
            continue
        rows.append({"dropped": group, "bands_dropped": " ".join(r["dropped_bands"]),
                     "in_channels": r["in_channels"], "best_epoch": r["best_epoch"],
                     "best_val_macro_f1": r["best_val_macro_f1"], "test_accuracy": r["test_accuracy"],
                     "test_macro_f1": r["test_macro_f1"],
                     "macro_f1_drop": round(base["test_macro_f1"] - r["test_macro_f1"], 4),
                     "baseline_test_macro_f1": base["test_macro_f1"]})
    return pd.DataFrame(rows) if rows else None


def _style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(axis="y", colors=INK_SECONDARY)
    ax.tick_params(axis="x", length=0, colors=INK)


def plot_ablation(svm, cnn, path, figsize=(11, 4), fontsize=9, dpi=150):
    """Left: drop per band (RBF SVM), largest first. Right: drop per group, RBF SVM and CNN side by side."""
    plt.rcParams.update({"font.size": fontsize})
    fig, (ax_band, ax_group) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.45, 1]})

    bands = svm[svm["kind"] == "band"].sort_values("macro_f1_drop", ascending=False)
    x = np.arange(len(bands))
    ax_band.bar(x, 100 * bands["macro_f1_drop"], width=0.62, color=SVM_COLOR, zorder=2)
    ax_band.set_xticks(x, bands["dropped"], rotation=45, ha="right")
    ax_band.set_ylabel("Drop in test macro F1 (points)", color=INK_SECONDARY)
    ax_band.set_title("RBF SVM, one band removed", loc="left", color=INK, fontsize=fontsize + 1)
    _style(ax_band)

    groups = list(BAND_GROUPS)
    svm_groups = svm[svm["kind"] == "group"].set_index("dropped").reindex(groups)["macro_f1_drop"]
    xg, width = np.arange(len(groups)), 0.38
    ax_group.bar(xg - width / 2, 100 * svm_groups, width=width, color=SVM_COLOR, label="RBF SVM", zorder=2)
    if cnn is not None:
        cnn_groups = cnn.set_index("dropped").reindex(groups)["macro_f1_drop"]
        ax_group.bar(xg + width / 2, 100 * cnn_groups, width=width, color=CNN_COLOR,
                     label="CNN (seed 42)", zorder=2)
    ax_group.set_xticks(xg, [GROUP_LABELS[g] for g in groups], rotation=45, ha="right")
    ax_group.set_title("One band group removed", loc="left", color=INK, fontsize=fontsize + 1)
    ax_group.legend(frameon=False, labelcolor=INK_SECONDARY, loc="upper right")
    _style(ax_group)

    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def aggregate():
    svm, cnn = svm_table(), cnn_table()
    if cnn is not None:
        cnn.to_csv(RESULTS_DIR / "ablation_cnn.csv", index=False)
        print(cnn[["dropped", "test_macro_f1", "macro_f1_drop", "best_epoch"]].to_string(index=False))
    if svm is not None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plot_ablation(svm, cnn, FIGURES_DIR / "ablation_drops.png")
        print(svm[["kind", "dropped", "test_macro_f1", "macro_f1_drop"]].to_string(index=False))
    if svm is None and cnn is None:
        print("No ablation results yet.")


if __name__ == "__main__":
    aggregate()
