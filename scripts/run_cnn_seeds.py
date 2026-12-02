"""Run extra CNN seeds so results can be reported as mean +- std, then aggregate them.

    caffeinate -i python scripts/run_cnn_seeds.py    # run the jobs that are not done yet (resumable)
    python scripts/run_cnn_seeds.py --status         # show which jobs are done
    python scripts/run_cnn_seeds.py --aggregate      # combine whatever runs exist
    python scripts/run_cnn_seeds.py --quick          # smoke test of the job list (outputs/quick/)

Jobs run one after another in the order of JOBS, each in its own process
(models/cnn/train.py --seed-run), with the same settings as the seed 42 runs:
30 epochs, lr 1e-3, batch size 128, AdamW, cosine schedule.

Resumable: a job is skipped when its result JSON exists. train.py writes that
JSON only after training and the test evaluation have finished, so a job that
was cut off midway simply starts again from scratch on the next call. On macOS
the script also keeps the computer from idle-sleeping while it runs.

The seed only changes model initialization, augmentation, and batch order.
The train/val/test split is always the fixed seed 42 split in data/splits/.
Before running, the script checks that those files equal a fresh seed 42
split of the images and that the cached arrays match them.

--aggregate writes
    outputs/results/cnn_seeds_summary.csv      one row per mode: mean, std, and per-seed values
    outputs/results/summary.csv                cnn rows set to the means, plus std and n_seeds
    outputs/figures/cnn_modes_comparison.png   mean test macro F1 per mode with std error bars
Seed 42 comes from the original runs (cnn_{mode}.json), other seeds from
cnn_{mode}_seed{seed}.json. Std is the sample standard deviation (ddof=1).
Training time leaves out pauses such as the computer sleeping: an epoch longer
than PAUSE_FACTOR x the run's median epoch is counted at the median.
"""

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cnn.train import (  # noqa: E402
    AXIS, GRID, INK, INK_SECONDARY, MODEL_NAME, TRAIN_COLOR, update_summary,
)
from src.constants import MODE_CHANNELS, MODES, NUM_IMAGES, SPLITS  # noqa: E402
from src.data.dataset import load_arrays  # noqa: E402
from src.data.download import count_images, find_image_root  # noqa: E402
from src.data.splits import load_split, make_splits  # noqa: E402
from src.utils import get_path, load_config  # noqa: E402

TRAIN_SCRIPT = ROOT / "models" / "cnn" / "train.py"
SPLIT_SEED = 42
# Same settings as the seed 42 runs (the train.py defaults), passed explicitly.
TRAIN_SETTINGS = {"epochs": 30, "lr": 1e-3, "batch_size": 128}
# (mode, seed) in run order.
JOBS = [
    ("all", 43),
    ("rgb_idx", 43),
    ("all", 44),
    ("rgb_idx", 44),
    ("rgb", 43),
    ("rgb", 44),
]
# cnn_{mode}.json (seed 42 run) or cnn_{mode}_seed{seed}.json. Longest mode first so
# "rgb_idx" is not read as "rgb".
_MODES_PATTERN = "|".join(sorted(MODES, key=len, reverse=True))
RESULT_NAME = re.compile(rf"^{MODEL_NAME}_({_MODES_PATTERN})(?:_seed(\d+))?\.json$")
PAUSE_FACTOR = 3   # an epoch this many times longer than the run's median epoch was paused


def output_dirs(quick):
    base = ROOT / "outputs" / "quick" if quick else ROOT / "outputs"
    return base / "results", base / "figures"


def result_path(results_dir, mode, seed):
    return results_dir / f"{MODEL_NAME}_{mode}_seed{seed}.json"


def is_done(path):
    """True if the result JSON exists and can be read (it is only written at the end of a run)."""
    try:
        json.loads(Path(path).read_text())
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Running the jobs
# ---------------------------------------------------------------------------
def verify_fixed_split(config):
    """Check that data/splits/ holds the seed 42 split and that the .npy cache matches it.

    Every seed reads these same files, so this is what keeps the split fixed.
    """
    for split in SPLITS:
        on_disk = load_split(split, config)
        _, labels = load_arrays(split, config)
        if not np.array_equal(labels, on_disk["label"].to_numpy()):
            sys.exit(f"Cached labels for '{split}' do not match data/splits/{split}.csv. "
                     "Rebuild with: python scripts/prepare_data.py --force")

    image_root = find_image_root(get_path(config, "raw_dir"))
    if image_root is None or count_images(image_root) != NUM_IMAGES:
        print("Warning: raw GeoTIFFs not found, so the split could not be regenerated for the check. "
              "Using data/splits/ as is.")
        return
    split_config = copy.deepcopy(config)
    split_config["seed"] = SPLIT_SEED
    with tempfile.TemporaryDirectory() as tmp:
        split_config["paths"]["splits_dir"] = tmp
        fresh = make_splits(image_root, split_config)
    for split in SPLITS:
        if not load_split(split, config).equals(fresh[split]):
            sys.exit(f"data/splits/{split}.csv is not the seed {SPLIT_SEED} split. Stopping.")
    sizes = ", ".join(f"{s} {len(fresh[s])}" for s in SPLITS)
    print(f"Split check passed: data/splits/ is the fixed seed {SPLIT_SEED} split ({sizes}), "
          "and the cache matches it.")


def keep_awake():
    """On macOS, stop the computer from idle-sleeping until this process exits."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def print_status(results_dir):
    for i, (mode, seed) in enumerate(JOBS, 1):
        path = result_path(results_dir, mode, seed)
        print(f"  {i}. {mode:8s} seed {seed}: {'done' if is_done(path) else 'to do'}")


def run_jobs(args):
    results_dir, _ = output_dirs(args.quick)
    config = load_config()
    verify_fixed_split(config)
    keep_awake()
    print("Jobs:")
    print_status(results_dir)

    settings = []
    for name, value in TRAIN_SETTINGS.items():
        settings += [f"--{name.replace('_', '-')}", str(value)]
    if args.num_workers is not None:
        settings += ["--num-workers", str(args.num_workers)]
    if args.quick:
        settings.append("--quick")

    start = time.time()
    for i, (mode, seed) in enumerate(JOBS, 1):
        if is_done(result_path(results_dir, mode, seed)):
            continue
        print(f"\n{'=' * 70}\n[{i}/{len(JOBS)}] CNN | mode: {mode} | seed: {seed} | "
              f"started {datetime.now():%H:%M}\n{'=' * 70}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, str(TRAIN_SCRIPT), "--mode", mode, "--seed", str(seed),
                        "--seed-run", *settings], check=True)
        print(f"[{i}/{len(JOBS)}] {mode} seed {seed} finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"\nAll {len(JOBS)} jobs done ({(time.time() - start) / 60:.1f} min this session). "
          f"Next: python scripts/run_cnn_seeds.py --aggregate{' --quick' if args.quick else ''}")


# ---------------------------------------------------------------------------
# Aggregating
# ---------------------------------------------------------------------------
def collect_runs(results_dir, quick=False):
    """All finished CNN runs in results_dir, as {(mode, seed): result dict}."""
    runs = {}
    for path in sorted(results_dir.glob(f"{MODEL_NAME}_*.json")):
        match = RESULT_NAME.match(path.name)
        if not match:
            continue
        result = json.loads(path.read_text())
        if bool(result.get("quick", False)) != quick:
            continue
        if result["mode"] != match.group(1):
            raise ValueError(f"{path.name} contains mode '{result['mode']}'")
        result["history_path"] = str(path.with_name(f"{path.stem}_history.csv"))
        runs[(result["mode"], int(result["seed"]))] = result
    return runs


def active_train_seconds(result):
    """Training time without pauses, such as the computer sleeping in the middle of an epoch.

    Epochs longer than PAUSE_FACTOR x the run's median epoch are counted at the
    median. Falls back to the recorded time when there is no history CSV.
    """
    history_path = result.get("history_path")
    if not history_path or not Path(history_path).exists():
        return float(result["train_time_seconds"])
    seconds = pd.read_csv(history_path)["epoch_seconds"].to_numpy()
    median = np.median(seconds)
    paused = seconds > PAUSE_FACTOR * median
    return float(result["train_time_seconds"] - (seconds[paused] - median).sum())


def _std(values):
    return round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else None


def seeds_table(runs):
    """One row per mode: n_seeds, mean and std of test accuracy and macro F1, per-seed values."""
    all_seeds = sorted({seed for _, seed in runs})
    rows = []
    for mode in MODES:
        seeds = sorted(seed for m, seed in runs if m == mode)
        if not seeds:
            continue
        acc = [runs[(mode, s)]["test_accuracy"] for s in seeds]
        f1 = [runs[(mode, s)]["test_macro_f1"] for s in seeds]
        times = [active_train_seconds(runs[(mode, s)]) for s in seeds]
        row = {
            "model": MODEL_NAME, "mode": mode, "n_seeds": len(seeds),
            "seeds": " ".join(map(str, seeds)),
            "test_accuracy_mean": round(float(np.mean(acc)), 4), "test_accuracy_std": _std(acc),
            "test_macro_f1_mean": round(float(np.mean(f1)), 4), "test_macro_f1_std": _std(f1),
            "train_time_seconds_mean": round(float(np.mean(times)), 1),
        }
        row.update({f"test_accuracy_seed{s}": a for s, a in zip(seeds, acc)})
        row.update({f"test_macro_f1_seed{s}": f for s, f in zip(seeds, f1)})
        rows.append(row)
    columns = (["model", "mode", "n_seeds", "seeds", "test_accuracy_mean", "test_accuracy_std",
                "test_macro_f1_mean", "test_macro_f1_std", "train_time_seconds_mean"]
               + [f"test_accuracy_seed{s}" for s in all_seeds]
               + [f"test_macro_f1_seed{s}" for s in all_seeds])
    return pd.DataFrame(rows).reindex(columns=columns)


def plot_comparison(table, runs, path):
    """Bars: mean test macro F1 per mode (fewest channels first), std error bars, one dot per seed."""
    order = sorted(table["mode"], key=lambda m: len(MODE_CHANNELS[m]))
    table = table.set_index("mode").loc[order]
    means = table["test_macro_f1_mean"].to_numpy(dtype=float)
    stds = table["test_macro_f1_std"].fillna(0).to_numpy(dtype=float)
    per_seed = [[runs[(m, int(s))]["test_macro_f1"] for s in table.loc[m, "seeds"].split()] for m in order]
    x = np.arange(len(order))

    # The modes differ by about 1 point of F1, invisible on a 0-1 axis, so the axis is zoomed
    # (in steps of 0.05, so the bar heights are not stretched more than needed).
    label_at = [max(mean + std, max(values)) for mean, std, values in zip(means, stds, per_seed)]
    y_min = max(0.0, np.floor((min(min(v) for v in per_seed) - 0.01) * 20) / 20)
    y_max = max(label_at) + 0.15 * (max(label_at) - y_min)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.bar(x, means, width=0.56, color=TRAIN_COLOR, zorder=2)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=1.5, capsize=7, zorder=3)
    for xi, values in zip(x, per_seed):
        # Alternate the dots left and right of the error bar so none sits on it.
        offsets = [(-1) ** k * (0.12 + 0.06 * (k // 2)) for k in range(len(values))]
        ax.scatter(xi + np.asarray(offsets), values, s=26, color="#ffffff", edgecolor=INK,
                   linewidth=1, zorder=4)
    for xi, mean, std, top in zip(x, means, stds, label_at):
        label = f"{mean:.4f} ± {std:.4f}" if std else f"{mean:.4f}"
        ax.annotate(label, (xi, top), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xticks(x, [f"{m}\n{len(MODE_CHANNELS[m])} channels" for m in order], fontsize=10, color=INK)
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel("Test macro F1", color=INK_SECONDARY, fontsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9)
    ax.tick_params(axis="x", length=0)

    n = table["n_seeds"].tolist()
    seeds_text = f"{n[0]} seeds" if len(set(n)) == 1 else "seeds per mode: " + ", ".join(map(str, n))
    axis_note = f" The y-axis starts at {y_min:.2f}." if y_min > 0 else ""
    ax.set_title("CNN: test macro F1 by input mode", loc="left", fontsize=12, color=INK, pad=24)
    ax.text(0, 1.02, f"Mean ± std over {seeds_text}; dots are single runs.{axis_note}",
            transform=ax.transAxes, fontsize=9, color=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def aggregate(quick=False):
    results_dir, figures_dir = output_dirs(quick)
    runs = collect_runs(results_dir, quick)
    if not runs:
        sys.exit(f"No CNN results found in {results_dir}")
    table = seeds_table(runs)
    seeds_path = results_dir / "cnn_seeds_summary.csv"
    table.to_csv(seeds_path, index=False)

    for _, row in table.iterrows():
        update_summary(results_dir / "summary.csv", {
            "model": MODEL_NAME, "mode": row["mode"],
            "test_accuracy": row["test_accuracy_mean"], "test_macro_f1": row["test_macro_f1_mean"],
            "train_time_seconds": row["train_time_seconds_mean"],
            "test_accuracy_std": row["test_accuracy_std"], "test_macro_f1_std": row["test_macro_f1_std"],
            "n_seeds": int(row["n_seeds"]),
        })

    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / "cnn_modes_comparison.png"
    plot_comparison(table, runs, figure_path)

    shown = table[["mode", "n_seeds", "seeds", "test_accuracy_mean", "test_accuracy_std",
                   "test_macro_f1_mean", "test_macro_f1_std"]]
    print(shown.to_string(index=False))
    for (mode, seed), result in sorted(runs.items()):
        paused = result["train_time_seconds"] - active_train_seconds(result)
        if paused > 0:
            print(f"Note: {mode} seed {seed} was paused for {paused / 60:.0f} min "
                  "(left out of its training time)")
    for path in (seeds_path, results_dir / "summary.csv", figure_path):
        print(f"Wrote {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Run extra CNN seeds (resumable) and aggregate them.")
    parser.add_argument("--aggregate", action="store_true", help="combine the finished runs, train nothing")
    parser.add_argument("--status", action="store_true", help="show which jobs are done, train nothing")
    parser.add_argument("--quick", action="store_true", help="smoke test, written to outputs/quick/")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers, passed on to train.py")
    args = parser.parse_args()

    if args.status:
        print_status(output_dirs(args.quick)[0])
    elif args.aggregate:
        aggregate(args.quick)
    else:
        run_jobs(args)


if __name__ == "__main__":
    main()
