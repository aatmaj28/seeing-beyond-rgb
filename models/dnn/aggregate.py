"""Combine the DNN runs over seeds (works with whatever runs exist).

    python models/dnn/aggregate.py

Writes
    outputs/results/dnn_seeds_summary.csv      one row per mode: mean, std (ddof=1) and per-seed values
    outputs/results/summary.csv                dnn rows with the means, std and n_seeds
    outputs/figures/dnn_{rgb,all}_confusion.png  seed 42 test confusion matrices
Training time leaves out pauses such as the computer sleeping, as for the CNN.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.cnn.train import update_summary  # noqa: E402
from models.lr_svm.train import plot_confusion  # noqa: E402
from scripts.run_cnn_seeds import seeds_table  # noqa: E402
from src.constants import MODES  # noqa: E402
from src.utils import PROJECT_ROOT  # noqa: E402

MODEL_NAME = "dnn"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
_MODES_PATTERN = "|".join(sorted(MODES, key=len, reverse=True))
RESULT_NAME = re.compile(rf"^{MODEL_NAME}_({_MODES_PATTERN})_seed(\d+)\.json$")


def collect_runs(results_dir=RESULTS_DIR):
    """All finished full DNN runs, as {(mode, seed): result dict}."""
    runs = {}
    for path in sorted(results_dir.glob(f"{MODEL_NAME}_*_seed*.json")):
        match = RESULT_NAME.match(path.name)
        if not match:
            continue
        result = json.loads(path.read_text())
        if result.get("quick"):
            continue
        result["history_path"] = str(path.with_name(f"{path.stem}_history.csv"))
        runs[(result["mode"], int(result["seed"]))] = result
    return runs


def aggregate():
    runs = collect_runs()
    if not runs:
        print("No DNN runs yet.")
        return None
    table = seeds_table(runs)
    table["model"] = MODEL_NAME
    table.to_csv(RESULTS_DIR / "dnn_seeds_summary.csv", index=False)
    for _, row in table.iterrows():
        update_summary(RESULTS_DIR / "summary.csv", {
            "model": MODEL_NAME, "mode": row["mode"],
            "test_accuracy": row["test_accuracy_mean"], "test_macro_f1": row["test_macro_f1_mean"],
            "train_time_seconds": row["train_time_seconds_mean"],
            "test_accuracy_std": row["test_accuracy_std"], "test_macro_f1_std": row["test_macro_f1_std"],
            "n_seeds": int(row["n_seeds"]),
        })
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("rgb", "all"):
        result = runs.get((mode, 42))
        if result is None:
            continue
        title = (f"DNN (MLP), {mode} mode, seed 42: test confusion matrix (row-normalized)\n"
                 f"accuracy {result['test_accuracy']:.4f}, macro F1 {result['test_macro_f1']:.4f}")
        plot_confusion(np.array(result["confusion_matrix"]), title, FIGURES_DIR / f"dnn_{mode}_confusion.png")
    print(table[["mode", "n_seeds", "seeds", "test_accuracy_mean", "test_accuracy_std",
                 "test_macro_f1_mean", "test_macro_f1_std"]].to_string(index=False))
    return table


if __name__ == "__main__":
    aggregate()
