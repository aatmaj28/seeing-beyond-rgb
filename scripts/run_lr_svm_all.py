"""Train logistic regression, linear SVM and RBF SVM on all three input modes (9 runs).

    python scripts/run_lr_svm_all.py                 # all 9 runs, then the figures
    python scripts/run_lr_svm_all.py --quick         # smoke test of every run (outputs/quick/)
    python scripts/run_lr_svm_all.py --figures-only  # redraw the figures from the saved results

Each run is a separate models/lr_svm/train.py process. Afterwards, for rgb and for
all, the model with the best validation macro F1 is picked (the test set plays no
part in the choice) and its test confusion matrix is saved to
outputs/figures/lr_svm_best_{mode}_confusion.png.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.lr_svm.train import MODELS, plot_confusion  # noqa: E402
from src.constants import MODES  # noqa: E402

TRAIN_SCRIPT = ROOT / "models" / "lr_svm" / "train.py"
FIGURE_MODES = ("rgb", "all")
NAMES = {"logreg": "logistic regression", "linear_svm": "linear SVM", "rbf_svm": "RBF SVM"}


def output_dirs(quick):
    base = ROOT / "outputs" / "quick" if quick else ROOT / "outputs"
    return base / "results", base / "figures"


def best_model_figures(quick):
    """Confusion matrix of the model with the best val macro F1, for rgb and for all."""
    results_dir, figures_dir = output_dirs(quick)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for mode in FIGURE_MODES:
        results = [json.loads((results_dir / f"{m}_{mode}.json").read_text()) for m in MODELS]
        best = max(results, key=lambda r: r["best_val_macro_f1"])   # first wins a tie
        params = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in best["best_params"].items())
        title = (f"Best LR/SVM on {mode} (by val macro F1): {NAMES[best['model']]}, {params}\n"
                 f"test accuracy {best['test_accuracy']:.4f}, macro F1 {best['test_macro_f1']:.4f}, "
                 f"rows normalized by true class")
        path = figures_dir / f"lr_svm_best_{mode}_confusion.png"
        plot_confusion(pd.DataFrame(best["confusion_matrix"]).to_numpy(), title, path)
        print(f"{mode}: best by val macro F1 is {best['model']} -> {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Train LR / SVM on every input mode.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--figures-only", action="store_true", help="only redraw the figures")
    args = parser.parse_args()

    if not args.figures_only:
        start = time.time()
        for model in MODELS:
            for mode in MODES:
                print(f"\n{'=' * 70}\n{model} | mode: {mode}\n{'=' * 70}", flush=True)
                cmd = [sys.executable, str(TRAIN_SCRIPT), "--model", model, "--mode", mode]
                subprocess.run(cmd + (["--quick"] if args.quick else []), check=True)
        print(f"\nAll {len(MODELS) * len(MODES)} runs done in {(time.time() - start) / 60:.1f} min.")

    best_model_figures(args.quick)
    results_dir, _ = output_dirs(args.quick)
    if not args.quick:
        summary = pd.read_csv(results_dir / "summary.csv")
        print(summary[summary["model"].isin(list(MODELS))].to_string(index=False))


if __name__ == "__main__":
    main()
