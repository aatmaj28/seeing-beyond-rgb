"""Train logistic regression or an SVM on the handcrafted features of one input mode.

    python models/lr_svm/train.py --model logreg --mode rgb
    python models/lr_svm/train.py --model rbf_svm --mode all
    python models/lr_svm/train.py --model linear_svm --mode rgb_idx --quick   # small smoke test

Features: src.data.features.load_features, i.e. the mean, std, min, max and median
of every channel (rgb 15, all 65, rgb_idx 30 features).

Protocol:
  1. Fit a StandardScaler on the training features only and apply it to val and test.
  2. Grid search: fit every configuration on train and score macro F1 on val.
  3. Refit the best configuration (ties go to the earlier, more regularized one)
     on train and evaluate it on the test split exactly once.
All three models are deterministic given the data (seed 42 is passed where a
solver accepts one), so every configuration is run once.

Outputs for a full run:
    outputs/results/{model}_{mode}.json         best configuration and test metrics
    outputs/results/{model}_{mode}_grid.csv     val scores of every configuration
    outputs/results/summary.csv                 one row per (model, mode), shared by all models
A --quick run trains on a small subset with a two-configuration grid and writes
under outputs/quick/ instead, so it never overwrites real results.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC, LinearSVC  # noqa: E402

# Make the repository root importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.cnn.train import INK, INK_SECONDARY, SEQUENTIAL_BLUES, update_summary  # noqa: E402
from src.constants import CLASS_NAMES, MODES, NUM_CLASSES  # noqa: E402
from src.data.features import load_features  # noqa: E402
from src.utils import PROJECT_ROOT  # noqa: E402

SEED = 42
QUICK_TRAIN = 2000         # training images used by --quick
QUICK_CONFIGS = 2          # grid configurations tried by --quick

# Each model: a readable description, its hyperparameter grid (in order), and a constructor.
MODELS = {
    "logreg": {
        "description": "multinomial logistic regression, L2, lbfgs",
        "grid": [{"C": c} for c in (0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)],
        # l1_ratio=0 is pure L2 (the `penalty` argument is deprecated in scikit-learn 1.8+);
        # with lbfgs, multiclass problems use the multinomial loss.
        "build": lambda p: LogisticRegression(C=p["C"], l1_ratio=0.0, solver="lbfgs",
                                              max_iter=5000, random_state=SEED),
    },
    "linear_svm": {
        "description": "linear SVM (LinearSVC, squared hinge loss, one-vs-rest)",
        "grid": [{"C": c} for c in (0.01, 0.1, 1, 10, 100, 1000)],
        "build": lambda p: LinearSVC(C=p["C"], max_iter=10000, random_state=SEED),
    },
    "rbf_svm": {
        "description": "RBF-kernel SVM (SVC, one-vs-one)",
        "grid": [{"C": c, "gamma": g} for c in (0.1, 1, 10, 100, 1000, 10000) for g in ("scale", 0.01, 0.1)],
        "build": lambda p: SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], cache_size=1000),
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train LR / SVM on the handcrafted features.")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke test: {QUICK_TRAIN} training images, {QUICK_CONFIGS} configurations")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Data, fitting and evaluation
# ---------------------------------------------------------------------------
def load_scaled_features(mode, max_train=None):
    """Features for train/val/test, standardized with statistics of the training split only.

    Returns ((X_train, y_train), (X_val, y_val), (X_test, y_test)).
    """
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (load_features(mode, s) for s in ("train", "val", "test"))
    if max_train is not None and max_train < len(y_tr):
        idx = np.sort(np.random.default_rng(SEED).choice(len(y_tr), size=max_train, replace=False))
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    scaler = StandardScaler().fit(X_tr)
    return (scaler.transform(X_tr), y_tr), (scaler.transform(X_va), y_va), (scaler.transform(X_te), y_te)


def fit_model(name, params, X, y):
    """Fit one configuration. Returns (model, seconds, converged)."""
    model = MODELS[name]["build"](params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.time()
        model.fit(X, y)
        seconds = time.time() - start
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    if not converged:
        print(f"WARNING: {name} {params} did not converge; consider a larger max_iter", flush=True)
    return model, seconds, converged


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=range(NUM_CLASSES), zero_division=0))


def grid_search(name, X_tr, y_tr, X_va, y_va, grid=None):
    """Fit every configuration on train and score it on val. Returns a DataFrame, one row per config."""
    rows = []
    for params in grid if grid is not None else MODELS[name]["grid"]:
        model, seconds, converged = fit_model(name, params, X_tr, y_tr)
        pred = model.predict(X_va)
        rows.append({**params, "val_macro_f1": macro_f1(y_va, pred),
                     "val_accuracy": float((pred == y_va).mean()),
                     "fit_seconds": round(seconds, 3), "converged": converged})
        print(f"  {params}: val macro F1 {rows[-1]['val_macro_f1']:.4f} ({seconds:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def best_params(grid_df, name):
    """The configuration with the highest val macro F1; ties go to the earliest one in the grid."""
    keys = list(MODELS[name]["grid"][0])
    row = grid_df.loc[grid_df["val_macro_f1"].idxmax()]   # idxmax returns the first maximum
    return {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in keys}


def evaluate(model, X, y):
    """Accuracy, macro F1, per-class F1 and confusion matrix of a fitted model on (X, y)."""
    pred = model.predict(X)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1(y, pred),
        "per_class_f1": f1_score(y, pred, average=None, labels=range(NUM_CLASSES), zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(NUM_CLASSES)),
    }


def plot_confusion(cm, title, path):
    """Confusion matrix normalized by true class (each row sums to 1), in the CNN figures' style."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    image = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if norm[i, j] >= 0.005:  # label only non-empty cells
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if norm[i, j] > 0.5 else INK)
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=45, ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=9, color=INK)
    ax.set_xlabel("Predicted class", color=INK_SECONDARY)
    ax.set_ylabel("True class", color=INK_SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Share of true class", color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_json_atomic(path, data):
    """Write JSON to a temporary file, then rename it, so `path` is never half-written."""
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    np.random.seed(SEED)
    tag = f"{args.model}_{args.mode}"
    results_dir = PROJECT_ROOT / "outputs" / ("quick" if args.quick else "") / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = load_scaled_features(
        args.mode, max_train=QUICK_TRAIN if args.quick else None)
    grid = MODELS[args.model]["grid"][:QUICK_CONFIGS] if args.quick else MODELS[args.model]["grid"]
    print(f"Model: {args.model} | mode: {args.mode} | features: {X_tr.shape[1]} | "
          f"train {len(y_tr)}, val {len(y_va)}, test {len(y_te)} | {len(grid)} configurations"
          f"{' (quick)' if args.quick else ''}", flush=True)

    # Grid search on val.
    start = time.time()
    grid_df = grid_search(args.model, X_tr, y_tr, X_va, y_va, grid)
    grid_seconds = time.time() - start
    params = best_params(grid_df, args.model)
    best_row = grid_df.loc[grid_df["val_macro_f1"].idxmax()]

    # Refit the best configuration on train and evaluate on test, exactly once.
    model, train_seconds, converged = fit_model(args.model, params, X_tr, y_tr)
    test = evaluate(model, X_te, y_te)

    grid_df.to_csv(results_dir / f"{tag}_grid.csv", index=False)
    if not args.quick:
        update_summary(results_dir / "summary.csv", {
            "model": args.model, "mode": args.mode,
            "test_accuracy": round(test["accuracy"], 4), "test_macro_f1": round(test["macro_f1"], 4),
            "train_time_seconds": round(train_seconds, 1),
            "test_accuracy_std": None, "test_macro_f1_std": None, "n_seeds": 1,
        })
    result = {
        "model": args.model,
        "description": MODELS[args.model]["description"],
        "mode": args.mode,
        "features": "per-channel mean, std, min, max, median (src.data.features)",
        "n_features": int(X_tr.shape[1]),
        "n_train": int(len(y_tr)),
        "grid_size": len(grid),
        "best_params": params,
        # What gamma="scale" works out to: 1 / (n_features * variance of the scaled training data).
        "gamma_scale_value": (round(float(1.0 / (X_tr.shape[1] * X_tr.var())), 5)
                              if args.model == "rbf_svm" else None),
        "best_val_macro_f1": round(float(best_row["val_macro_f1"]), 4),
        "best_val_accuracy": round(float(best_row["val_accuracy"]), 4),
        "test_accuracy": round(test["accuracy"], 4),
        "test_macro_f1": round(test["macro_f1"], 4),
        "per_class_f1": {name: round(float(f), 4) for name, f in zip(CLASS_NAMES, test["per_class_f1"])},
        "confusion_matrix": test["confusion_matrix"].tolist(),
        "train_time_seconds": round(train_seconds, 2),
        "grid_time_seconds": round(grid_seconds, 1),
        "converged": converged,
        "all_grid_configs_converged": bool(grid_df["converged"].all()),
        "seed": SEED,
        "quick": args.quick,
    }
    write_json_atomic(results_dir / f"{tag}.json", result)   # written last: marks the run as finished

    print(f"Best {params} (val macro F1 {result['best_val_macro_f1']:.4f}) | TEST accuracy "
          f"{result['test_accuracy']:.4f}, macro F1 {result['test_macro_f1']:.4f} | "
          f"refit {train_seconds:.1f}s, grid {grid_seconds:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    main()
