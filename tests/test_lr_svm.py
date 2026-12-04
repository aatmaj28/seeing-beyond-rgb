"""Fast tests for logistic regression and the SVMs (synthetic data; no training on EuroSAT)."""

import numpy as np
import pytest

from models.lr_svm.train import MODELS, best_params, evaluate, fit_model, grid_search
from src.data.features import features_exist, load_features

N_FEATURES = {"rgb": 15, "all": 65, "rgb_idx": 30}


def _toy_data(n, n_features=15, seed=0):
    """Ten roughly separable classes, so every model has something to learn."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 10
    X = rng.normal(size=(n, n_features)) + y[:, None] * 0.5
    return X, y


def test_grid_sizes():
    assert [len(MODELS[m]["grid"]) for m in ("logreg", "linear_svm", "rbf_svm")] == [5, 4, 12]


@pytest.mark.parametrize("name", list(MODELS))
def test_training_runs_and_outputs_have_the_right_shape(name):
    X_tr, y_tr = _toy_data(300)
    X_va, y_va = _toy_data(100, seed=1)
    grid = MODELS[name]["grid"][:2]
    grid_df = grid_search(name, X_tr, y_tr, X_va, y_va, grid)
    assert len(grid_df) == 2
    assert {"val_macro_f1", "val_accuracy", "fit_seconds", "converged"} <= set(grid_df.columns)

    params = best_params(grid_df, name)
    assert params in grid
    model, seconds, converged = fit_model(name, params, X_tr, y_tr)
    result = evaluate(model, X_va, y_va)
    assert result["confusion_matrix"].shape == (10, 10)
    assert result["confusion_matrix"].sum() == len(y_va)
    assert result["per_class_f1"].shape == (10,)
    assert 0.0 <= result["macro_f1"] <= 1.0 and 0.0 <= result["accuracy"] <= 1.0


def test_best_params_breaks_ties_with_the_first_config():
    import pandas as pd
    grid_df = pd.DataFrame({"C": [0.01, 0.1, 1.0], "val_macro_f1": [0.5, 0.9, 0.9]})
    assert best_params(grid_df, "logreg") == {"C": 0.1}


@pytest.mark.skipif(not features_exist(), reason="feature files not built (run scripts/prepare_data.py)")
@pytest.mark.parametrize("mode", list(N_FEATURES))
def test_feature_counts(mode):
    X, y = load_features(mode, "val")
    assert X.shape == (4050, N_FEATURES[mode]) and y.shape == (4050,)
