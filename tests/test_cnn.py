"""Fast tests for the CNN (no training, no data files needed)."""

import json

import pandas as pd
import pytest
import torch

from models.cnn.model import SmallResNet, count_parameters
from models.cnn.train import SUMMARY_COLUMNS, update_summary
from scripts.run_cnn_seeds import active_train_seconds, collect_runs, seeds_table


@pytest.mark.parametrize("in_channels", [3, 13, 6])   # rgb, all, rgb_idx
def test_forward_pass_shape(in_channels):
    model = SmallResNet(in_channels, num_classes=10).eval()
    with torch.no_grad():
        out = model(torch.randn(4, in_channels, 64, 64))
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


def test_parameter_count_in_range():
    assert 1_000_000 <= count_parameters(SmallResNet(13)) <= 3_000_000


def test_backward_pass_runs():
    model = SmallResNet(6)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(2, 6, 64, 64)), torch.tensor([0, 9]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_update_summary_inserts_and_replaces(tmp_path):
    path = tmp_path / "summary.csv"
    update_summary(path, {"model": "cnn", "mode": "rgb", "test_accuracy": 0.9,
                          "test_macro_f1": 0.89, "train_time_seconds": 10.0})
    update_summary(path, {"model": "svm", "mode": "rgb", "test_accuracy": 0.8,
                          "test_macro_f1": 0.79, "train_time_seconds": 5.0})
    update_summary(path, {"model": "cnn", "mode": "rgb", "test_accuracy": 0.95,
                          "test_macro_f1": 0.94, "train_time_seconds": 12.0})
    df = pd.read_csv(path)
    assert list(df.columns) == SUMMARY_COLUMNS
    assert len(df) == 2
    assert df.loc[df["model"] == "cnn", "test_accuracy"].item() == 0.95
    assert df.loc[df["model"] == "svm", "test_accuracy"].item() == 0.8
    assert df["n_seeds"].isna().all()   # seed columns stay empty unless given


def _write_run(folder, name, mode, seed, acc, f1):
    (folder / name).write_text(json.dumps({"mode": mode, "seed": seed, "test_accuracy": acc,
                                           "test_macro_f1": f1, "train_time_seconds": 100.0,
                                           "quick": False}))


def test_seed_aggregation(tmp_path):
    _write_run(tmp_path, "cnn_rgb.json", "rgb", 42, 0.90, 0.89)            # original seed 42 run
    _write_run(tmp_path, "cnn_rgb_seed43.json", "rgb", 43, 0.92, 0.91)
    _write_run(tmp_path, "cnn_rgb_idx_seed43.json", "rgb_idx", 43, 0.95, 0.94)
    (tmp_path / "cnn_seeds_summary.json").write_text("{}")                  # not a run, ignored

    runs = collect_runs(tmp_path)
    assert set(runs) == {("rgb", 42), ("rgb", 43), ("rgb_idx", 43)}
    table = seeds_table(runs).set_index("mode")
    assert table.loc["rgb", "n_seeds"] == 2
    assert table.loc["rgb", "test_accuracy_mean"] == pytest.approx(0.91)
    assert table.loc["rgb", "test_accuracy_std"] == pytest.approx(0.0141, abs=1e-4)   # ddof=1
    assert table.loc["rgb", "test_macro_f1_seed43"] == 0.91
    assert table.loc["rgb_idx", "n_seeds"] == 1
    assert pd.isna(table.loc["rgb_idx", "test_accuracy_std"])

    summary = tmp_path / "summary.csv"
    update_summary(summary, {"model": "svm", "mode": "rgb", "test_accuracy": 0.8,
                             "test_macro_f1": 0.79, "train_time_seconds": 5.0})
    update_summary(summary, {"model": "cnn", "mode": "rgb", "test_accuracy": 0.91, "test_macro_f1": 0.9,
                             "train_time_seconds": 100.0, "test_accuracy_std": 0.0141,
                             "test_macro_f1_std": 0.0141, "n_seeds": 2})
    df = pd.read_csv(summary).set_index("model")
    assert df.loc["cnn", "n_seeds"] == 2
    assert pd.isna(df.loc["svm", "n_seeds"]) and pd.isna(df.loc["svm", "test_accuracy_std"])


def test_training_time_leaves_out_pauses(tmp_path):
    history = tmp_path / "cnn_rgb_seed43_history.csv"
    pd.DataFrame({"epoch_seconds": [50.0, 52.0, 1000.0, 48.0]}).to_csv(history, index=False)
    result = {"train_time_seconds": 1155.0, "history_path": str(history)}
    assert active_train_seconds(result) == pytest.approx(1155.0 - (1000.0 - 51.0))   # paused epoch -> median
    assert active_train_seconds({"train_time_seconds": 99.0}) == 99.0                # no history: as recorded
