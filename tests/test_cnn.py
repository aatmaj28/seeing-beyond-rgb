"""Fast tests for the CNN (no training, no data files needed)."""

import pandas as pd
import pytest
import torch

from models.cnn.model import SmallResNet, count_parameters
from models.cnn.train import SUMMARY_COLUMNS, update_summary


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

