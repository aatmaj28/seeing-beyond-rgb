"""Fast tests for the CNN (no training, no data files needed)."""

import pytest
import torch

from models.cnn.model import SmallResNet, count_parameters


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

