"""Fast tests for the MLP and the band ablation helpers (no training on EuroSAT)."""

import pytest
import torch

from models.ablation.bands import BAND_GROUPS, bands_without
from models.ablation.svm_bands import feature_columns
from models.dnn.model import MLP, count_parameters
from src.constants import BAND_NAMES
from src.data.dataset import cache_exists


@pytest.mark.parametrize("in_channels", [3, 13, 6])   # rgb, all, rgb_idx
def test_mlp_forward_pass_shape(in_channels):
    model = MLP(in_channels).eval()
    with torch.no_grad():
        out = model(torch.randn(4, in_channels, 64, 64))
    assert out.shape == (4, 10) and torch.isfinite(out).all()


def test_mlp_parameter_count():
    # 4096*C*512 + 512 (first layer) + 2*512 (BN) + 512*256 + 256 + 2*256 + 256*10 + 10
    for c in (3, 13, 6):
        expected = 4096 * c * 512 + 512 + 1024 + 512 * 256 + 256 + 512 + 2560 + 10
        assert count_parameters(MLP(c)) == expected


def test_band_groups_cover_every_band_once():
    grouped = [b for bands in BAND_GROUPS.values() for b in bands]
    assert sorted(grouped) == sorted(BAND_NAMES) and len(grouped) == 13


def test_bands_without_keeps_band_order():
    kept = bands_without(BAND_GROUPS["swir"])
    assert kept == [b for b in BAND_NAMES if b not in ("B11", "B12")]
    with pytest.raises(ValueError):
        bands_without(["B99"])


def test_feature_columns_select_five_stats_per_band():
    assert len(feature_columns(BAND_NAMES)) == 65
    assert len(feature_columns(bands_without(["B8A"]))) == 60
    assert len(feature_columns(bands_without(BAND_GROUPS["red_edge"]))) == 45


@pytest.mark.skipif(not cache_exists(), reason="data cache not built (run scripts/prepare_data.py)")
def test_band_subset_dataset_serves_the_kept_bands():
    from models.ablation.cnn_groups import BandSubsetDataset
    bands = bands_without(BAND_GROUPS["atmospheric"])
    x, y = BandSubsetDataset("val", bands)[0]
    assert x.shape == (10, 64, 64) and 0 <= y < 10
