"""Fast tests for the data pipeline.

    pytest -q

The first group of tests uses small synthetic arrays and always runs.
The second group needs the prepared data (python scripts/prepare_data.py)
and is skipped automatically if it is missing.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.constants import BAND_INDEX, BAND_NAMES, CLASS_NAMES, MODE_CHANNELS, MODES, NUM_CLASSES, SPLITS
from src.data.dataset import EuroSATDataset, augment_tensor, cache_exists, get_dataloaders
from src.data.features import channel_summary, feature_names, features_exist, load_features
from src.data.indices import build_mode_channels, compute_ndbi, compute_ndvi, compute_ndwi
from src.data.normalize import stats_path
from src.data.splits import load_split, splits_exist

EXPECTED_CHANNELS = {"rgb": 3, "all": 13, "rgb_idx": 6}
EXPECTED_FEATURES = {"rgb": 15, "all": 65, "rgb_idx": 30}


# ---------------------------------------------------------------------------
# Synthetic tests (no data needed)
# ---------------------------------------------------------------------------
def make_bands(**values):
    """A (13, 4, 4) uint16 image where the named bands have constant values."""
    bands = np.zeros((len(BAND_NAMES), 4, 4), dtype=np.uint16)
    for name, v in values.items():
        bands[BAND_INDEX[name]] = v
    return bands


def test_band_constants():
    assert len(BAND_NAMES) == 13 and len(set(BAND_NAMES)) == 13
    assert BAND_NAMES[BAND_INDEX["B8A"]] == "B8A"
    assert [len(MODE_CHANNELS[m]) for m in MODES] == [EXPECTED_CHANNELS[m] for m in MODES]
    assert len(CLASS_NAMES) == NUM_CLASSES == 10


def test_index_formulas():
    bands = make_bands(B04=1000, B08=3000, B03=500, B11=2000)
    assert np.allclose(compute_ndvi(bands), (3000 - 1000) / (3000 + 1000), atol=1e-6)
    assert np.allclose(compute_ndwi(bands), (500 - 3000) / (500 + 3000), atol=1e-6)
    assert np.allclose(compute_ndbi(bands), (2000 - 3000) / (2000 + 3000), atol=1e-6)


def test_indices_handle_zero_division():
    bands = make_bands()  # every band is 0
    for fn in (compute_ndvi, compute_ndwi, compute_ndbi):
        out = fn(bands)
        assert np.isfinite(out).all() and np.allclose(out, 0.0)


def test_build_mode_channels_shapes():
    batch = np.stack([make_bands(B04=10, B08=20)] * 2)  # (2, 13, 4, 4)
    for mode in MODES:
        out = build_mode_channels(batch, mode)
        assert out.shape == (2, EXPECTED_CHANNELS[mode], 4, 4)
        assert out.dtype == np.float32


def test_channel_summary_and_feature_names():
    x = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    out = channel_summary(x)
    assert out.shape == (2, 3, 5)
    assert np.isclose(out[0, 0, 0], x[0, 0].mean()) and np.isclose(out[0, 0, 3], x[0, 0].max())
    for mode in MODES:
        assert len(feature_names(mode)) == EXPECTED_FEATURES[mode]


def test_augment_keeps_shape_and_values():
    x = torch.arange(6 * 8 * 8, dtype=torch.float32).reshape(6, 8, 8)
    out = augment_tensor(x)
    assert out.shape == x.shape
    assert torch.equal(out.flatten().sort().values, x.flatten().sort().values)


# ---------------------------------------------------------------------------
# Tests on the prepared data
# ---------------------------------------------------------------------------
data_ready = pytest.mark.skipif(
    not (splits_exist() and cache_exists() and stats_path().exists() and features_exist()),
    reason="prepared data not found; run `python scripts/prepare_data.py` first",
)


@data_ready
def test_splits_do_not_overlap():
    splits = {s: load_split(s) for s in SPLITS}
    files = {s: set(df["filepath"]) for s, df in splits.items()}
    assert not files["train"] & files["val"]
    assert not files["train"] & files["test"]
    assert not files["val"] & files["test"]
    assert sum(len(f) for f in files.values()) == sum(len(df) for df in splits.values())


@data_ready
def test_splits_are_stratified():
    counts = pd.DataFrame({s: load_split(s)["label"].value_counts() for s in SPLITS})
    shares = counts.div(counts.sum(axis=1), axis=0)
    assert ((shares["train"] - 0.70).abs() < 0.01).all()
    assert ((shares["val"] - 0.15).abs() < 0.01).all()


@data_ready
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("split", SPLITS)
def test_dataset_items(mode, split):
    ds = EuroSATDataset(split, mode)
    rng = np.random.default_rng(0)
    for idx in rng.choice(len(ds), size=16, replace=False):
        x, y = ds[int(idx)]
        assert tuple(x.shape) == (EXPECTED_CHANNELS[mode], 64, 64)
        assert x.dtype == torch.float32
        assert torch.isfinite(x).all()
        assert isinstance(y, int) and 0 <= y < NUM_CLASSES


@data_ready
def test_all_labels_in_range():
    for split in SPLITS:
        labels = EuroSATDataset(split, "rgb").labels
        assert labels.min() >= 0 and labels.max() < NUM_CLASSES
        assert set(np.unique(labels)) == set(range(NUM_CLASSES))


@data_ready
@pytest.mark.parametrize("mode", MODES)
def test_dataloader_batch(mode):
    train_loader, val_loader, _ = get_dataloaders(mode, batch_size=8, num_workers=0)
    for loader in (train_loader, val_loader):
        x, y = next(iter(loader))
        assert x.shape == (8, EXPECTED_CHANNELS[mode], 64, 64)
        assert y.shape == (8,) and y.dtype == torch.int64
        assert torch.isfinite(x).all()


@data_ready
@pytest.mark.parametrize("mode", MODES)
def test_feature_dimensions(mode):
    for split in SPLITS:
        X, y = load_features(mode, split)
        assert X.shape == (len(load_split(split)), EXPECTED_FEATURES[mode])
        assert len(y) == len(X)
        assert np.isfinite(X).all()
