"""Spectral indices (NDVI, NDWI, NDBI) and channel stacking for each input mode.

All functions accept raw band arrays shaped (..., 13, H, W), i.e. a single
image (13, H, W) or a batch (N, 13, H, W), in the band order defined by
src.constants.BAND_NAMES. Bands are always looked up by name.

    NDVI = (B08 - B04) / (B08 + B04)   vegetation  (NIR vs. red)
    NDWI = (B03 - B08) / (B03 + B08)   open water  (green vs. NIR, McFeeters)
    NDBI = (B11 - B08) / (B11 + B08)   built-up    (SWIR vs. NIR)
"""

import numpy as np

from src.constants import BAND_INDEX, INDEX_NAMES, MODE_CHANNELS

DEFAULT_EPS = 1e-6

# Which two bands make up each index: (a, b) -> (a - b) / (a + b)
INDEX_BANDS = {
    "NDVI": ("B08", "B04"),
    "NDWI": ("B03", "B08"),
    "NDBI": ("B11", "B08"),
}


def get_band(bands, name):
    """Select one band by name from a (..., 13, H, W) array, as float32."""
    return bands[..., BAND_INDEX[name], :, :].astype(np.float32)


def normalized_difference(a, b, eps=DEFAULT_EPS):
    """(a - b) / (a + b + eps), computed in float32.

    Inputs are cast to float first: subtracting raw uint16 arrays would wrap
    around instead of going negative.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return (a - b) / (a + b + eps)


def compute_index(bands, name, eps=DEFAULT_EPS):
    """Compute one index ("NDVI", "NDWI" or "NDBI"); output shape (..., H, W)."""
    a, b = INDEX_BANDS[name]
    return normalized_difference(get_band(bands, a), get_band(bands, b), eps)


def compute_ndvi(bands, eps=DEFAULT_EPS):
    """NDVI = (B08 - B04) / (B08 + B04). High for vegetation."""
    return compute_index(bands, "NDVI", eps)


def compute_ndwi(bands, eps=DEFAULT_EPS):
    """NDWI = (B03 - B08) / (B03 + B08). High for open water."""
    return compute_index(bands, "NDWI", eps)


def compute_ndbi(bands, eps=DEFAULT_EPS):
    """NDBI = (B11 - B08) / (B11 + B08). High for built-up areas."""
    return compute_index(bands, "NDBI", eps)


def build_channels(bands, channel_names, eps=DEFAULT_EPS):
    """Stack the requested channels (band names and/or index names) as float32.

    Example: build_channels(img, ["B04", "B03", "B02", "NDVI"]) -> (4, H, W).
    Band values are kept in their raw units; normalization happens later.
    """
    channels = []
    for name in channel_names:
        if name in BAND_INDEX:
            channels.append(get_band(bands, name))
        elif name in INDEX_NAMES:
            channels.append(compute_index(bands, name, eps))
        else:
            raise ValueError(f"Unknown channel name: {name}")
    return np.stack(channels, axis=-3)


def build_mode_channels(bands, mode, eps=DEFAULT_EPS):
    """Stack the channels for an input mode: "rgb" (3), "all" (13) or "rgb_idx" (6)."""
    if mode not in MODE_CHANNELS:
        raise ValueError(f"Unknown mode '{mode}', expected one of {list(MODE_CHANNELS)}")
    return build_channels(bands, MODE_CHANNELS[mode], eps)
