"""Project-wide constants: class names, Sentinel-2 band order, and input modes.

This is the ONLY place where band positions are defined. Every other module
looks bands up by name through BAND_INDEX, so the band order never gets
hardcoded anywhere else.
"""

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# Alphabetical order, matching the folder names inside the EuroSAT archive.
# The integer label of a class is its position in this list.
CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

# ---------------------------------------------------------------------------
# Sentinel-2 bands, in the order they are stored inside the EuroSAT MS GeoTIFFs
# ---------------------------------------------------------------------------
# NOTE: B8A is the LAST band (index 12), not between B08 and B09.
# Sources:
#   * torchgeo (torchgeo/datasets/eurosat.py, `all_band_names`) lists
#     B01..B12 followed by B8A.
#   * We confirmed it from the pixel values themselves (see
#     scripts/prepare_data.py, "band order check"):
#       - the three smoothest bands (60 m, upsampled) are at indices 0, 8, 9
#         -> B01, B09, B10; the four sharpest (10 m) are at 1, 2, 3, 7
#         -> B02, B03, B04, B08;
#       - index 9 has by far the lowest mean (~12), as expected for the
#         B10 cirrus band;
#       - index 12 correlates most with B07, as expected for B8A (narrow NIR).
BAND_NAMES = [
    "B01",  # coastal aerosol, 443 nm, 60 m
    "B02",  # blue,            490 nm, 10 m
    "B03",  # green,           560 nm, 10 m
    "B04",  # red,             665 nm, 10 m
    "B05",  # red edge 1,      705 nm, 20 m
    "B06",  # red edge 2,      740 nm, 20 m
    "B07",  # red edge 3,      783 nm, 20 m
    "B08",  # NIR,             842 nm, 10 m
    "B09",  # water vapour,    945 nm, 60 m
    "B10",  # SWIR cirrus,    1375 nm, 60 m
    "B11",  # SWIR 1,         1610 nm, 20 m
    "B12",  # SWIR 2,         2190 nm, 20 m
    "B8A",  # narrow NIR,      865 nm, 20 m
]
NUM_BANDS = len(BAND_NAMES)
BAND_INDEX = {name: i for i, name in enumerate(BAND_NAMES)}

# ---------------------------------------------------------------------------
# Spectral indices and input modes
# ---------------------------------------------------------------------------
RGB_BANDS = ["B04", "B03", "B02"]  # red, green, blue (display order)
INDEX_NAMES = ["NDVI", "NDWI", "NDBI"]

# Every channel that can appear in a model input: 13 bands + 3 indices.
ALL_CHANNEL_NAMES = BAND_NAMES + INDEX_NAMES

# Channels (in order) that each input mode feeds to a model.
MODE_CHANNELS = {
    "rgb": RGB_BANDS,                    # 3 channels
    "all": BAND_NAMES,                   # 13 channels
    "rgb_idx": RGB_BANDS + INDEX_NAMES,  # 6 channels
}
MODES = list(MODE_CHANNELS.keys())

# ---------------------------------------------------------------------------
# Images and handcrafted features
# ---------------------------------------------------------------------------
IMAGE_SIZE = 64          # every EuroSAT patch is 64 x 64 pixels
NUM_IMAGES = 27000       # total number of patches in EuroSAT MS
SPLITS = ["train", "val", "test"]

# Per-channel summary statistics used as handcrafted features.
FEATURE_STATS = ["mean", "std", "min", "max", "median"]
