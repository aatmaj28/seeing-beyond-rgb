"""Band groups used in the ablations, defined by band name (positions come from BAND_NAMES)."""

from src.constants import BAND_NAMES

BAND_GROUPS = {
    "visible": ["B02", "B03", "B04"],
    "red_edge": ["B05", "B06", "B07", "B8A"],
    "nir": ["B08"],
    "swir": ["B11", "B12"],
    "atmospheric": ["B01", "B09", "B10"],
}
GROUP_LABELS = {"visible": "visible", "red_edge": "red edge", "nir": "NIR", "swir": "SWIR",
                "atmospheric": "atmospheric"}

# Every band belongs to exactly one group.
_grouped = [band for bands in BAND_GROUPS.values() for band in bands]
assert sorted(_grouped) == sorted(BAND_NAMES) and len(_grouped) == len(set(_grouped)), \
    "BAND_GROUPS must cover every band in BAND_NAMES exactly once"


def bands_without(dropped):
    """The bands of the `all` mode, in BAND_NAMES order, without the dropped ones."""
    dropped = set(dropped)
    unknown = dropped - set(BAND_NAMES)
    if unknown:
        raise ValueError(f"Unknown band(s): {sorted(unknown)}")
    return [band for band in BAND_NAMES if band not in dropped]
