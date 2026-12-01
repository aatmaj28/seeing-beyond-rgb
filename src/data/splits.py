"""Stratified train / val / test split of the EuroSAT MS images.

The split is made once (70/15/15, seed 42, stratified by class) and saved to
data/splits/{train,val,test}.csv so every teammate and every model uses
exactly the same images. Each CSV has the columns:
    filepath    path to the GeoTIFF, relative to the repository root
    label       integer class id (see src.constants.CLASS_NAMES)
    class_name  human-readable class name
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.constants import CLASS_NAMES, CLASS_TO_IDX, SPLITS
from src.utils import PROJECT_ROOT, get_path, load_config


def list_images(image_root):
    """List every GeoTIFF under `image_root` with its class label.

    Files are sorted so the listing (and therefore the split) is identical
    on every operating system.
    """
    rows = []
    for class_name in CLASS_NAMES:
        for path in sorted((Path(image_root) / class_name).glob("*.tif")):
            rows.append({
                "filepath": path.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "label": CLASS_TO_IDX[class_name],
                "class_name": class_name,
            })
    return pd.DataFrame(rows)


def make_splits(image_root, config=None):
    """Create the stratified train/val/test split and save it as CSV files.

    Two-step split: first train vs. the rest, then the rest is cut in half
    (val vs. test), both stratified by label with the same seed.
    Returns a dict {split_name: DataFrame}.
    """
    config = config or load_config()
    seed = config["seed"]
    ratios = config["split"]
    assert abs(ratios["train"] + ratios["val"] + ratios["test"] - 1.0) < 1e-6, "split ratios must sum to 1"

    df = list_images(image_root)
    train_df, rest_df = train_test_split(
        df, train_size=ratios["train"], stratify=df["label"], random_state=seed
    )
    val_share = ratios["val"] / (ratios["val"] + ratios["test"])
    val_df, test_df = train_test_split(
        rest_df, train_size=val_share, stratify=rest_df["label"], random_state=seed
    )

    splits_dir = get_path(config, "splits_dir")
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name, split_df in zip(SPLITS, [train_df, val_df, test_df]):
        # Sort for readability; row order here == row order in the .npy cache.
        split_df = split_df.sort_values(["label", "filepath"]).reset_index(drop=True)
        split_df.to_csv(splits_dir / f"{name}.csv", index=False)
        splits[name] = split_df
    return splits


def load_split(split, config=None):
    """Load one split CSV ("train", "val" or "test") as a DataFrame."""
    config = config or load_config()
    return pd.read_csv(get_path(config, "splits_dir") / f"{split}.csv")


def splits_exist(config=None):
    """True if all three split CSV files are already on disk."""
    config = config or load_config()
    splits_dir = get_path(config, "splits_dir")
    return all((splits_dir / f"{s}.csv").exists() for s in SPLITS)


def class_count_table(splits):
    """Per-class image counts for each split, as a DataFrame (classes x splits)."""
    table = pd.DataFrame({
        name: df["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
        for name, df in splits.items()
    })
    table.loc["TOTAL"] = table.sum()
    table["all"] = table.sum(axis=1)
    return table
