"""Small shared helpers: config loading, path resolution, seeding, device choice."""

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# Repository root (the folder that contains src/, configs/, scripts/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path=None):
    """Load the YAML config (configs/default.yaml by default) as a dict."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as f:
        return yaml.safe_load(f)


def get_path(config, key):
    """Return an absolute Path for config["paths"][key].

    Paths in the config are relative to the repository root, so scripts work
    the same way no matter which folder they are launched from.
    """
    return PROJECT_ROOT / config["paths"][key]


def set_seed(seed=42):
    """Seed Python, NumPy, and PyTorch so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Pick the best available device: CUDA GPU, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
