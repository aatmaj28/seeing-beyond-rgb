"""Reading, caching, and serving EuroSAT MS images to PyTorch models.

1. read_tif() reads one GeoTIFF into a (13, 64, 64) uint16 array.
2. build_cache() reads every image of a split once and stores it as
   data/processed/{split}_images.npy  (uint16, N x 13 x 64 x 64)
   data/processed/{split}_labels.npy  (int64, N)
3. EuroSATDataset memory-maps that cache (so RAM stays low), builds the
   channels for the chosen input mode, normalizes them with the training
   statistics, and optionally augments them.
4. get_dataloaders() returns ready-to-use train / val / test DataLoaders.
"""

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.constants import IMAGE_SIZE, MODE_CHANNELS, NUM_BANDS, SPLITS
from src.data.indices import build_channels
from src.data.normalize import apply_normalization, get_mean_std, load_stats
from src.data.splits import load_split
from src.utils import PROJECT_ROOT, get_path, load_config


# ---------------------------------------------------------------------------
# Reading and caching
# ---------------------------------------------------------------------------
def read_tif(path):
    """Read one EuroSAT MS GeoTIFF as a (13, 64, 64) uint16 array (bands first).

    The files store pixels as (height, width, bands); we move bands to the
    front to match the PyTorch (C, H, W) convention.
    """
    img = tifffile.imread(path)
    if img.shape == (IMAGE_SIZE, IMAGE_SIZE, NUM_BANDS):
        img = img.transpose(2, 0, 1)
    if img.shape != (NUM_BANDS, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected shape {img.shape} in {path}")
    return img.astype(np.uint16, copy=False)


def cache_paths(split, config=None):
    """Paths of the cached image and label arrays for one split."""
    config = config or load_config()
    processed = get_path(config, "processed_dir")
    return processed / f"{split}_images.npy", processed / f"{split}_labels.npy"


def cache_exists(config=None):
    """True if the image and label caches exist for all three splits."""
    return all(p.exists() for s in SPLITS for p in cache_paths(s, config))


def build_cache(split, config=None):
    """Read all GeoTIFFs of a split (in CSV order) into .npy files.

    Images are written straight into a memory-mapped .npy file, so the full
    split never has to fit in RAM.
    """
    config = config or load_config()
    df = load_split(split, config)
    images_path, labels_path = cache_paths(split, config)
    images_path.parent.mkdir(parents=True, exist_ok=True)

    images = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint16,
        shape=(len(df), NUM_BANDS, IMAGE_SIZE, IMAGE_SIZE),
    )
    for i, rel_path in enumerate(tqdm(df["filepath"], desc=f"caching {split}")):
        images[i] = read_tif(PROJECT_ROOT / rel_path)
    images.flush()
    del images

    np.save(labels_path, df["label"].to_numpy(dtype=np.int64))
    return images_path, labels_path


def load_arrays(split, config=None, mmap=True):
    """Load (images, labels) for a split. Images are memory-mapped by default."""
    images_path, labels_path = cache_paths(split, config)
    images = np.load(images_path, mmap_mode="r" if mmap else None)
    labels = np.load(labels_path)
    return images, labels


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
def augment_tensor(x):
    """Random horizontal flip, vertical flip, and 90-degree rotation of (C, H, W).

    Uses torch's RNG, which PyTorch seeds separately in every DataLoader
    worker, so workers do not repeat each other's augmentations.
    """
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x = torch.rot90(x, k, dims=[-2, -1])
    return x.contiguous()


# ---------------------------------------------------------------------------
# Dataset and loaders
# ---------------------------------------------------------------------------
class EuroSATDataset(Dataset):
    """EuroSAT MS split served in one of three input modes.

    Args:
        split: "train", "val" or "test".
        mode: "rgb" (3 channels), "all" (13 bands) or "rgb_idx" (RGB + NDVI, NDWI, NDBI).
        normalize: standardize each channel with the TRAIN mean/std from stats.json.
        augment: apply random flips / 90-degree rotations (use for training only).
        config: optional config dict (defaults to configs/default.yaml).

    Each item is (image, label): a float32 tensor of shape (C, 64, 64) and an int.
    """

    def __init__(self, split, mode, normalize=True, augment=False, config=None):
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")
        if mode not in MODE_CHANNELS:
            raise ValueError(f"Unknown mode '{mode}', expected one of {list(MODE_CHANNELS)}")
        config = config or load_config()

        self.split = split
        self.mode = mode
        self.channel_names = MODE_CHANNELS[mode]
        self.normalize = normalize
        self.augment = augment
        self.eps = config["indices"]["eps"]

        self.images_path, labels_path = cache_paths(split, config)
        self.labels = np.load(labels_path)
        self._images = None  # opened lazily (once per DataLoader worker)

        if normalize:
            self.mean, self.std = get_mean_std(self.channel_names, load_stats(config))

    @property
    def images(self):
        """Memory-mapped (N, 13, 64, 64) uint16 array, opened on first use."""
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        return self._images

    def __getstate__(self):
        # Do not pickle the memory map when DataLoader workers are spawned;
        # each worker re-opens the file instead.
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    @property
    def num_channels(self):
        return len(self.channel_names)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        bands = np.asarray(self.images[idx])                        # (13, 64, 64) uint16
        x = build_channels(bands, self.channel_names, self.eps)     # (C, 64, 64) float32
        if self.normalize:
            x = apply_normalization(x, self.mean, self.std)
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        if self.augment:
            x = augment_tensor(x)
        return x, int(self.labels[idx])


def get_dataloaders(mode, batch_size=None, augment_train=True, normalize=True,
                    num_workers=None, config=None):
    """Build train / val / test DataLoaders for an input mode.

    Only the training loader is shuffled and (optionally) augmented.
    batch_size and num_workers default to the values in the config.
    Returns (train_loader, val_loader, test_loader).
    """
    config = config or load_config()
    batch_size = batch_size or config["loader"]["batch_size"]
    num_workers = config["loader"]["num_workers"] if num_workers is None else num_workers

    # Seeded generator -> the same shuffling order on every run.
    generator = torch.Generator().manual_seed(config["seed"])
    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    loaders = []
    for split in SPLITS:
        is_train = split == "train"
        dataset = EuroSATDataset(split, mode, normalize=normalize,
                                 augment=is_train and augment_train, config=config)
        loaders.append(DataLoader(dataset, shuffle=is_train,
                                  generator=generator if is_train else None,
                                  **loader_args))
    return tuple(loaders)
