"""Download and extract the EuroSAT multispectral (MS) dataset.

The primary source is the official Zenodo record linked from the EuroSAT
GitHub README. If that fails, we fall back to the same 13-band archive as
hosted by torchgeo (Hugging Face mirror). Either way we end up with one
folder per class containing 64 x 64 x 13 band GeoTIFFs.

Run directly:  python -m src.data.download
"""

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from src.constants import CLASS_NAMES, NUM_IMAGES
from src.utils import get_path, load_config


def find_image_root(raw_dir):
    """Return the folder that holds the 10 class sub-folders of .tif files.

    The two archives use different internal layouts
    (EuroSAT_MS/<Class>/... vs ds/images/.../tif/<Class>/...), so we search
    for the folder instead of hardcoding it. Returns None if not found.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return None
    for candidate in [raw_dir, *sorted(p for p in raw_dir.rglob("*") if p.is_dir())]:
        class_dirs = [candidate / name for name in CLASS_NAMES]
        if all(d.is_dir() and any(d.glob("*.tif")) for d in class_dirs):
            return candidate
    return None


def count_images(image_root):
    """Number of .tif files across the class folders."""
    return sum(len(list((Path(image_root) / c).glob("*.tif"))) for c in CLASS_NAMES)


def file_hash(path, algorithm="md5", chunk_size=1 << 20):
    """Compute the hex digest of a file without loading it all into memory."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, dest):
    """Stream a URL to `dest` with a progress bar (writes to .part first)."""
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "eurosat-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def _fetch_archive(url, dest, algorithm, expected):
    """Download `url` to `dest` (unless a valid copy exists) and verify its checksum."""
    if dest.exists() and file_hash(dest, algorithm) == expected:
        print(f"Found valid archive: {dest}")
        return dest
    print(f"Downloading {url}")
    download_file(url, dest)
    actual = file_hash(dest, algorithm)
    if actual != expected:
        dest.unlink()
        raise RuntimeError(f"{algorithm} mismatch for {dest.name}: got {actual}, expected {expected}")
    print(f"Checksum OK ({algorithm})")
    return dest


def download_eurosat(config=None):
    """Make sure the EuroSAT MS GeoTIFFs exist locally and return their root folder.

    Skips everything if the extracted class folders are already present.
    """
    config = config or load_config()
    raw_dir = get_path(config, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Skip if a complete copy (all 27,000 images) is already extracted.
    image_root = find_image_root(raw_dir)
    if image_root is not None and count_images(image_root) == NUM_IMAGES:
        print(f"EuroSAT MS already present at {image_root}, skipping download.")
        return image_root

    dl = config["download"]
    sources = [
        (dl["url"], dl["filename"], "md5", dl["md5"]),
        (dl["fallback_url"], dl["fallback_filename"], "sha256", dl["fallback_sha256"]),
    ]
    archive = None
    for url, filename, algorithm, expected in sources:
        try:
            archive = _fetch_archive(url, raw_dir / filename, algorithm, expected)
            break
        except Exception as err:  # network error, HTTP error, bad checksum, ...
            print(f"Download from {url} failed: {err}")
    if archive is None:
        raise RuntimeError(
            "Could not download EuroSAT MS from any source. Download EuroSAT_MS.zip "
            f"manually from {dl['url']} and place it in {raw_dir}."
        )

    print(f"Extracting {archive.name} (this takes a minute)...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)

    # Some archives ship macOS metadata folders; they are not needed.
    macos_dir = raw_dir / "__MACOSX"
    if macos_dir.exists():
        shutil.rmtree(macos_dir)

    image_root = find_image_root(raw_dir)
    if image_root is None:
        raise RuntimeError(f"Extracted {archive.name} but could not find the class folders.")
    n_found = count_images(image_root)
    if n_found != NUM_IMAGES:
        raise RuntimeError(f"Expected {NUM_IMAGES} images after extraction, found {n_found}.")
    print(f"EuroSAT MS ready at {image_root} ({n_found} images)")
    return image_root


if __name__ == "__main__":
    download_eurosat()
