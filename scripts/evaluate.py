"""Evaluate a trained CNN checkpoint on the test split, without retraining.

    python scripts/evaluate.py --mode all          # downloads checkpoints/cnn_all.pt from the v1.0 release if missing
    python scripts/evaluate.py --all               # rgb, all and rgb_idx
    python scripts/evaluate.py --mode rgb --checkpoint path/to/cnn_rgb.pt --device cpu

The checkpoints are the seed 42 CNN runs (best epoch by validation macro F1), published as
assets of the GitHub release v1.0. Downloads are checked against the SHA-256 hashes below.
The script needs the prepared data (python scripts/prepare_data.py), evaluates the model on
the 4,050 test images, and compares accuracy, macro F1 and the confusion matrix with the
committed results in outputs/results/cnn_{mode}.json. Takes about a minute per mode.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cnn.model import SmallResNet  # noqa: E402
from models.cnn.train import accuracy, macro_f1, run_epoch  # noqa: E402
from src.constants import MODE_CHANNELS, MODES, NUM_CLASSES  # noqa: E402
from src.data.dataset import EuroSATDataset, cache_exists  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

RELEASE_URL = "https://github.com/aatmaj28/seeing-beyond-rgb/releases/download/v1.0/cnn_{mode}.pt"
SHA256 = {
    "rgb": "f797bafbedb196d830f8dd50dd137ee5d24d0208f0f1dbf0c2cd5a16caa41f7b",
    "all": "eb22885a2b09f194172d98b149d0c86dd1c4aaf18d9b94091544cbc7d4655996",
    "rgb_idx": "642641543b321cdc4010ecbc609d40721777944dcbaa91dfa802bb5f6d3fc19a",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_checkpoint(mode, path=None):
    """Return a local checkpoint path, downloading the release asset if needed."""
    if path is not None:
        return Path(path)
    path = ROOT / "checkpoints" / f"cnn_{mode}.pt"
    if path.exists() and sha256(path) == SHA256[mode]:
        return path
    url = RELEASE_URL.format(mode=mode)
    print(f"Downloading {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.part")
    urllib.request.urlretrieve(url, tmp)
    if sha256(tmp) != SHA256[mode]:
        tmp.unlink()
        raise RuntimeError(f"SHA-256 mismatch for the downloaded cnn_{mode}.pt")
    tmp.replace(path)
    return path


def device_from(name):
    return get_device() if name == "auto" else torch.device(name)


def evaluate(mode, checkpoint=None, device="auto", num_workers=None):
    """Test accuracy, macro F1 and confusion matrix of a checkpoint, compared with the committed run."""
    config = load_config()
    device = device_from(device)
    path = get_checkpoint(mode, checkpoint)
    state = torch.load(path, map_location=device, weights_only=True)
    if state["in_channels"] != len(MODE_CHANNELS[mode]):
        raise ValueError(f"{path.name} expects {state['in_channels']} channels, mode {mode} has "
                         f"{len(MODE_CHANNELS[mode])}")
    model = SmallResNet(state["in_channels"], num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(state["model_state"])

    num_workers = config["loader"]["num_workers"] if num_workers is None else num_workers
    loader = DataLoader(EuroSATDataset("test", mode, normalize=True, augment=False, config=config),
                        batch_size=256, shuffle=False, num_workers=num_workers)
    _, y_true, y_pred = run_epoch(model, loader, device, nn.CrossEntropyLoss())
    acc, f1 = accuracy(y_true, y_pred), macro_f1(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))

    committed = json.loads((ROOT / "outputs" / "results" / f"cnn_{mode}.json").read_text())
    same_cm = np.array_equal(cm, np.array(committed["confusion_matrix"]))
    print(f"{mode:8s} | device {device} | epoch {state['epoch']} | test accuracy {acc:.4f} "
          f"(committed {committed['test_accuracy']:.4f}) | macro F1 {f1:.4f} "
          f"(committed {committed['test_macro_f1']:.4f}) | confusion matrix identical: {same_cm}")
    return {"mode": mode, "test_accuracy": round(acc, 4), "test_macro_f1": round(f1, 4),
            "matches_committed": (round(acc, 4) == committed["test_accuracy"]
                                  and round(f1, 4) == committed["test_macro_f1"]),
            "confusion_matrix_identical": same_cm}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the seed 42 CNN checkpoints on the test split.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mode", choices=MODES)
    group.add_argument("--all", action="store_true", help="evaluate rgb, all and rgb_idx")
    parser.add_argument("--checkpoint", help="use this checkpoint file instead of the release asset")
    parser.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cpu, mps or cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    if not cache_exists():
        sys.exit("The data cache is missing: run python scripts/prepare_data.py first.")
    if args.all and args.checkpoint:
        sys.exit("--checkpoint works with --mode only.")

    results = [evaluate(m, args.checkpoint, args.device, args.num_workers)
               for m in (MODES if args.all else [args.mode])]
    if all(r["matches_committed"] for r in results):
        print("All results match the committed seed 42 numbers.")
    else:
        print("Some results differ from the committed numbers (see above). Small differences in the last "
              "decimal can come from different hardware.")


if __name__ == "__main__":
    main()
