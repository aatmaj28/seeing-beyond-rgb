"""Train and evaluate the CNN on all three input modes, one after another.

    python scripts/run_cnn_all.py                    # rgb, all, rgb_idx with the default settings
    python scripts/run_cnn_all.py --epochs 10        # options are passed on to models/cnn/train.py
    python scripts/run_cnn_all.py --quick            # smoke test of every mode

Each mode runs in its own process (models/cnn/train.py), so memory is freed
between runs. Results are collected in outputs/results/summary.csv.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import MODES  # noqa: E402

TRAIN_SCRIPT = ROOT / "models" / "cnn" / "train.py"


def main():
    parser = argparse.ArgumentParser(description="Train the CNN on every input mode.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    # Pass on only the options that were given; train.py supplies the defaults.
    passthrough = []
    for name in ("epochs", "lr", "batch_size", "seed", "num_workers"):
        value = getattr(args, name)
        if value is not None:
            passthrough += [f"--{name.replace('_', '-')}", str(value)]
    if args.quick:
        passthrough.append("--quick")

    start = time.time()
    for mode in args.modes:
        print(f"\n{'=' * 70}\nCNN | mode: {mode}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, str(TRAIN_SCRIPT), "--mode", mode, *passthrough], check=True)

    results_dir = ROOT / "outputs" / ("quick" if args.quick else "") / "results"
    print(f"\nAll modes done in {(time.time() - start) / 60:.1f} min. Summary:")
    print(pd.read_csv(results_dir / "summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
