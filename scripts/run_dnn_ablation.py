"""Run the DNN seeds and the band ablations, one job after another (resumable).

    caffeinate -i python scripts/run_dnn_ablation.py   # run every job that is not done yet
    python scripts/run_dnn_ablation.py --status        # which jobs are done
    python scripts/run_dnn_ablation.py --aggregate     # rebuild tables and figures from what exists
    python scripts/run_dnn_ablation.py --quick         # smoke test of the DNN and CNN jobs (outputs/quick/)

Order:
  1. RBF SVM band ablation (models/ablation/svm_bands.py), a few minutes
  2. DNN on rgb, all, rgb_idx with seed 42, then seed 43, then seed 44 (models/dnn/train.py)
  3. CNN with one band group removed, 5 groups (models/ablation/cnn_groups.py)
A job is skipped when its result JSON exists. Every job writes that JSON only at the very
end, so a job that was cut off midway simply starts again from scratch. On macOS the script
also keeps the computer from idle-sleeping (closing the lid still sleeps it).
After the jobs (and with --aggregate) it runs models/dnn/aggregate.py and
models/ablation/aggregate.py, which work with whatever results exist.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.ablation import aggregate as ablation_aggregate  # noqa: E402
from models.ablation.bands import BAND_GROUPS  # noqa: E402
from models.ablation.cnn_groups import run_paths as cnn_run_paths  # noqa: E402
from models.dnn import aggregate as dnn_aggregate  # noqa: E402
from models.dnn.train import run_paths as dnn_run_paths  # noqa: E402
from scripts.run_cnn_seeds import keep_awake, verify_fixed_split  # noqa: E402
from src.utils import load_config  # noqa: E402

PY = sys.executable
SEEDS = (42, 43, 44)
DNN_MODES = ("rgb", "all", "rgb_idx")


def jobs(quick=False):
    """(name, command, result JSON) for every job, in run order."""
    out = []
    if not quick:   # the SVM ablation is already fast; --quick only smoke-tests the deep models
        out.append(("RBF SVM band ablation", [PY, str(ROOT / "models/ablation/svm_bands.py")],
                    ROOT / "outputs/results/ablation_svm.json"))
    for seed in SEEDS:
        for mode in DNN_MODES:
            cmd = [PY, str(ROOT / "models/dnn/train.py"), "--mode", mode, "--seed", str(seed)]
            out.append((f"DNN {mode} seed {seed}", cmd + (["--quick"] if quick else []),
                        dnn_run_paths(mode, seed, quick)[1]))
    for group in BAND_GROUPS:
        cmd = [PY, str(ROOT / "models/ablation/cnn_groups.py"), "--group", group]
        out.append((f"CNN without {group}", cmd + (["--quick"] if quick else []), cnn_run_paths(group, quick)[1]))
    return out


def is_done(path):
    try:
        json.loads(Path(path).read_text())
        return True
    except (OSError, ValueError):
        return False


def print_status(quick=False):
    for i, (name, _, path) in enumerate(jobs(quick), 1):
        print(f"  {i:2d}. {name:28s} {'done' if is_done(path) else 'to do'}")


def run_all(quick):
    verify_fixed_split(load_config())
    keep_awake()
    todo = jobs(quick)
    print("Jobs:")
    print_status(quick)
    start = time.time()
    for i, (name, cmd, path) in enumerate(todo, 1):
        if is_done(path):
            continue
        print(f"\n{'=' * 70}\n[{i}/{len(todo)}] {name} | started {datetime.now():%H:%M}\n{'=' * 70}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"[{i}/{len(todo)}] {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nAll {len(todo)} jobs done ({(time.time() - start) / 60:.1f} min this session).", flush=True)


def aggregate_all():
    print("\nDNN seeds:")
    dnn_aggregate.aggregate()
    print("\nBand ablation:")
    ablation_aggregate.aggregate()


def main():
    parser = argparse.ArgumentParser(description="DNN seeds and band ablations (resumable).")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.status:
        print_status(args.quick)
    elif args.aggregate:
        aggregate_all()
    else:
        run_all(args.quick)
        if not args.quick:
            aggregate_all()


if __name__ == "__main__":
    main()
