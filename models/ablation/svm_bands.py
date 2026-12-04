"""RBF SVM band ablation on the handcrafted features of the `all` mode.

    python models/ablation/svm_bands.py

Uses the best RBF SVM configuration found on `all` (outputs/results/rbf_svm_all.json,
C = 100, gamma = 0.01, kept fixed), then drops one band at a time (13 runs) and one
band group at a time (5 runs). Dropping a band removes its five features (mean, std,
min, max, median); the remaining features are standardized on train only, as before.
The full 13-band model is refit as well, as a check that it reproduces the saved result.

Output (written at the end): outputs/results/ablation_svm.json and ablation_svm.csv,
with test accuracy, test macro F1 and the drop in macro F1 versus all 13 bands.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.ablation.bands import BAND_GROUPS, bands_without  # noqa: E402
from models.lr_svm.train import evaluate, write_json_atomic  # noqa: E402
from src.constants import BAND_NAMES  # noqa: E402
from src.data.features import feature_names, load_features  # noqa: E402
from src.utils import PROJECT_ROOT  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def feature_columns(bands):
    """Indices of the `all`-mode features that belong to the given bands (looked up by name)."""
    keep = set(bands)
    return [i for i, name in enumerate(feature_names("all")) if name.rsplit("_", 1)[0] in keep]


def fit_and_test(params, bands, data):
    """Fit the RBF SVM on the features of `bands` and evaluate it on val and test."""
    cols = feature_columns(bands)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data
    scaler = StandardScaler().fit(X_tr[:, cols])
    model = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], cache_size=1000)
    start = time.time()
    model.fit(scaler.transform(X_tr[:, cols]), y_tr)
    seconds = time.time() - start
    val = evaluate(model, scaler.transform(X_va[:, cols]), y_va)
    test = evaluate(model, scaler.transform(X_te[:, cols]), y_te)
    return {"n_features": len(cols), "val_macro_f1": round(val["macro_f1"], 4),
            "test_accuracy": round(test["accuracy"], 4), "test_macro_f1": round(test["macro_f1"], 4),
            "fit_seconds": round(seconds, 2)}


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    best = json.loads((RESULTS_DIR / "rbf_svm_all.json").read_text())
    params = best["best_params"]
    if not isinstance(params["gamma"], (int, float)):
        raise ValueError("expected a numeric gamma so it stays fixed when features are dropped")
    data = tuple(load_features("all", split) for split in ("train", "val", "test"))
    print(f"RBF SVM ablation on all | C={params['C']:g}, gamma={params['gamma']:g}", flush=True)

    rows = []
    full = fit_and_test(params, BAND_NAMES, data)
    rows.append({"kind": "none", "dropped": "none", "bands_dropped": "", **full})
    print(f"  all 13 bands: test macro F1 {full['test_macro_f1']:.4f} "
          f"(saved result {best['test_macro_f1']:.4f})", flush=True)
    jobs = [("band", band, [band]) for band in BAND_NAMES] + \
           [("group", group, bands) for group, bands in BAND_GROUPS.items()]
    for kind, name, dropped in jobs:
        res = fit_and_test(params, bands_without(dropped), data)
        rows.append({"kind": kind, "dropped": name, "bands_dropped": " ".join(dropped), **res})
        print(f"  without {name:12s}: test macro F1 {res['test_macro_f1']:.4f} "
              f"(drop {full['test_macro_f1'] - res['test_macro_f1']:+.4f})", flush=True)

    table = pd.DataFrame(rows)
    table["macro_f1_drop"] = (full["test_macro_f1"] - table["test_macro_f1"]).round(4)
    table.to_csv(RESULTS_DIR / "ablation_svm.csv", index=False)
    write_json_atomic(RESULTS_DIR / "ablation_svm.json", {
        "model": "rbf_svm", "mode": "all", "params": params,
        "full_test_macro_f1": full["test_macro_f1"], "saved_full_test_macro_f1": best["test_macro_f1"],
        "band_groups": BAND_GROUPS, "rows": table.to_dict(orient="records"),
    })
    print(f"Wrote {RESULTS_DIR.relative_to(PROJECT_ROOT)}/ablation_svm.json and ablation_svm.csv")


if __name__ == "__main__":
    main()
