# Band ablation

Which Sentinel-2 bands matter? Bands are removed from the `all` input and the drop in test macro F1 is
measured. Groups are defined by name in `bands.py` (positions always come from `BAND_NAMES`):
visible (B02, B03, B04), red edge (B05, B06, B07, B8A), NIR (B08), SWIR (B11, B12) and atmospheric
(B01, B09, B10).

| File | What it does |
|------|--------------|
| `svm_bands.py` | RBF SVM with the best `all` setting (C = 100, gamma = 0.01, fixed): drops each band (its 5 features) and each group; also refits the full model as a check. A few seconds per fit. |
| `cnn_groups.py` | Retrains the CNN with the seed 42 recipe on `all` minus one group (30 epochs, 30 to 45 minutes each). |
| `aggregate.py` | Builds `ablation_cnn.csv` and the bar chart `outputs/figures/ablation_drops.png`. |

The CNN result is compared with the saved seed 42 `all` run (`outputs/results/cnn_all.json`). Since the
CNN's seed-to-seed std on `all` is 0.14 points, single-seed differences below about 0.2 points are
within noise.

## How to run

```bash
caffeinate -i python scripts/run_dnn_ablation.py     # SVM ablation, DNN seeds, CNN groups (resumable)
python models/ablation/svm_bands.py                  # just the SVM ablation (under a minute)
python models/ablation/cnn_groups.py --group swir    # one CNN group run
python models/ablation/aggregate.py                  # tables and chart from what exists
```

## Outputs

| File | Contents |
|------|----------|
| `outputs/results/ablation_svm.json`, `.csv` | One row per removed band or group: features left, test accuracy, test macro F1, drop |
| `outputs/results/ablation_cnn_drop_{group}.json`, `_history.csv` | One CNN run per removed group |
| `outputs/results/ablation_cnn.csv` | Per group: test metrics and drop versus the seed 42 `all` run |
| `outputs/figures/ablation_drops.png` | Drop per band (RBF SVM) and per group (RBF SVM and CNN) |
