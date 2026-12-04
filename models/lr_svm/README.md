# Logistic regression and SVMs

Classical baselines trained on the handcrafted features from the shared pipeline
(`src.data.features.load_features`): the mean, standard deviation, minimum, maximum and median of
every channel, so 15 features for `rgb`, 65 for `all` and 30 for `rgb_idx`. They use the same
train / val / test split as every other model.

## Files

| File | What it does |
|------|--------------|
| `train.py` | Trains one model on one input mode: grid search on val, refit of the best configuration, one test evaluation. |
| `../../scripts/run_lr_svm_all.py` | Runs all 3 models on all 3 modes (9 runs), then plots the best model's confusion matrix for `rgb` and `all`. |
| `../../tests/test_lr_svm.py` | Training runs on synthetic data and the outputs have the right shapes; feature counts per mode. |

## Models and grids

| `--model` | Model | Grid |
|-----------|-------|------|
| `logreg` | Multinomial logistic regression, L2 (lbfgs, max_iter 5000) | C in 0.01, 0.1, 1, 10, 100 |
| `linear_svm` | `LinearSVC` (squared hinge loss, one-vs-rest, max_iter 10000) | C in 0.01, 0.1, 1, 10 |
| `rbf_svm` | `SVC` with an RBF kernel (one-vs-one) | C in 0.1, 1, 10, 100 and gamma in "scale", 0.01, 0.1 |

With standardized features, gamma = "scale" works out to 1 / (number of features): 0.0667 for `rgb`,
0.0154 for `all` and 0.0333 for `rgb_idx`.

## Protocol

1. A `StandardScaler` is fitted on the training features only and applied to val and test.
2. Every configuration in the grid is fitted on train and scored by macro F1 on val
   (`outputs/results/{model}_{mode}_grid.csv`).
3. The configuration with the best val macro F1 is refitted on train and evaluated on the test split
   exactly once. Ties go to the earlier, more regularized configuration.

The three models are deterministic given the data (seed 42 is passed where a solver accepts one), so
each configuration is run once. A convergence warning is printed and recorded in the JSON if a fit
stops at max_iter; all fits in the current results converged.

## How to run

Run from the repository root, after `python scripts/prepare_data.py`:

```bash
python scripts/run_lr_svm_all.py                         # all 9 runs (about 2 minutes on a laptop)
python models/lr_svm/train.py --model rbf_svm --mode all # a single run
python models/lr_svm/train.py --model logreg --mode rgb --quick   # smoke test (outputs/quick/)
python scripts/run_lr_svm_all.py --figures-only          # redraw the figures from the saved results
pytest -q tests/test_lr_svm.py
```

## Outputs

| File | Contents |
|------|----------|
| `outputs/results/{model}_{mode}.json` | Model, mode, number of features, best hyperparameters, best val macro F1, test accuracy, test macro F1, per-class F1, confusion matrix, refit time, grid time, convergence |
| `outputs/results/{model}_{mode}_grid.csv` | Val macro F1, val accuracy, fit time and convergence of every configuration |
| `outputs/results/summary.csv` | One row per (model, mode), shared with the other models (`n_seeds` = 1) |
| `outputs/figures/lr_svm_best_{rgb,all}_confusion.png` | Test confusion matrix of the model with the best val macro F1 for that mode |

## Results

Test set (4,050 images), one run per configuration.

| Model | Mode | Best hyperparameters | Val macro F1 | Test accuracy | Test macro F1 |
|-------|------|----------------------|--------------|---------------|---------------|
| logreg | `rgb` | C = 10 | 0.7178 | 0.7311 | 0.7222 |
| logreg | `rgb_idx` | C = 100 | 0.8586 | 0.8773 | 0.8716 |
| logreg | `all` | C = 100 | 0.9125 | 0.9195 | 0.9159 |
| linear_svm | `rgb` | C = 10 | 0.6839 | 0.7057 | 0.6874 |
| linear_svm | `rgb_idx` | C = 10 | 0.8327 | 0.8551 | 0.8463 |
| linear_svm | `all` | C = 1 | 0.8857 | 0.8965 | 0.8888 |
| rbf_svm | `rgb` | C = 100, gamma = 0.1 | 0.8373 | 0.8528 | 0.8465 |
| rbf_svm | `rgb_idx` | C = 100, gamma = scale | 0.9194 | 0.9343 | 0.9310 |
| rbf_svm | `all` | C = 100, gamma = 0.01 | 0.9410 | 0.9521 | **0.9499** |

- The RBF SVM is the best of the three in every mode, and the extra bands help every model a lot:
  macro F1 rises by 10 to 20 points from `rgb` to `all`, and `rgb_idx` gets 77 to 82% of that gain.
- Highway has the lowest per-class F1 in all 9 runs. It is confused with River, Residential and
  PermanentCrop: per-channel statistics keep the spectra but drop the shape of a thin road.
- The best C is the largest value in the grid in 7 of the 9 runs (all three RBF runs), so slightly
  weaker regularization might help a little. The grid was fixed in advance and not extended.
