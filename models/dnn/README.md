# DNN (MLP)

A fully connected network on flattened raw pixels, trained with exactly the CNN's protocol so the two
can be compared fairly. Data comes from the shared pipeline (`src.data.dataset.get_dataloaders`).

## Model

| Part | Layers |
|------|--------|
| Input | the C x 64 x 64 patch, flattened to 4096 * C values |
| Hidden 1 | linear 512, batch norm, ReLU, dropout 0.3 |
| Hidden 2 | linear 256, batch norm, ReLU, dropout 0.3 |
| Output | linear 10 |

Parameters: 6,427,402 (`rgb`), 12,718,858 (`rgb_idx`), 27,398,922 (`all`); almost all are in the first
layer. Run `python -m models.dnn.model` to print them.

## Training

Same as the CNN: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 30 epochs, batch size 128, random
flips and 90-degree rotations, the checkpoint with the best val macro F1, and one test evaluation.
Seeds 42, 43 and 44 per mode; the seed changes only initialization, augmentation and batch order.

## How to run

```bash
caffeinate -i python scripts/run_dnn_ablation.py     # all DNN seeds and the band ablations (resumable)
python models/dnn/train.py --mode all --seed 42      # a single run (1 to 3 minutes)
python models/dnn/aggregate.py                       # mean +- std over the finished seeds
```

## Outputs

| File | Contents |
|------|----------|
| `outputs/results/dnn_{mode}_seed{seed}.json`, `_history.csv` | Per run: metrics, per-class F1, confusion matrix, settings; per-epoch history |
| `outputs/results/dnn_seeds_summary.csv` | Per mode: mean and std (ddof=1) of test accuracy and macro F1, per-seed values |
| `outputs/results/summary.csv` | `dnn` rows with the means, std and `n_seeds` = 3 |
| `outputs/figures/dnn_{rgb,all}_confusion.png` | Seed 42 test confusion matrices |

## Results

Test set (4,050 images), mean ± sample std over seeds 42, 43, 44.

| Mode | Test accuracy | Test macro F1 |
|------|---------------|---------------|
| `rgb` | 0.7166 ± 0.0011 | 0.7068 ± 0.0023 |
| `rgb_idx` | 0.8651 ± 0.0026 | 0.8606 ± 0.0029 |
| `all` | 0.9092 ± 0.0019 | 0.9053 ± 0.0016 |

The extra bands add about 20 points of macro F1, and `all` beats `rgb_idx` in every seed. The network
underfits (training accuracy at or below validation accuracy, validation loss lowest in the last three
epochs), and Highway is its hardest class in every run.
