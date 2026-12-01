# Models

Model code: one folder per model (logistic regression, SVM, MLP, CNN).

- [`cnn/`](cnn/README.md): small ResNet-style CNN on raw pixels (done)

Every model should read its data through the shared pipeline in `src/data/`:

- **LR / SVM:** `src.data.features.load_features(mode, split)`
- **MLP / CNN:** `src.data.dataset.get_dataloaders(mode, batch_size)`

Here `mode` is one of `"rgb"`, `"all"`, or `"rgb_idx"`. See the top-level README for examples.
