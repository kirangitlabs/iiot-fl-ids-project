# DL Baselines Results (`cnn1d` and `gru_only`)

Results copied from `outputs/runs/dl_baselines_20261227T040500Z/` (run on branch `final`, commit `eaf4bf9b54ad6eca0ea533677e9f85b476b1561d`). No model weights are committed.

- **Models:** `cnn1d` (`10,511` params) and `gru_only` (`23,119` params), trained centrally with `epochs=10`, early stopping `patience=3` on `val_loss`, `batch_size=128`, balanced class weights, and `seed=42`.
- **Dataset split:** `train_final_indices.pkl` (`1,245,087` rows), `validation_indices.pkl` (`311,272` rows), and `test_indices.pkl` (`389,090` rows), `88` features, `15` classes.
- **Outcome notes:**
  - **`gru_only` collapsed** and predicted only `Normal` and `DDoS_HTTP` (`1.0000` recall on those two classes and `0.0000` recall on the other 13 classes; accuracy `0.7444`, macro F1 `0.0776`, 5 epochs in `4049.96s`).
  - **`cnn1d` underfit** (stopped after 5 epochs, best `val_loss: 1.6056` at epoch 2; test accuracy `0.3906`, macro F1 `0.2370`, `470.97s`).

## Files
- `metrics.json`
- `cnn1d_metrics.json`
- `cnn1d_classification_report.txt`
- `cnn1d_confusion_matrix.png`
- `gru_only_metrics.json`
- `gru_only_classification_report.txt`
- `gru_only_confusion_matrix.png`
