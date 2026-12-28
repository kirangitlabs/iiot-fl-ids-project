# Leakfix Orchestrator Status (`branch: leakfix`)

Dataset: `data/processed_v2/edge_iiotset_processed_66f.parquet` (`1,945,449` rows × `66` features)
Artifacts: `outputs/artifacts_v2/` (0 single-column separators with symmetric ROC-AUC ≥ 0.95)

## Done
- **Preprocessing & artifacts v2:** `0`/`0.0` merged, `http.referer` and `http.request.version` excluded (`224ab07`).
- **Random Forest v2** (`79.61s`): acc `0.9805` | macro F1 `0.9311` | FAR `0.000032` | TPR `0.991957` | FNR `0.008043`.
- **Logistic Regression v2** (`1294.40s`, `n_iter_=[1008]`, `converged=True`): acc `0.4600` | macro F1 `0.3812` | FAR `0.611975` | TPR `0.997005` | FNR `0.002995`.
- **Centralized CNN-GRU v2** (`7380.76s`, 20 epochs, best Epoch 20 `val_loss=0.44698`): acc `0.8242` | macro F1 `0.5708` | FAR `0.135147` | TPR `0.985829` | FNR `0.014171`.
- **Federated CNN-GRU v2 — 10 rounds (`FAILED RUN`, kept unchanged under `outputs/results_v2/federated/`):** `3751.55s`, `val_acc=0.0852` through Round 10 | test acc `0.0857` | macro F1 `0.0142` | FAR `0.881125` | TPR `1.000000` | FNR `0.000000`.
- **Federated CNN-GRU v2 — 20 rounds (`FAILED RUN, stopped after round 10`, kept unchanged under `outputs/results_v2/federated_20r/`):** fresh model & optimizer per client per round; stopped after Round 10 (`val_acc=0.0852`, `val_loss=2.7197`).
- **Step 3 Stratified-Subset Ablations (`outputs/results_v2/step3_ablation/`, 10% train subset + full val set, NO test data):**
  - `baseline` (`balanced`, `lr=1e-3`, no momentum): best & final `val_acc=0.0852`, `val_macro_f1=0.0141` (`3718.5s`).
  - **`sqrt_cw_cap10` (`sqrt` class weights capped at `10`):** best & final Round 10 **`val_acc=0.9113`, `val_macro_f1=0.6313`** (`4306.9s`).
  - `lr_3e3` (`lr=3e-3`): best Round 9 `val_acc=0.2136`, `val_macro_f1=0.1793`; final `0.2292` / `0.1661` (`3697.6s`).
  - `server_momentum` (`beta=0.9`): best & final Round 10 `val_acc=0.1072`, `val_macro_f1=0.0878` (`3867.2s`).
- **Shared helper:** `compute_capped_sqrt_class_weights(..., cap=10.0)` added to `src/utils/splits.py`.
- **Full-data Federated CNN-GRU v2 (`sqrt` class weights capped at `10`, 4 IID clients, 20 rounds, 1 local epoch, fresh model/optimizer per client, `outputs/results_v2/federated_20r_sqrt/`):**
  - `8436.93s` total | **Best Round: 19** (`val_acc=0.9108`, `val_macro_f1=0.6328`)
  - **Test metrics (evaluated once on Round 19):** acc **`0.9108`** | macro F1 **`0.6343`** | FAR **`0.025664`** | TPR **`0.955590`** | FNR **`0.044410`**
- **Centralized CNN-GRU v2 (`sqrt` class weights capped at `10`, 20 epochs, `outputs/results_v2/centralized_sqrt/`):**
  - `7635.14s` total | **Best Epoch: 20** (`val_acc=0.9323`, `val_macro_f1=0.7426`)
  - **Test metrics (evaluated once on Epoch 20):** acc **`0.9321`** | macro F1 **`0.7433`** | FAR **`0.005748`** | TPR **`0.953309`** | FNR **`0.046691`**
- **Logistic Regression v2 class-weight comparison (`outputs/results_v2/logistic_regression_improved/`):**
  - Chosen by val macro F1: **`sqrt_cap10`** (`val_acc=0.8490`, `val_macro_f1=0.4770`, `val_FAR=0.050603`)
  - **Test metrics (evaluated once on `sqrt_cap10`):** acc **`0.8495`** | macro F1 **`0.4795`** | FAR **`0.050296`** | TPR **`0.749324`** | FNR **`0.250676`**
- **CNN-1D v2 (`sqrt` class weights capped at `10`, 20 epochs, `outputs/results_v2/cnn1d_sqrt/`):**
  - `1872.60s` total | **Best Epoch: 17** (`val_acc=0.6352`, `val_macro_f1=0.3334`)
  - **Test metrics (evaluated once on Epoch 17):** acc **`0.6371`** | macro F1 **`0.3350`** | FAR **`0.314649`** | TPR **`0.949169`** | FNR **`0.050831`**
- **GRU-only v2 (`sqrt` class weights capped at `10`, 20 epochs, `outputs/results_v2/gru_only_sqrt/`):**
  - `13279.32s` total | **Best Epoch: 20** (`val_acc=0.9159`, `val_macro_f1=0.6374`)
  - **Test metrics (evaluated once on Epoch 20):** acc **`0.9156`** | macro F1 **`0.6380`** | FAR **`0.016897`** | TPR **`0.953282`** | FNR **`0.046718`**

## Running
- None. Waiting for user approval before starting anything else or merging.

## Next
1. With user approval: run remaining v2 baselines (CNN-1D, GRU-only) and/or centralized CNN-GRU with `compute_capped_sqrt_class_weights`.
2. Run before/after verification for CI checks in `/tmp/iiot-ci-checks` (branch `ci-checks`).
3. Build 6-model comparison + graphs, update dashboard/SHAP/demo CSV, retake screenshots, update docs, run pytest & fresh-clone check, ask for merge approval.
