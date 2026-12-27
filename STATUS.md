# Leakfix Orchestrator Status (`branch: leakfix`)

Dataset: `data/processed_v2/edge_iiotset_processed_66f.parquet` (`1,945,449` rows × `66` features)
Artifacts: `outputs/artifacts_v2/` (0 single-column separators with symmetric ROC-AUC ≥ 0.95)

## Done
- **Preprocessing & artifacts v2:** `0`/`0.0` merged, `http.referer` and `http.request.version` excluded (`224ab07`).
- **Random Forest v2** (`79.61s`): acc `0.9805` | macro F1 `0.9311` | FAR `0.000032` | TPR `0.991957` | FNR `0.008043`.
- **Logistic Regression v2** (`1294.40s`, `n_iter_=[1008]`, `converged=True`): acc `0.4600` | macro F1 `0.3812` | FAR `0.611975` | TPR `0.997005` | FNR `0.002995`.
- **Centralized CNN-GRU v2** (`7380.76s`, 20 epochs, best Epoch 20 `val_loss=0.44698`): acc `0.8242` | macro F1 `0.5708` | FAR `0.135147` | TPR `0.985829` | FNR `0.014171`.
- **Federated CNN-GRU v2 — 10 rounds (`FAILED RUN`, kept unchanged under `outputs/results_v2/federated/`):** `3751.55s`, `val_acc=0.0852` through Round 10 | test acc `0.0857` | macro F1 `0.0142` | FAR `0.881125` | TPR `1.000000` | FNR `0.000000` (collapsed to predicting `MITM` and a fraction of `Normal`).
- **Federated CNN-GRU v2 — 20 rounds (`FAILED RUN, stopped after round 10`, kept unchanged under `outputs/results_v2/federated_20r/`):** fresh model & optimizer per client per round; PID `253949` stopped after Round 10 with `val_acc=0.0852` (`val_loss=2.7197`) unchanged across Rounds 2–10. Round weights `round_01.h5`–`round_10.h5` preserved.

## Running
- None currently. Preparing **Step 3** stratified-subset FedAvg ablations (baseline → sqrt class weights capped at 10 → `lr=3e-3` → server momentum), judged strictly on validation macro F1.

## Next
1. Estimate runtime and run Step 3 ablations on a stratified subset + full validation set.
2. Report Step 3 validation macro F1 results and wait for approval before any full run.
3. Run remaining v2 baselines (CNN-1D, GRU-only), build 6-model comparison + graphs, update dashboard/SHAP/demo CSV, retake screenshots, update docs, run pytest & fresh-clone check, ask for merge approval.
