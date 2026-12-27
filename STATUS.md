# Leakfix Orchestrator Status (`branch: leakfix`)

Dataset: `data/processed_v2/edge_iiotset_processed_66f.parquet` (`1,945,449` rows × `66` features)
Artifacts: `outputs/artifacts_v2/` (0 single-column separators with symmetric ROC-AUC ≥ 0.95)

## Done
- **Preprocessing & artifacts v2:** `0`/`0.0` merged, `http.referer` and `http.request.version` excluded (`224ab07`).
- **Random Forest v2** (`79.61s`): acc `0.9805` | macro F1 `0.9311` | FAR `0.000032` | TPR `0.991957` | FNR `0.008043`.
- **Logistic Regression v2** (`1294.40s`, `n_iter_=[1008]`, `converged=True`): acc `0.4600` | macro F1 `0.3812` | FAR `0.611975` | TPR `0.997005` | FNR `0.002995`.
- **Centralized CNN-GRU v2** (`7380.76s`, 20 epochs, best Epoch 20 `val_loss=0.44698`): acc `0.8242` | macro F1 `0.5708` | FAR `0.135147` | TPR `0.985829` | FNR `0.014171`.
- **Federated CNN-GRU v2 — 10 rounds (`FAILED RUN`, kept unchanged under `outputs/results_v2/federated/`):** `3751.55s`, `val_acc=0.0852` through Round 10 | test acc `0.0857` | macro F1 `0.0142` | FAR `0.881125` | TPR `1.000000` | FNR `0.000000` (collapsed to predicting `MITM` and a fraction of `Normal`).

## Running
- **Federated CNN-GRU v2 — 20 rounds (FedAvg, `mu=0`, 4 IID clients, 20 rounds, 1 local epoch, sequential, freshly compiled model & optimizer per client per round):**
  - PID: `253949`
  - Script: `experiments/run_federated_20r_v2.py`
  - Log: `outputs/results_v2/federated_20r/run.log`
  - Round weights saved after every round under `outputs/results_v2/federated_20r/rounds/`.

## Next
1. Wait for Federated CNN-GRU v2 (20 rounds) to finish; record metrics & commit.
2. Run CNN-1D v2, then GRU-only v2 (one at a time).
3. Build 6-model v2 comparison table + graphs.
4. Point dashboard, SHAP, and demo CSV to v2 files.
5. Retake screenshots; update `README.md`, `AGENTS.md`, and docs.
6. Run `pytest tests/ -q` and fresh-clone dashboard verification, cancel cron trigger `25d1c0a8-c1a3-5b43-bbc9-defba394d75b`, ask for merge approval.
