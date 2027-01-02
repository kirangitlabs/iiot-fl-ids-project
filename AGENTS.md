# SecureNet-IIoT
Simulated federated learning intrusion detection for Industrial IoT using a lightweight CNN-GRU (raw data is not exchanged during training; preprocessing is centralized; no formal privacy mechanism).

## Stack
Python 3.10, TensorFlow 2.15.1, Flower 1.8.0 (`FedProx` via `flwr.server.strategy.FedProx`; `proximal_mu: 0.0` is exact FedAvg), Ray 2.6.3 (`setuptools<81`), Pandas, NumPy, Scikit-learn, SHAP, Streamlit 1.39.1, Pytest. Dataset: Edge-IIoTset.

## Setup and Verified Commands
```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest tests/ -q          # baseline: 320 passed, 7 skipped (raw dataset absent)
.venv/bin/streamlit run dashboard/app.py
```

## Current Status
- Default branch on GitHub: `final`. Active branches: `upgrade` (latest working branch) and `refactor` (cleanup/perf branch from `upgrade`).
- Processed v2 dataset: `data/processed_v2/edge_iiotset_processed_66f.parquet` (`1,945,449` rows × `66` features; `1,556,359` train / `389,090` test).
- Saved federated model used by default in dashboard/Live Prediction: **FedAvg, 4 IID clients × 20 rounds × 1 local epoch** (`sqrt_balanced_cap_10.0`, best Round 19, `accuracy=0.9108`, `macro F1=0.6343`, `FAR=0.025664`, `TPR=0.955590`, `FNR=0.044410`).
- Additional saved v2 results under `outputs/results_v2/` (all evaluated on the same `389,090` test rows): Random Forest v2 (`0.9805` / `0.9311`), Logistic Regression v2 (`0.8495` / `0.4795`), CNN-1D v2 (`0.6371` / `0.3350`), GRU-only v2 (`0.9156` / `0.6380`), Centralized CNN-GRU v2 (`0.9321` / `0.7433`, selectable alternative in Live Prediction).
- FedProx code exists (`src/federated/`) with no full v2 training results saved.

## Safety Rules
- Never push to or merge into `final` without explicit approval.
- Do not train models unless explicitly asked.
- Do not change models, data splits, preprocessing behavior, metrics, or anything in `outputs/` without approval.
- Do not delete branches, tags, or tests, or close PRs/issues without approval.
- No new dependencies unless clearly justified.
- Never invent metrics or results. Report only what a command actually produced.
- Fit encoders, scalers, feature selection, and resampling on training data only.
- Fix random seeds and keep settings in `configs/config.yaml`.
