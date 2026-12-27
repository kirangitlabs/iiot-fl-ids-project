# SecureNet-IIoT
Simulated federated learning intrusion detection for Industrial IoT using a lightweight CNN-GRU (raw data is not exchanged during training; preprocessing is centralized; no formal privacy mechanism).

## Stack
Python 3.10, TensorFlow 2.15.1, Flower 1.8.0 (`FedProx` via `flwr.server.strategy.FedProx`; `proximal_mu: 0.0` is exact FedAvg), Ray 2.6.3 (`setuptools<81`), Pandas, NumPy, Scikit-learn, SHAP, Streamlit 1.39.1, Pytest. Dataset: Edge-IIoTset.

## Setup and Verified Commands
```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest tests/ -q          # baseline: 244 passed, 7 skipped (raw dataset absent)
.venv/bin/streamlit run dashboard/app.py
```

## Current Status
- Default branch on GitHub: `final` (shipped models & full 7-model comparison).
- Active improvement branch: `improve` (demo reliability, cache bounds, doc & leakage reporting).
- Saved federated model used by dashboard/Live Prediction: **FedAvg, 2 clients × 5 rounds × 1 epoch** (`accuracy=0.8861`, `macro F1=0.5261`).
- Additional saved results on `outputs/results/`: Centralized CNN-GRU (`0.9564` / `0.8075`), Random Forest (`0.9887` / `0.9567`), Logistic Regression (`0.9333` / `0.6879`, did not converge at `max_iter=1000`), GRU-only (`0.7444` / `0.0776`, collapsed), CNN-1D (`0.3906` / `0.2370`, underfit), plus RF HTTP-payload leakage check (`0.9822` / `0.9362` without 18 `http.referer_*`/`http.request.version_*` columns). FedAvg 4c×10r (`0.8834` / `0.5172`) results are kept in `outputs/results/federated_4c_10r/` but not shown in the dashboard or comparison graphs.
- FedProx code exists (`src/federated/`) with no full training results saved.

## Safety Rules
- Never push to or merge into `final` without explicit approval.
- Do not train models unless explicitly asked.
- Do not change models, data splits, preprocessing behavior, metrics, or anything in `outputs/` without approval.
- Do not delete branches, tags, or tests, or close PRs/issues without approval.
- No new dependencies unless clearly justified.
- Never invent metrics or results. Report only what a command actually produced.
- Fit encoders, scalers, feature selection, and resampling on training data only.
- Fix random seeds and keep settings in `configs/config.yaml`.
