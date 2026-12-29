# SecureNet-IIoT — Federated Intrusion Detection for Industrial IoT 

A **simulated** federated intrusion detection system for Industrial IoT network traffic on the **Edge-IIoTset** dataset. This `leakfix` branch documents and ships the **v2 leak-fixed pipeline (66 features)**, replacing the earlier 88-feature results.

A lightweight CNN-GRU classifier is trained both centrally and via simulated federated averaging (`FedAvg`, 4 IID clients × 20 rounds × 1 local epoch) alongside four baselines (Random Forest, Logistic Regression, CNN-1D, GRU-only). All six v2 models are evaluated on the same 389,090 held-out test rows. A read-only Streamlit dashboard exposes the v2 comparison results, graphs, and live prediction on uploaded CSV files.

### Privacy scope

- This project demonstrates **simulated federated learning and a data-locality architecture**, not a deployed privacy-preserving system.
- The simulation runs on a single machine with virtual clients in sequence; raw client rows are held per shard rather than sent over a network, but all data resides on the same host.
- **Differential privacy, secure aggregation, and encrypted model updates are not implemented.**
- Therefore, **no formal privacy guarantee is established** by the current implementation.

---

## Data Leak Fix (v1 → v2)

Auditing the original 88-feature dataset exposed two sources of leakage that artificially inflated v1 metrics:

1. **`0` / `0.0` categorical split bug:** Mixed string/float formatting caused identical zero values in categorical columns to be encoded as separate categories. Fixed via `normalize_categorical_series` in `src/preprocessing/encode_normalize.py`.
2. **HTTP payload separator columns:** `http.referer` and `http.request.version` (18 one-hot columns) acted as strong single-column Normal/Attack separators and were excluded in `configs/config.yaml`.

The resulting v2 processed dataset (`data/processed_v2/edge_iiotset_processed_66f.parquet`) contains **1,945,449 rows × 66 features** (1,556,359 train / 389,090 test, 80/20 stratified split, 0 single-column Normal/Attack separators with symmetric ROC-AUC ≥ 0.95).

---

## Class Weighting (`sqrt` capped at 10)

Raw `sklearn` `balanced` class weights caused severe instability and collapse in federated CNN-GRU v2 training (for example, `MITM=362.47` vs `Normal=0.09`, a ~4,027× ratio).

To stabilize training across all neural models and Logistic Regression without ignoring minority attack classes, we introduced a shared helper `compute_capped_sqrt_class_weights(..., cap=10.0)` in `src/utils/splits.py`:

$$w_c = \min\!\left(\sqrt{\frac{N}{K \cdot n_c}},\ 10.0\right)$$

Both **Centralized CNN-GRU v2** and **Federated CNN-GRU v2** select their best epoch/round by **validation macro F1**, and evaluate on the held-out test set once.

---

## Data and Label Space (v2)

| Property | Value |
| --- | --- |
| Dataset | Edge-IIoTset (user-supplied raw CSV) |
| Rows after de-duplication | 1,945,449 |
| Train / test split | 1,556,359 / 389,090 (80/20, stratified) |
| Model input features (v2) | 66 |
| Attack classes | 15 |
| Required raw upload columns (v2) | 46 |

The 15 classes are: `Backdoor`, `DDoS_HTTP`, `DDoS_ICMP`, `DDoS_TCP`, `DDoS_UDP`, `Fingerprinting`, `MITM`, `Normal`, `Password`, `Port_Scanning`, `Ransomware`, `SQL_injection`, `Uploading`, `Vulnerability_scanner`, `XSS`.

---

## 6-Model v2 Comparison (66 Leak-Fixed Features)

All metrics are read directly from saved files under `outputs/results_v2/` (same **389,090** held-out test rows):

| Model | Method | Class Weights | Accuracy | Macro F1 | False Alarm Rate (FPR) | Detection Rate (TPR) | Missed Attack Rate (FNR) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest v2 | Tree ensemble (centralized) | `balanced` | 0.9805 | 0.9311 | 0.000032 | 0.991957 | 0.008043 |
| Logistic Regression v2 | Linear (centralized) | `sqrt_balanced_cap_10.0` | 0.8495 | 0.4795 | 0.050296 | 0.749324 | 0.250676 |
| CNN-1D v2 | Deep learning (centralized) | `sqrt_balanced_cap_10.0` | 0.6371 | 0.3350 | 0.314649 | 0.949169 | 0.050831 |
| GRU-only v2 | Deep learning (centralized) | `sqrt_balanced_cap_10.0` | 0.9156 | 0.6380 | 0.016897 | 0.953282 | 0.046718 |
| Centralized CNN-GRU v2 | Hybrid DL (centralized) | `sqrt_balanced_cap_10.0` | 0.9321 | 0.7433 | 0.005748 | 0.953309 | 0.046691 |
| Federated CNN-GRU v2 (FedAvg 4c×20r) | Hybrid DL (simulated FedAvg) | `sqrt_balanced_cap_10.0` | 0.9108 | 0.6343 | 0.025664 | 0.955590 | 0.044410 |

**Methodological notes:**
- **Random Forest v2** is a centralized tree ensemble trained with `balanced` class weights.
- **Centralized CNN-GRU v2** is trained centrally for 20 epochs with `sqrt_balanced_cap_10.0` class weights (best epoch selected by validation macro F1: Epoch 20).
- **Federated CNN-GRU v2** uses simulated sequential FedAvg (`mu=0.0`, 4 IID clients, 20 rounds, 1 local epoch, fresh model/optimizer per client per round) with `sqrt_balanced_cap_10.0` class weights (best round selected by validation macro F1: Round 19).
- **Logistic Regression v2**, **CNN-1D v2** (best Epoch 17), and **GRU-only v2** (best Epoch 20) all use `sqrt_balanced_cap_10.0` class weights.

### Comparison Graphs

![Accuracy and Macro F1 (v2)](outputs/results_v2/comparison/accuracy_and_macro_f1_v2.png)
![False Alarm Rate (v2)](outputs/results_v2/comparison/false_alarm_rate_v2.png)
![Per-Class Recall Heatmap (v2)](outputs/results_v2/comparison/per_class_recall_heatmap_v2.png)
![Federated Round Curve (v2)](outputs/results_v2/comparison/federated_round_curve_v2.png)

---

## Dashboard (Streamlit v2)

The dashboard (`dashboard/app.py`) uses **only v2 artifacts and results**:
- Default **Live Prediction** model: **Centralized CNN-GRU v2** (`outputs/results_v2/centralized_sqrt/centralized_cnn_gru_sqrt_best_v2.h5`).
- Selectable alternative: **Federated CNN-GRU v2 (FedAvg 4c×20r)** (`outputs/results_v2/federated_20r_sqrt/federated_cnn_gru_sqrt_best_v2.h5`).
- Sample CSV matching the 46 required v2 raw upload columns: `data/demo_mixed_classes_v2.csv`.

### Dashboard Screenshots

![Project Overview](docs/screenshots/01_project_overview.png)
![Dataset & Model Explorer](docs/screenshots/02_dataset_model_explorer.png)
![FL vs. Centralized](docs/screenshots/03_fl_vs_centralized.png)
![Live Prediction](docs/screenshots/04_live_prediction.png)
![Explainability](docs/screenshots/05_explainability.png)

---

## Setup and Run

### Linux / macOS
```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# Rebuild the 66-feature processed dataset and artifacts (if not already present locally):
.venv/bin/python experiments/build_leakfix_artifacts.py
.venv/bin/pytest tests/ -q
.venv/bin/streamlit run dashboard/app.py
```

### Windows PowerShell
```powershell
git clone https://github.com/kirangitlabs/iiot-fl-ids-project.git
cd iiot-fl-ids-project
git checkout final
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Rebuild the 66-feature processed dataset and artifacts (if not already present locally):
python experiments\build_leakfix_artifacts.py
streamlit run dashboard\app.py
```

---

## Limitations

1. **Simulated federated learning only:** No network transport, no real edge devices, no differential privacy, no secure aggregation, and no encrypted model updates.
2. **FedProx not evaluated at full scale:** `SavingFedProx` exists in `src/federated/`, but no full v2 FedProx training results are saved; the reported federated model is `FedAvg` (`mu=0.0`).
3. **Method & class-weight differences:** Random Forest v2 uses `balanced` weights on a tree ensemble, whereas CNN-GRU v2, GRU-only v2, CNN-1D v2, and Logistic Regression v2 use `sqrt_balanced_cap_10.0`.
4. **Centralized vs. Federated gap:** Federated CNN-GRU v2 trails Centralized CNN-GRU v2 in accuracy (`0.9108` vs `0.9321`) and macro F1 (`0.6343` vs `0.7433`), with higher false alarm rate (`0.025664` vs `0.005748`).
5. **Tabular input, not a time series:** Each row of 66 tabular features is reshaped to `(66, 1)`; Conv1D and GRU scan the *feature axis*, not packet arrival time.
6. **Weaker baselines:** CNN-1D v2 (`macro F1=0.3350`, `FAR=0.314649`) and Logistic Regression v2 (`macro F1=0.4795`) perform substantially worse than Random Forest v2 and CNN-GRU v2.
