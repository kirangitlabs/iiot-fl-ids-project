# Federated Intrusion Detection for Industrial IoT (CNN-GRU)

A **simulated** federated intrusion detection system for Industrial IoT network traffic. A
lightweight CNN-GRU classifier is trained two ways on the Edge-IIoTset dataset - once
centrally as a baseline, and once through a Flower + Ray federated simulation in which each
virtual client trains on its own IID shard - and both are scored on the same held-out test
set. SHAP attributions explain the model globally and per prediction, and a read-only
Streamlit dashboard exposes every artifact the pipeline produces, including live prediction
on a user-uploaded CSV.

This README documents the system **as implemented and executed**, verified against the
files in this repository. The frozen design specification is `project-docs/SDS.md`; where
the executed configuration differs from it, the executed values are stated here.

### Privacy scope (read this before quoting a privacy claim)

- This project demonstrates **simulated federated learning and a data-locality
  architecture**, not a deployed privacy system.
- The server-side simulation driver loads the **full processed dataset** before partitioning
  it into virtual client shards. The "clients" are Ray actors on one machine; raw rows are
  held by those actors rather than being sent over a network, but they are all present in
  the same process tree and on the same host.
- **Differential privacy, secure aggregation, and encrypted model updates are not
  implemented.** Model updates are exchanged in the clear inside the simulation.
- Therefore **no formal privacy guarantee is established** by the current implementation.
  The only defensible claim is architectural data locality within the simulation. See
  [Limitations](#limitations) for the full list.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Preprocessing | `src/preprocessing/` | Loads the raw CSV, drops identifier and leakage-prone columns, derives multi-class and binary labels, removes exact duplicate rows, splits train/test once (stratified), fits encoders and the scaler on the **training partition only**, then transforms the full dataset. |
| Partitioning | `src/partitioning/` | Shards the training split IID across virtual clients using a local `RandomState(seed)`. |
| Centralized baseline | `src/centralized/` | Trains the CNN-GRU on the full training split with balanced class weights, early stopping, and best-weight checkpointing. |
| Federated simulation | `src/federated/` | Runs Flower + FedProx over Ray (`federated.proximal_mu`, default `0.01`; `0.0` is exactly FedAvg). `SavingFedProx` captures the aggregated global parameters from the strategy, not from any single client. The saved model was trained with FedAvg, before FedProx. |
| Evaluation | `src/evaluation/` | Scores both models on the identical test set; writes the comparison table, confusion matrices, classification reports, convergence and training-curve plots, and a model-size table. |
| Explainability | `src/explainability/` | SHAP `GradientExplainer` over a persisted background sample; global summary and bar plots, plus a single-prediction entry point for the dashboard. |
| Inference | `src/inference/predict.py` | Read-only user-facing path: uploaded CSV → persisted artifacts → federated global model → class, confidence, Normal/Attack. Fits nothing and writes nothing. |
| Dashboard | `dashboard/app.py` | Five read-only tabs. Performs no training. |

### Leakage prevention

Two classes of leakage are handled explicitly, and both are covered by regression tests:

- **Fit-on-train-only.** Every encoder, the `MinMaxScaler`, and the label encoder are fit
  on the training partition and then applied to the test partition. The split is computed
  once and persisted as `train_indices.pkl` / `test_indices.pkl`.
- **Identifier and near-label columns are dropped** via `dataset.drop_columns`, including
  `frame.time` (a per-packet timestamp that is effectively a row ID, and correlates with
  the label because Edge-IIoTset was captured attack-by-attack), `tcp.srcport`,
  `http.request.uri.query`, host/IP columns, and raw payload columns. Exact duplicate rows
  are removed **before** the split, so byte-identical training rows cannot appear in test.

## Data and label space

| Property | Value |
|---|---|
| Dataset | Edge-IIoTset (user-supplied raw CSV) |
| Rows after de-duplication | 1,945,449 |
| Train / test split | 1,556,359 / 389,090 (80/20, stratified) |
| Model input features | 88 |
| Attack classes | 15 |
| Required raw upload columns | 48 |

The 15 classes, from `outputs/artifacts/class_mapping.json`: `Backdoor`, `DDoS_HTTP`,
`DDoS_ICMP`, `DDoS_TCP`, `DDoS_UDP`, `Fingerprinting`, `MITM`, `Normal`, `Password`,
`Port_Scanning`, `Ransomware`, `SQL_injection`, `Uploading`, `Vulnerability_scanner`,
`XSS`. `num_classes` is always derived from this file at runtime, never hardcoded.

## Model

One model definition (`src/models/cnn_gru.py`), used unchanged by both training paths:

```
Input(88, 1)
  -> Conv1D(64, kernel_size=3, padding="same", activation="relu")
  -> MaxPooling1D(pool_size=2)
  -> GRU(64, return_sequences=False)
  -> Dropout(0.3)
  -> Dense(128, activation="relu")
  -> Dense(15, activation="softmax")
```

Adam (`learning_rate=0.001`), `categorical_crossentropy`, **35,471 parameters** — small
enough for repeated federated parameter exchange.

**The input is a feature vector, not a time series.** One row of 88 tabular features is
reshaped to `(88, 1)`, so the Conv1D and GRU move along the *feature axis*. The GRU
aggregates dependencies between feature values within a single flow record; it does not
model packet order, flow order or any temporal sequence. `project-docs/SDS.md` (§3,
points 2-4) states the same constraint. Calling this a "temporal" or "sequence" model would
overstate what the code does.

## Executed configuration vs. config defaults

`configs/config.yaml` is the single source of truth; `src/utils/config_loader.py` resolves
a run profile from the `IIOT_MODE` environment variable and deep-merges an overlay.

### Config defaults (`configs/config.yaml`)

| Setting | Default in `configs/config.yaml` |
|---|---|
| `seed` | 42 |
| `dataset.test_size` | 0.2 |
| `dataset.drop_duplicates` | true |
| `training.centralized_epochs` | 10 (early stopping on `val_loss`, patience 3) |
| `training.batch_size` | 128 |
| `training.use_class_weights` | true |
| `federated.proximal_mu` | 0.01 (FedProx; `0.0` is exact FedAvg) |
| `federated.partition_strategy` | iid |
| `federated.client_val_split` | 0.2 |
| `explainability.background_size` / `sample_size` | 100 / 100 |

### What was actually run for the saved federated model

| Setting | Saved federated model |
|---|---|
| Strategy | **FedAvg** (`proximal_mu = 0.0`) |
| `federated.num_clients` | **2** |
| `federated.num_rounds` | **5** |
| `federated.local_epochs` | **1** |

The committed federated artifacts are from a **FedAvg, 2-client × 5-round × 1-local-epoch**
run, which is also what SDS Revision 2.2 specifies. **FedProx code exists** in
`src/federated/` (`SavingFedProx`), **but has no full training results** in
`outputs/results/`. An earlier 4-client × 15-round × 2-local-epoch draft exhausted memory
on the 16 GB Windows target (Ray's memory-mapped object store fails with
`ERROR_NO_SYSTEM_RESOURCES` around round 5). The reduction is documented in
`configs/config_laptop.yaml`, which also serialises clients to one concurrent Ray actor.
FedAvg is mathematically unaffected by serialising independent clients within a round.


## Results

Both models scored on the same 389,090-row held-out test set
(`outputs/results/comparison_table.csv`). The table below was regenerated on
**2026-10-28 at 23:01:13 IST** by `experiments/run_evaluation.py` (wall-clock
181.37 s including data loading and artifact writing). Accuracy, macro-F1,
weighted-F1, model sizes and training times reproduced the previous values
exactly; loss changed only in the eighth decimal (0.099496230 → 0.099496208
centralized, 0.229091093 → 0.229091138 federated), and the inference-timing
columns were re-measured.

| Metric | Centralized | Federated |
|---|---|---|
| Accuracy | 0.9564 | 0.8861 |
| Precision (macro) | 0.8358 | 0.5866 |
| Recall (macro) | 0.8333 | 0.6073 |
| F1 (macro) | 0.8075 | 0.5261 |
| F1 (weighted) | 0.9540 | 0.8829 |
| Loss | 0.0995 | 0.2291 |
| Training time (s) | 898.1 | 4757.6 |
| Latency (ms/sample) | 0.107 | 0.099 |
| Model size (MB) | 0.446 | 0.167 |

**Timing is not hardware-independent.** The latency figures are a single
`model.predict` pass over 389,090 samples on this project's CPU-only Windows
machine, measured on 2026-10-28. They include TensorFlow overhead and will
differ on other CPUs, GPUs, batch sizes, and library versions. The training
times are read from the persisted `*_training_time.txt` files and were not
re-measured by the evaluation run.

Federated accuracy across rounds (`outputs/results/federated_history.csv`): 0.720 → 0.720
→ 0.720 → 0.814 → 0.886. Round 3 shows a loss spike (1.34) before convergence resumes.
The `centralized_*` columns in that CSV are the **server-side evaluation of the federated
global model** on each round, not the centralized baseline; the column names are retained
from the server's evaluation hook and should not be read as centralized-training metrics.

**Training-log provenance.** The exact training log for the shipped
2-client × 5-round × 1-local-epoch federated model is **not available** in
`logs/`. The retained federated logs are from earlier 4-client × 15-round ×
2-local-epoch drafts and are not evidence for the shipped checkpoint. The
shipped model's provenance is the persisted artifacts
(`outputs/models/federated_global_model.h5`, `outputs/results/federated_history.csv`,
`outputs/results/federated_training_time.txt`) plus the evaluation reproduced
on 2026-10-28. No training log has been reconstructed or invented.

The saved federated model (FedAvg, 2 clients, 5 rounds) is **weaker than the centralized
baseline** across all overall metrics, scoring roughly 7 accuracy points lower
and dropping sharply on macro-F1 (0.8075 → 0.5261). The cause hasn't been isolated;
the short run (5 rounds, 1 local epoch) may contribute. From
`outputs/results/federated_classification_report.txt` (compared against
`outputs/results/centralized_classification_report.txt`), the classes with very low
federated recall are:

| Class | Federated recall | Centralized recall | Support |
|---|---|---|---|
| `SQL_injection` | 0.0000 | 0.9970 | 10,165 |
| `Password` | 0.0464 | 0.2547 | 9,987 |
| `XSS` | 0.0484 | 0.8756 | 3,014 |
| `DDoS_ICMP` | 0.3259 | 0.9940 | 13,588 |
| `Port_Scanning` | 0.3437 | 0.4981 | 3,995 |

This is an architectural data-locality observation, **not** a privacy guarantee.

### Full model comparison (`outputs/results/`, same 389,090 test rows)

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Recall | Loss | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** (100 trees) | 0.9887 | 0.9567 | 0.9887 | 0.9534 | 0.0692 | 27.52 |
| **Centralized CNN-GRU** | 0.9564 | 0.8075 | 0.9540 | 0.8333 | 0.0995 | 898.11 |
| **Logistic Regression** (`max_iter=1000`) | 0.9333 | 0.6879 | 0.9355 | 0.7260 | 0.1398 | 1237.11 |
| **FedAvg CNN-GRU (2c × 5r × 1e)** | 0.8861 | 0.5261 | 0.8829 | 0.6073 | 0.2291 | 4757.61 |
| **FedAvg CNN-GRU (4c × 10r × 1e)** | 0.8834 | 0.5172 | 0.8779 | 0.5842 | 0.2113 | 6101.13 |
| **GRU-only** (`23,119` params) | 0.7444 | 0.0776 | 0.7235 | 0.1333 | 0.7115 | 4049.96 |
| **CNN-1D** (`10,511` params) | 0.3906 | 0.2370 | 0.4800 | 0.3732 | 1.6046 | 470.97 |

Training times were recorded on different machines or runs and are not directly comparable.

Key observations:
- **Random Forest performed best** overall (`0.9887` accuracy, `0.9567` macro F1, `27.52s` train time).
- **GRU-only failed to learn** — it collapsed to predicting only `Normal` and `DDoS_HTTP` (`0.0000` recall on the other 13 classes).
- **CNN-1D underfit** — stopped after 5 epochs with best `val_loss=1.6056` and `0.3906` test accuracy.
- **Logistic Regression did not converge** at `max_iter=1000` (`lbfgs` hit the iteration limit).
- The **dashboard uses the 2-client model** (`outputs/models/federated_global_model_keras215_v2.h5`).
- The **4-client × 10-round FedAvg run did not improve overall accuracy (`0.8834` vs `0.8861`) or macro F1 (`0.5172` vs `0.5261`)** over the 2-client × 5-round run (`Ransomware` recall fell to `0.0000` and `DDoS_ICMP` to `0.0015`).
- **FedProx:** Code exists (`src/federated/`), with **no full training results** saved.

Detailed baseline outputs are stored in `outputs/results/baselines/`,
`outputs/results/baselines/dl/`, and `outputs/results/federated_4c_10r/`.

### Evaluation artifacts

Per-model confusion matrices (`centralized_confusion_matrix.png`,
`federated_confusion_matrix.png`), full per-class precision/recall/F1 classification
reports, `convergence_plot.png`, `centralized_training_curves.png`,
`class_distribution.png`, `comparison_table.csv`, and `model_size_comparison.csv` — all
under `outputs/results/`.

## Explainability

- **Global** — `experiments/run_explainability.py` builds a `GradientExplainer` from a
  100-row background sample drawn with a seeded `RandomState`, persists it to
  `outputs/artifacts/shap_background.npy`, and writes `shap_summary_plot.png` and
  `shap_bar_plot.png`.
- **Per prediction** — `explain_single_prediction` returns one SHAP array per class
  (15 arrays of shape `(1, 88)`). `get_top_feature_contributions` ranks features using the
  **predicted class's** signed row, not a mean across classes, so the sign of each
  contribution ("increases" / "decreases") stays meaningful.
- The dashboard never re-samples the background; it always loads the persisted
  `shap_background.npy`, so an explanation cannot drift from the run it describes.

## Dashboard

```bash
streamlit run dashboard/app.py
```

Five read-only tabs:

1. **Project Overview** — project statistics, class distribution, federated architecture
   diagram.
2. **Dataset & Model Explorer** — dataset preview, shape and class count, test-split
   sample selector, prediction with per-class probabilities.
3. **FL vs. Centralized** — comparison table, model-size table, convergence plot, both
   confusion matrices side by side.
4. **Explainability** — global SHAP summary plot plus per-sample top contributing
   features for a selected test row.
5. **Live Prediction** — upload and score your own CSV (below).

### Live Prediction workflow

`CSV upload → validation → preprocessing → prediction → confidence → Normal/Attack → CSV download`

- **Upload** — a raw Edge-IIoTset-format CSV. The expander lists the 48 required columns.
- **Validation** — a missing required column rejects the whole file with a message naming
  what is missing. A row with an unparseable numeric cell is dropped and reported by its
  1-based line number, so one bad line does not cost the rest of the upload. Extra columns
  (including `Attack_type` / `Attack_label` if left in) are ignored and reported.
- **Preprocessing** — the same persisted encoders, the same scaler, the same reshape used
  in training. Features are reindexed onto the persisted 88-column order before reaching
  the model, so the upload's own column order is irrelevant.
- **Prediction** — the federated global model
  (`federated_global_model_keras215_v2.h5`) produces per-row `predicted_class`,
  `confidence`, and `status` (`Normal` / `Attack`), plus an attack count and a predicted
  class distribution chart.
- **Download** — the full result table as CSV.

### Live SHAP

Below the results, select any predicted row to see its explanation: signed SHAP
contributions toward that row's predicted class, ranked by absolute magnitude, with a
downloadable CSV of the contributions. The explanation runs against the exact tensor the
model scored (`predict_dataframe(..., return_features=True)`), not a recomputed one.

### Demo CSV

`data/demo_mixed_classes.csv` is a separate, ready-to-upload demonstration file. It
contains **34 genuine rows drawn from the held-out test split**: 2 rows from each of the 15
classes, plus four additional rows (three Normal, one Vulnerability_scanner) chosen so that
every MQTT/HTTP categorical column retains at least one non-numeric string after the CSV
round-trip. It has the 48 required raw Edge-IIoTset columns plus `Attack_type`.

- `Attack_type` is the **dataset ground-truth label**, retained for evaluation. The
  inference path treats it as an extra column and ignores it, exactly as documented above.
- `data/demo_mixed_classes_predictions.csv` is the **actual model output** for those rows,
  with `Attack_type` (ground truth) beside `predicted_class`, `confidence` and `status`.
  It is a demonstration transcript, not a benchmark: the rows are class-balanced, so the
  match rate is not comparable to the 389,090-row test accuracy. The current transcript
  records 20 exact-class matches out of 34 rows (all five Normal rows are correct).
- No input value was fabricated. The rows were read from `data/raw/edge_iiotset.csv`,
  de-duplicated in the same order as the persisted preprocessing, and selected by their
  persisted `test_indices.pkl` positions. The CSV round-trip was verified to reproduce the
  processed feature vectors for every row.

Run it through the same inference entry point the dashboard uses:

```bash
python -c "import pandas as pd; from src.utils.config_loader import load_config; from src.inference.predict import load_inference_artifacts, load_inference_model, predict_dataframe; c=load_config('configs/config.yaml'); a=load_inference_artifacts(c); m=load_inference_model(c); d=pd.read_csv('data/demo_mixed_classes.csv'); r,_=predict_dataframe(d,m,a); print(r.to_string(index=False))"
```

Or open the dashboard's **Live Prediction** tab and upload
`data/demo_mixed_classes.csv`. Predictions are the model's output and are **not guaranteed**
to equal `Attack_type`; the model's federated macro-F1 is 0.53, so rare-class errors are
expected.

## Installation

Python 3.10.

The commands in this README assume the Python environment containing the
installed requirements is active. From this checkout on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux, use `source .venv/bin/activate`. If you prefer not to activate,
call the environment explicitly: `.venv\Scripts\python.exe` for Python commands
and `.venv\Scripts\streamlit.exe run dashboard/app.py` for the dashboard.

```bash
pip install -r requirements.txt
```

Pinned in `requirements.txt`: `tensorflow==2.15.1`, `flwr[simulation]==1.8.0`,
`ray==2.6.3`, `shap==0.44.1`, plus scikit-learn, pandas, numpy, **pyarrow**,
**h5py**, streamlit, matplotlib, pyyaml, pytest. `requirements_colab.txt` is
the Colab variant.

`pyarrow` is a required dependency, not an optional extra: the default
`paths.processed_data_file` is
`data/processed/edge_iiotset_processed.parquet`, and every reader
(`src/utils/dataio.py`, the dashboard, evaluation) goes through
`read_processed`. The installed environment uses pyarrow 25.0.0, which
`requirements.txt` pins exactly (`pyarrow==25.0.0`) so two installs months
apart resolve identically. `h5py` is declared explicitly because
`src/utils/model_io.py` imports it at module scope to inspect checkpoint
structure and plan the Keras-3 rebuild; it previously arrived only
transitively through TensorFlow.

One optional extra remains:

- **Architecture diagrams** — `*_architecture.png` export needs `pydot` and system
  Graphviz. Best-effort: the pipeline logs a warning and continues without them.

Place the raw dataset at `data/raw/edge_iiotset.csv` (filename from
`paths.raw_data_file`). It is user-supplied and never written by any script.

## Run order

From the project root. Each script seeds first, then writes one timestamped log to
`logs/`.

```bash
python experiments/run_preprocessing.py   # 1. encode, scale, split, persist artifacts
python experiments/run_centralized.py     # 2. centralized baseline
python experiments/run_federated.py       # 3. federated simulation (Flower + FedProx; --mu 0.0 = FedAvg)
python experiments/run_evaluation.py      # 4. compare both on the shared test set
python experiments/run_explainability.py  # 5. SHAP global explanations
streamlit run dashboard/app.py            # 6. dashboard (read-only)
```

Steps 2 and 3 each depend only on step 1, so their relative order does not matter. Step 4
needs both. Steps 4 and 5 must precede step 6 for every tab to render data.

Reduced-memory profile:

```bash
set IIOT_MODE=LAPTOP_MODE      # Windows cmd
python experiments/run_federated.py
```

`LAPTOP_MODE` overlays `configs/config_laptop.yaml`, changing only the federated settings,
`training.batch_size`, and Ray limits. Preprocessing, the architecture, and the evaluation
pipeline are identical across profiles.

## Models and artifacts

```
outputs/
├── artifacts/     scaler.pkl, label_encoder.pkl, categorical_encoder.pkl,
│                  train_indices.pkl, test_indices.pkl, feature_names.pkl,
│                  class_mapping.json, random_seed.txt, shap_background.npy
├── models/        centralized_best_model.h5, centralized_last_model.h5,
│                  federated_global_model.h5,
│                  federated_global_model_keras215_v2.h5,
│                  centralized_model_summary.txt, federated_model_summary.txt,
│                  centralized_architecture.png, federated_architecture.png
├── results/       comparison_table.csv, model_size_comparison.csv,
│                  centralized_history.csv, federated_history.csv,
│                  *_training_time.txt, *_confusion_matrix.png,
│                  *_classification_report.txt, convergence_plot.png,
│                  centralized_training_curves.png, class_distribution.png
└── shap_plots/    shap_summary_plot.png, shap_bar_plot.png
```

`federated_global_model_keras215_v2.h5` is the preferred checkpoint for the inference path
and dashboard; the filename is declared once, as `FEDERATED_GLOBAL_MODEL_FILENAME` in
`src/inference/predict.py`, so the two cannot drift onto different weights. If that file is
absent (for example after a fresh run that only produces the training output),
`resolve_federated_model_path` falls back to `federated_global_model.h5` rather than
failing. `federated_global_model.h5` is the original training output and is the checkpoint
`experiments/run_evaluation.py` scores. The two files were verified to produce identical
probabilities and identical argmax classes on a 200-row test subset (max absolute
probability difference 0.0) through the shared loader; the `_keras215_v2` file is the
compatibility serialization of the same trained weights.

**Trust boundary:** `load_saved_model` unpickles `scaler.pkl`,
`label_encoder.pkl`, `categorical_encoder.pkl`, and the split index pickles from
`outputs/artifacts/`, and Keras `load_model` may deserialize Lambda layers. Only
load checkpoints and artifacts produced by this project's own pipeline. Nothing in
the loader validates a checksum or sandbox, so treat a downloaded or shared
`outputs/` directory as untrusted code and run it in a disposable environment
first.

## Repository layout

```
iiot-fl-ids-project/
├── README.md, requirements.txt, requirements_colab.txt
├── configs/          config.yaml (FULL_EXPERIMENT), config_laptop.yaml (LAPTOP_MODE)
├── data/             raw/ (user-supplied), processed/ (generated)
├── logs/             one timestamped log per script run
├── outputs/          artifacts/, models/, results/, shap_plots/, runs/ (isolated run dirs), archive/ (baseline snapshot)
├── src/
│   ├── utils/        config_loader, logger, seed, dataio, model_io
│   ├── preprocessing/ load_dataset, encode_normalize
│   ├── partitioning/ partition_data (IID sharding)
│   ├── models/       cnn_gru (the only model builder)
│   ├── centralized/  train_baseline
│   ├── federated/    client_app, server_app (SavingFedProx)
│   ├── evaluation/   metrics, compare_fl_vs_centralized
│   ├── explainability/ shap_utils
│   └── inference/    predict (read-only user-facing path)
├── dashboard/app.py  5-tab read-only Streamlit app
├── experiments/      6 orchestration entry points (incl. run_federated_smoke)
├── tests/             9 pytest modules
└── project-docs/     SDS, AI Coding Contract, phase prompts, historical compliance audit
```

## Reproducibility

- `seed: 42` is applied by `src/utils/seed.py` to Python `random`, NumPy, TensorFlow, and
  `PYTHONHASHSEED` before any model is built, and recorded to
  `outputs/artifacts/random_seed.txt` on every run.
- The stratified train/test split is computed once and reused from the persisted index
  files unless `dataset.force_reprocess: true`.
- IID partitioning and SHAP background sampling each use a local `RandomState(seed)`, so
  their draws do not depend on how much other random work preceded them.
- `PYTHONHASHSEED` set at runtime only affects child processes; set it in the shell
  (`set PYTHONHASHSEED=42`) for strict hash determinism. No numerical result here depends
  on hash ordering.
- Determinism is scoped to a CPU-only target. TensorFlow op-level determinism is not
  enabled, so GPU runs may differ in low-order decimals.

## Tests

```bash
pytest tests/ -q
```

**244 passed, 7 skipped** (the 7 skipped tests require the raw dataset at
`data/raw/edge_iiotset.csv`). Modules: `test_config_loader.py`, `test_preprocessing.py`
(including train/test leakage regression tests), `test_partitioning.py`, `test_models.py`
(layer-by-layer architecture assertions), `test_model_io.py` (native and compatibility
checkpoint loading, tensor-by-tensor restoration, corrupt/missing/shape-mismatch errors),
`test_federated_loop.py` (a 2-client reduced-config simulation smoke test that never
touches the production config), `test_inference.py` (upload validation and prediction
contracts, including against the persisted artifacts), `test_live_prediction_shap.py`
(end-to-end explanation coverage across every class and feature), and
`test_dashboard_explainability.py` (the Explainability tab's test-row selection convention:
positions below and above the old 500-row cap, no clamping, and prediction/explanation
input identity).

`tests/test_metrics.py` and `tests/test_shap_utils.py` are named in SDS Section 24 but are
not present. Those modules are implemented and have produced all their artifacts, but they
carry no dedicated automated coverage beyond the SHAP paths exercised by
`test_live_prediction_shap.py`.

## Limitations

- **Reduced federated configuration.** The executed run is 2 clients × 5 rounds × 1 local
  epoch, driven by a 16 GB Windows memory ceiling rather than by a modelling choice. The
  federated numbers should be read as a lower bound: more clients, more rounds, and more
  local epochs would be expected to narrow the gap to the centralized baseline.
- **Rare-class performance.** Macro-F1 of 0.53 federated versus 0.81 centralized means
  minority attack classes are detected substantially less reliably under federation, even
  with balanced class weights.
- **Simulated federation, not real devices.** Flower's Ray simulation runs all clients as
  actors in one process tree on one machine. The "clients" are virtual shards, not
  industrial gateways or PLCs: there is no real network partition, no client dropout, no
  stragglers, no on-device memory limit, and no communication-cost measurement. The
  server-side simulation driver loads the full processed dataset into memory before
  partitioning it, so all rows exist on the same host.
- **IID partitioning only.** Shards are drawn IID. Real IIoT deployments are non-IID by
  nature, which is typically harder for FedAvg.
- **No formal privacy guarantee.** The only privacy-relevant property is architectural
  data locality inside the simulation: each client's shard is held by its Ray actor and
  raw rows are not shipped to the server. This is not a cryptographic or statistical
  guarantee. No differential privacy, secure aggregation, update encryption, or
  gradient-inversion defence is implemented. Model updates themselves are exchanged in
  the clear inside the simulation, the server driver holds the full dataset before
  partitioning, and no privacy budget is measured. Do not describe this implementation as
  differentially private, secure, or privacy-preserving in a formal sense.
- **Feature-axis pseudo-sequence, not temporal modelling.** The model input is a single
  88-feature row reshaped to `(88, 1)`. The Conv1D/GRU operate along the feature axis;
  there is no packet-order or time-window structure, so no temporal claim is supported.
- **Single dataset, single architecture.** Results are specific to Edge-IIoTset and to
  this one CNN-GRU; no cross-dataset or cross-architecture generalisation is claimed.
- **CPU-only determinism.** See Reproducibility above.
- **HTTP payload leakage in one-hot features.** `http.referer` and `http.request.version`
  were not included in `dataset.drop_columns`, so `outputs/artifacts/feature_names.pkl`
  contains 18 `http.referer_*` / `http.request.version_*` one-hot columns including literal
  exploit payload strings (e.g., Shellshock, XSS, RFI). A Random Forest leakage check
  (`outputs/results/leakage_check/`) dropping those 18 columns in memory (70 features kept)
  scored `0.9822` accuracy / `0.9362` macro F1 vs. `0.9887` accuracy / `0.9567` macro F1
  with all 88 features (largest recall drops: `DDoS_HTTP` `0.9507 → 0.8046`, `XSS`
  `0.8779 → 0.8039`, `SQL_injection` `0.8952 → 0.8576`). **Other models were not retested**
  without these columns.

## Documentation

| Document | Purpose |
|---|---|
| `project-docs/SDS.md` | Frozen software design specification (Revision 2.2) |
| `project-docs/AI_Coding_Contract.md` | Locked values and invariants |
| `project-docs/Phase_Implementation_Prompts.md` | Phase-by-phase implementation plan |
| `project-docs/COMPLIANCE_AUDIT.md` | Historical audit snapshot (2026-08-06), superseded by the latest implementation audit |
