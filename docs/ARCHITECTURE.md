# Architecture — SecureNet-IIoT

A federated intrusion-detection system for the Edge-IIoTset dataset: one lightweight
CNN-GRU trained two ways — centrally, and through a Flower FedAvg simulation — then
compared on a single held-out test split, explained with SHAP, and served read-only in
a Streamlit dashboard.

Verified against the code on 2026-12-05. For defects see `docs/AUDIT.md`.

## 1. Layers

```
experiments/            orchestration only (5 thin scripts, no logic)
        │
        ├── src/preprocessing/    raw CSV ─► processed parquet + artifacts
        ├── src/partitioning/     train split ─► N disjoint client shards
        ├── src/models/           architecture (CNN-GRU), summaries, diagrams
        ├── src/centralized/      central training + checkpoints
        ├── src/federated/        Flower server strategy + virtual clients
        ├── src/evaluation/       metrics, plots, FL-vs-centralized comparison
        ├── src/explainability/   SHAP explanations
        ├── src/inference/        upload validation + live prediction
        └── src/utils/            config, seeding, logging, parquet I/O, checkpoint loading

dashboard/app.py        5 read-only tabs + live prediction + live SHAP
configs/config.yaml     single source of truth (config_laptop.yaml is an overlay)
```

## 2. Modules

| Module | Public surface | Responsibility |
|---|---|---|
| `src/utils/config_loader.py` | `load_config()` | Loads `configs/config.yaml`, applies the overlay when `run_mode: LAPTOP_MODE`, exports `run_mode` and `runtime_profile` into the returned dict. |
| `src/utils/seed.py` | `set_global_seed()` | Seeds `random`, NumPy, TensorFlow, `PYTHONHASHSEED`; writes `outputs/artifacts/random_seed.txt`. |
| `src/utils/logger.py` | `get_logger(name, logs_dir)` | One timestamped log file per run, INFO to console, DEBUG to file. Five fixed names: `preprocessing`, `centralized_training`, `federated_training`, `evaluation`, `explainability`. |
| `src/utils/dataio.py` | `read_processed()`, `write_processed()` | The only reader/writer of `data/processed/`; parquet via pyarrow with a CSV fallback by extension. |
| `src/utils/model_io.py` | `load_saved_model()`, `CheckpointLoadError` | Tries native Keras load; on a genuine Keras-3-vs-2.15 compatibility error, rebuilds the architecture from config and restores tensors by name/shape, then verifies shapes and parameter count. |
| `src/preprocessing/load_dataset.py` | `load_raw_dataset()`, `drop_identifier_columns()`, `create_labels()` | Reads the raw CSV; drops the configured identifier/leakage columns; `create_labels()` is the **sole** place that derives `label` + `binary_label` and removes `Attack_type`/`Attack_label` (with an agreement assertion). |
| `src/preprocessing/encode_normalize.py` | `infer_feature_column_types()`, `fit_categorical_encoder/transformer()`, `apply_categorical_transformer()`, `fit_scaler()`, `fit_label_encoder()`, `split_train_test()`, `prepare_model_features()`, `prepare_model_ready_data()`, `run_preprocessing_pipeline()` | The 11-step pipeline and the one tensor-preparation path used by training, evaluation, SHAP and inference. |
| `src/partitioning/partition_data.py` | `partition_iid()` | Seeded IID shard split of the **training** rows only. |
| `src/models/cnn_gru.py` | `build_cnn_gru()`, `get_model_summary_string()`, `plot_model` wrapper | `Input → Conv1D(64, k=3, same) → MaxPooling1D(2) → GRU(64) → Dropout(0.3) → Dense(128) → Dense(num_classes)`; Adam 1e-3; 35,471 params at 88×1 / 15 classes. |
| `src/centralized/train_baseline.py` | `train_centralized_model()` | Class-weighted training, `EarlyStopping` + `ModelCheckpoint` on `val_loss`, saves best/last checkpoints, history CSV, training time, summary. |
| `src/federated/server_app.py` | `SavingFedAvg`, `weighted_average_fit/eval()`, `build_ray_init_args()`, `build_client_resources()`, `subsample_for_server_eval()`, `make_server_side_evaluate_fn()`, `get_strategy()`, `run_federated_simulation()` | Loads the processed frame, partitions the train split, builds eval tensors, runs `flwr.simulation.start_simulation`, retains the aggregated parameters, writes the global checkpoint, per-round history and timings. |
| `src/federated/client_app.py` | `FLClient`, `client_fn()` | One virtual client: seeds, builds the local model, holds out a local validation slice (`client_val_split`), prepares tensors once per instance, computes local class weights, implements `fit()`/`evaluate()`. |
| `src/evaluation/metrics.py` | `compute_all_metrics()`, `generate_confusion_matrix()`, `generate_classification_report()`, `generate_training_curves_plot()`, `generate_class_distribution_plot()` | Every metric and plot in the project; `loss` is always supplied by the caller from `model.evaluate()`. |
| `src/evaluation/compare_fl_vs_centralized.py` | `run_evaluation_pipeline()` | Scores `centralized_best_model.h5` and `federated_global_model.h5` on the identical test split; writes the comparison table, model-size table, convergence plot, confusion matrices, classification reports. |
| `src/explainability/shap_utils.py` | `generate_shap_explanations()`, `explain_single_prediction()`, `get_top_feature_contributions()` | `GradientExplainer` against the persisted background; owns `shap_background.npy`, summary plot, bar plot; returns signed per-feature contributions for the predicted class. |
| `src/inference/predict.py` | `resolve_federated_model_path()`, `load_inference_model()`, `load_inference_artifacts()`, `get_expected_input_columns()`, `validate_uploaded_dataframe()`, `prepare_uploaded_features()`, `predict_dataframe()` | Validates an uploaded raw Edge-IIoTset frame, applies the persisted encoder/scaler (never re-fits), reshapes through `prepare_model_ready_data`, returns `predicted_class`, `confidence`, `status` plus a validation report. |

## 3. Data flow

```
data/raw/edge_iiotset.csv                      1.8+ GB, 40+ native columns
        │
        │  load_raw_dataset()  →  drop_identifier_columns()   (config dataset.drop_columns:
        │       host IPs, payloads, frame.time, tcp.srcport, http.request.uri.query, …)
        │  create_labels()                                    (label from Attack_type;
        │       binary_label derived from Attack_type and checked against Attack_label;
        │       both native label columns dropped)
        ▼
    labelled frame
        │
        │  drop_duplicates()          ◄── BEFORE the split, so no byte-identical
        │                                   train row can appear in test
        │  split_train_test()         ◄── stratified, seeded, computed once
        ▼
  train_indices / test_indices
        │
        │  infer_feature_column_types(df.loc[train])           TRAIN ONLY
        │  fit_categorical_encoder / fit_scaler / fit_label_encoder(df.loc[train])
        │  apply_categorical_transformer() + scaler.transform() to ALL rows
        ▼
data/processed/edge_iiotset_processed.parquet   1,945,449 × 89 (88 features + label)

outputs/artifacts/  train_indices.pkl 1,556,359 | test_indices.pkl 389,090 (0 overlap)
                    feature_names.pkl (88) | label_encoder.pkl | class_mapping.json (15)
                    categorical_encoder.pkl (6 one-hot sources → 46 columns, 0 frequency)
                    scaler.pkl (42 numeric columns) | random_seed.txt (42)
                    shap_background.npy (100, 88, 1)
```

Then two independent training branches read the same parquet and the same indices:

```
                       ┌───────────────────────────────┐
                       │  processed parquet + artifacts │
                       └───────────────┬───────────────┘
                                       │
             ┌─────────────────────────┴──────────────────────────┐
             ▼                                                    ▼
  CENTRALIZED                                            FEDERATED (Flower + Ray)
  df.loc[train_indices]                                  df.loc[train_indices]
  class weights from train labels                        partition_iid(seed) → 2 shards
  EarlyStopping on val_loss                              server holds df.loc[test_indices]
  ↓                                                      ↓
  centralized_best_model.h5                              for each round:
  centralized_last_model.h5                                client fit()  → weights + loss/acc
  centralized_history.csv                                  SavingFedAvg aggregates (example-weighted)
  centralized_training_time.txt                            client evaluate() on its LOCAL val slice
                                                           server evaluate_fn() on the global test split
                                                         ↓
                                                         federated_global_model.h5
                                                         federated_global_model_keras215_v2.h5
                                                         federated_history.csv
                                                         federated_training_time.txt
             │                                                    │
             └─────────────────────────┬──────────────────────────┘
                                       ▼
                        run_evaluation_pipeline()
                  both models on the SAME 389,090 test rows
                  ↓
        outputs/results/comparison_table.csv  model_size_comparison.csv
                       convergence_plot.png  *_confusion_matrix.png
                       *_classification_report.txt  centralized_training_curves.png
                                       │
                                       ▼
                        generate_shap_explanations(federated model)
                                       │
                     outputs/shap_plots/shap_summary_plot.png
                     outputs/shap_plots/shap_bar_plot.png
                     outputs/artifacts/shap_background.npy
                                       │
                                       ▼
                        dashboard/app.py  (Streamlit)
        Overview | Dataset & Model Explorer | Comparison | Explainability | Live Prediction
```

## 4. Federated round, precisely

1. `run_federated_simulation()` loads the parquet and the five artifacts, derives
   `num_classes = len(class_mapping)` (never hardcoded), and partitions **only**
   `df.loc[train_indices]` into `num_clients` IID shards. The test split is never sharded.
2. Server-side evaluation tensors are built once from the test split
   (`subsample_for_server_eval()` caps them in LAPTOP_MODE).
3. `get_strategy()` returns `SavingFedAvg` — a `flwr.server.strategy.FedAvg` subclass whose
   only addition is storing `aggregate_fit()`'s result so the final global weights can be
   saved after the simulation. Minimum-client thresholds are all pinned to `num_clients`.
4. Each round, Flower calls `client_fn(cid)` **per message** (fit and evaluate), so a fresh
   `FLClient` is constructed for each: seed, build model, local train/validation split,
   tensor preparation, local class weights.
5. `FLClient.fit()` runs `model.fit(..., class_weight=…)` for `local_epochs` and returns
   `parameters`, `num_examples`, `{"loss", "accuracy"}`. **There is no proximal term**
   (see `docs/AUDIT.md` H1).
6. `weighted_average_fit()` / `weighted_average_eval()` aggregate by example count;
   `make_server_side_evaluate_fn()` scores the global model on the test split once per round.
7. After the simulation, Ray is optionally shut down (LAPTOP_MODE), then the global model,
   architecture diagram, summary, `federated_history.csv` and timing file are written.

Per-round history columns are `round, aggregated_loss, aggregated_accuracy,
centralized_loss, centralized_accuracy`; the `centralized_*` pair is the **server's
evaluation of the federated global model**, not the centralized baseline.

## 5. Contracts that hold the design together

| Contract | Enforced by |
|---|---|
| Only `prepare_model_ready_data()` turns rows into `(N, F, 1)` tensors | all call sites import it from `encode_normalize` |
| Only `create_labels()` removes `Attack_type` / `Attack_label` | `load_dataset.py` docstring + single implementation |
| Only `compute_all_metrics()` computes metrics; `loss` always comes from `model.evaluate()` | `metrics.py` |
| `num_classes` is always `len(class_mapping)` | server, evaluation, dashboard |
| Fitted transforms see training rows only | split precedes type inference; encoders/scaler/label-encoder fit on `df.loc[train_indices]` |
| One loader for all checkpoints (`load_saved_model`) | dashboard, inference, evaluation all go through `model_io` |
| One seeded entry point (`set_global_seed`) | first executable statement in all five `experiments/run_*.py` |

## 6. Configuration surface (`configs/config.yaml`)

| Section | Keys that change behaviour |
|---|---|
| `seed` | 42, used by split, partitioning, model init, SHAP sampling |
| `dataset` | `target_column: Attack_type`, `raw_binary_column: Attack_label`, `normal_class_value: Normal`, `test_size: 0.2`, `drop_duplicates: true`, `categorical_column_rule: cardinality`, `low_cardinality_max: 20`, `high_cardinality_strategy: frequency`, `drop_columns` (13 columns), `force_reprocess: false` |
| `model` | `conv_filters: 64`, `conv_kernel_size: 3`, `conv_padding: same`, `pool_size: 2`, `gru_units: 64`, `dropout_rate: 0.3`, `dense_units: 128`, activations |
| `training` | `optimizer: adam` (documentation-only), `learning_rate: 0.001`, `loss`, `batch_size: 128`, `centralized_epochs: 10`, `validation_split: 0.2`, `early_stopping_patience: 3`, `early_stopping_monitor: val_loss`, `use_class_weights: true` |
| `federated` | `num_clients: 2`, `num_rounds: 5`, `local_epochs: 1`, `partition_strategy: iid`, the three minimum-client thresholds, `client_val_split: 0.2` |
| `explainability` | `method: GradientExplainer`, `sample_size: 100`, `background_size: 100` |
| `dashboard` | `title` |
| `paths` | `raw_data_dir`/`raw_data_file`, `processed_data_dir`/`processed_data_file`, `artifacts_dir`, `models_dir`, `results_dir`, `shap_plots_dir`, `logs_dir` — every path is built by joining these |
| `runtime_profile` | overlay-only: Ray caps, `server_eval_max_rows`, `release_memory_after_rounds`, `client_num_cpus` |

`configs/config_laptop.yaml` is an override applied when `run_mode` is `LAPTOP_MODE`
(smaller batch size, Ray CPU caps, one client actor at a time, server-eval subsample,
post-run Ray shutdown). It changes resource use, not mathematics.

## 7. Runtime footprint

| Artifact group | Size |
|---|---|
| `data/` (raw CSV + processed parquet + demo CSV) | 1,823.8 MB / 6 files |
| `outputs/` (models, artifacts, results, SHAP plots) | 17.6 MB / 68 files |
| `logs/` | 0.1 MB / 23 files |
| `.venv/` | 2,034.1 MB |

The dashboard loads the processed parquet, one model, and the persisted SHAP background —
it never trains and never re-samples a background set.
