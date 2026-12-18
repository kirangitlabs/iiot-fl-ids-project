# IIoT Federated Intrusion Detection (CNN-GRU)

Federated intrusion detection for Industrial IoT traffic: four simulated plants train a shared CNN-GRU detector without ever pooling their raw packets, and SHAP explains what each trained model learned.

The project is a final-year engineering build. It covers the full path from raw Edge-IIoTset capture to a federated model that is measured against a centralized baseline, explained feature by feature, and inspected in a Streamlit dashboard.

## Why federated

Industrial networks hold traffic that plants will not ship to a central server: process topology, device names, protocol payloads. Centralized training means centralizing the data. This project keeps each plant's shard local, exchanges only model weights through Flower, and then proves the federated model stays close to the centralized baseline on the same held-out test set.

## What it does

| Stage | Module | Output |
|-------|--------|--------|
| Load and clean Edge-IIoTset | `src/preprocessing` | Processed parquet, encoders, scaler |
| Split data across clients | `src/partitioning` | Per-client shards (IID strategy) |
| Centralized baseline | `src/centralized` | Baseline model and metrics |
| Federated simulation | `src/federated` | Global model after N rounds |
| Compare both | `src/evaluation` | Accuracy, precision, recall, F1 per class |
| Explain predictions | `src/explainability` | SHAP values and plots |
| Inspect results | `dashboard` | Four-tab Streamlit app |

## Model

A 1D convolutional front end followed by a GRU, then dense layers with a softmax head over the attack classes:

- Conv1D (64 filters, kernel 3, `same` padding, ReLU)
- MaxPooling1D (pool 2)
- GRU (64 units, `return_sequences=False`)
- Dropout (0.3)
- Dense (128, ReLU) and softmax output
- Adam at 1e-3, categorical crossentropy, balanced class weights

Every layer size comes from `configs/config.yaml`, so the architecture can be changed without touching model code.

![CNN-GRU architecture generated from the built model](docs/model-architecture.png)

The diagram and the matching parameter summary in [docs/model-summary.txt](docs/model-summary.txt) were generated from a model actually built with `build_cnn_gru` against `configs/config.yaml` (example input width 46, 15 output classes, 35,471 parameters). They are build artifacts of the real model definition, not a training result.

## Federated setup

- 4 clients, 15 rounds, 2 local epochs per round
- FedAvg with a saving strategy: the server keeps the best global weights, not just the last ones
- Each client holds a local validation split (20% of its own shard), so the aggregated evaluation averages four genuinely different numbers instead of four copies of the same global score
- The server evaluates the global test set once per round, which keeps centralized and federated curves directly comparable

## Data handling

The Edge-IIoTset is heavily imbalanced: `Normal` has 1,615,643 rows against `Fingerprinting` at 1,001. Two consequences are handled explicitly.

Leakage removal. Identifier-like columns are dropped rather than encoded, because they memorise the capture session instead of the attack behaviour:

- `frame.time`, a per-packet timestamp with 1,765,009 distinct values over 1,775,360 training rows
- `tcp.srcport`, 61,975 ephemeral source ports
- `http.request.uri.query`, 5,526 raw query strings
- payload and long free-text columns such as `http.file_data`, `tcp.payload`, `mqtt.msg`

Duplicate removal. Byte-identical rows are dropped before the split; measured at roughly 13% of the raw data, they would otherwise copy training rows into the test set.

Balanced class weights keep rare attack classes trainable. Without them, a model that never predicts the rare classes still scores about 96% accuracy.

Categoricals with 20 or fewer distinct training values are one-hot encoded, higher-cardinality ones are frequency encoded, and the encoder and scaler are fitted on training data only. Two regression tests in the suite pin that behaviour.

## Technology stack

Python 3.10, TensorFlow 2.15.1, Flower 1.8 (Ray 2.6.3 simulation), scikit-learn, pandas, NumPy, SHAP 0.44, Streamlit, Matplotlib, PyYAML, Pytest.

## Repository layout

```text
src/
  preprocessing/   dataset loading, column drops, labels, encoding, scaling
  partitioning/    IID sharding for federation
  models/          CNN-GRU definition, summary and diagram helpers
  centralized/     centralized baseline training
  federated/       Flower client and server applications, FedAvg strategy
  evaluation/      metrics and centralized-vs-federated comparison
  explainability/  SHAP utilities
  utils/           config loading, data IO, logging, seeding
experiments/       runnable stage scripts
dashboard/         Streamlit app, four tabs, read-only over outputs
configs/           project configuration
tests/             Pytest suite
project-docs/      SDS, AI coding contract, compliance audit, phase plan
```

## Requirements

- Python 3.10
- Dependencies pinned in `requirements.txt` (TensorFlow 2.15.1, Flower 1.8.0, Ray 2.6.3, NumPy below 1.27)

`requirements_colab.txt` is an alternative Python 3.12 set for Google Colab. It does not replace `requirements.txt`.

## Setup

```bash
git clone https://github.com/kirangitlabs/iiot-fl-ids-project.git
cd iiot-fl-ids-project
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS and Linux:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

The pipeline expects the raw capture at the path set in `configs/config.yaml`:

```text
data/raw/edge_iiotset.csv
```

The dataset is not committed to this repository; download Edge-IIoTset and place the CSV there. Outputs are written under `outputs/` and logs under `logs/`.

## Run order

```bash
python experiments/run_preprocessing.py    # clean, encode, scale, split
python experiments/run_centralized.py      # centralized baseline
python experiments/run_federated.py        # federated simulation
python experiments/run_evaluation.py       # compare centralized vs federated
python experiments/run_explainability.py   # SHAP values and plots
streamlit run dashboard/app.py             # dashboard over outputs/
```

Each stage reads and writes files under `outputs/`, so stages can be re-run independently once their inputs exist. The dashboard only reads artifacts and never retrains anything.

## Five-model comparison (SecureNet-IIoT)

A second experiment compares six results on the same frozen split: CNN-GRU
federated (FedAvg, 2 clients, 5 rounds, 1 local epoch), CNN-GRU centralized,
MLP, 1D-CNN, LSTM and XGBoost. Every model uses the same training rows, the
same validation split, the same balanced class weights and the same test set.

```bash
python experiments/freeze_data.py                          # once: val split + class weights
python experiments/run_experiment.py --model mlp --seed 42 # also: cnn1d, lstm, xgboost, cnn_gru, cnn_gru_federated
python experiments/compare_models.py --seed 42             # table + fixed graphs -> outputs/comparison/
streamlit run dashboard/app.py                             # new tabs: Model comparison, Per-class view, Upload CSV
```

Each `run_experiment.py` run writes `config.json`, `history.csv`,
`predictions.csv`, `metrics.json` and the saved model to
`outputs/runs/<model>_seed<seed>_<timestamp>/`. Real training runs on Colab
GPU with `requirements_colab.txt`; `compare_models.py` and the dashboard run
locally on the saved run folders. Missing runs stay "not run". Settings live
under the `experiment:` block in `configs/config.yaml`.

## Testing

```bash
pip install -r requirements.txt
python -m pytest tests -v
```

Verified result on a clean install (Python 3.10, Windows, TensorFlow 2.15.1, Flower 1.8.0):

```text
123 passed in 49.69s
```

The suite runs on synthetic fixtures, so it needs no dataset and no GPU. A first run through the long workspace path failed to install TensorFlow because of the Windows path length limit; installing under a short path fixed it. The tests themselves are unchanged.

| Test module | Cases | What it covers |
|-------------|-------|----------------|
| `tests/test_config_loader.py` | 7 | Config loading, required keys, seed value, missing file and missing key errors with useful messages |
| `tests/test_preprocessing.py` | 50 | Loading, identifier column drops, label derivation, binary label consistency, feature type inference, train/test split determinism, one-hot shapes, leakage regressions |
| `tests/test_partitioning.py` | 22 | Shard count and sizes, coverage of every row, disjoint shards, index reset, no mutation of source data, determinism, argument validation |
| `tests/test_models.py` | 28 | Compilation (Adam, learning rate, loss, accuracy), layer sequence and configured sizes, output shapes, softmax row sums, validation of `num_classes`, summary and diagram helpers |
| `tests/test_federated_loop.py` | 16 | Weighted aggregation of fit and evaluation results, saving strategy configuration, captured global parameters, reduced-config smoke run of the Flower simulation |

The federated smoke test deliberately runs against a reduced config, and a separate test asserts that the production config is never used in tests.

## Documentation

- `project-docs/SDS.md`: software design specification, section-referenced throughout the code
- `project-docs/AI_Coding_Contract.md`: implementation contract
- `project-docs/COMPLIANCE_AUDIT.md`: compliance audit
- `project-docs/Phase_Implementation_Prompts.md`: phase plan

## Status and limits

The pipeline is implemented end to end for a simulated deployment. Not included: real device deployment, secure aggregation, differential privacy, or non-IID strategies beyond the IID partitioner. Results depend on the Edge-IIoTset download and are not committed.

## License

MIT. See [LICENSE](LICENSE).
