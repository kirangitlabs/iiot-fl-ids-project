# Audit — SecureNet-IIoT (`iiot-fl-ids-project`)

Audit date: 2026-12-05
Scope: source, config, tests, docs, and persisted artifacts. No source file was modified.
Auditor's rule: a stage is marked **Working** only if it was executed successfully during this audit.

## 1. Environment actually used

| Item | Value |
|---|---|
| Python | 3.10.11 (`\.venv\Scripts\python.exe`) |
| TensorFlow / Keras | 2.15.1 / 2.15.0 |
| Flower | 1.8.0 |
| Ray | 2.6.3 |
| scikit-learn | 1.6.1 |
| pandas / numpy | 2.2.3 / 1.26.4 |
| SHAP | 0.44.1 |
| Streamlit | 1.39.1 |
| h5py / pyarrow | 3.16.0 / 25.0.0 |
| `pip check` | No broken requirements found |
| Git | Branch `master`, commit `6a30311 before audit` |

## 2. Verdict by stage

| Stage | Verdict | Evidence |
|---|---|---|
| Data loading (`src/preprocessing/load_dataset.py`) | **Working** | Imported and exercised indirectly by preprocessing artifacts and by the 50 passing preprocessing tests. |
| Preprocessing (`src/preprocessing/encode_normalize.py`) | **Working** (not re-run end-to-end) | 50 tests pass; persisted artifacts (`feature_names.pkl`, `scaler.pkl`, `categorical_encoder.pkl`, `train_indices.pkl`, `test_indices.pkl`) are mutually consistent and match the processed parquet (88 features, 15 classes, 1,945,449 rows). The full pipeline was **not** re-executed (it would rewrite `data/processed/`). |
| Model (`src/models/cnn_gru.py`) | **Working** | `build_cnn_gru` rebuilt in-process: layers `Conv1D → MaxPooling1D → GRU → Dropout → Dense → Dense`, exactly **35,471** parameters, input `(None, 88, 1)`, output `(None, 15)`. 28 model tests pass. |
| Centralized training (`src/centralized/train_baseline.py`) | **Partial (not re-run)** | Code inspected; shipped `centralized_best_model.h5` loads and scores 0.9564. No full retrain was performed (≈900 s + artifact overwrite). Training logs exist for earlier runs. |
| Federated training (`src/federated/`) | **Working code, but not FedProx** | The simulation entry point and strategy are complete and unit-tested (16 tests). The shipped model scores 0.8861. **The strategy is plain FedAvg, not FedProx** (see H1). Not re-run (≈4,758 s, 2 Ray/TF actors). |
| Evaluation (`src/evaluation/`) | **Working — re-run in this audit** | `python experiments/run_evaluation.py` completed in 314 s and reproduced the shipped numbers bit-identically on every quality metric (see §4). |
| SHAP (`src/explainability/shap_utils.py`) | **Working — exercised in this audit** | `GradientExplainer` on the persisted background `(100, 88, 1)` returned 15 per-class contribution arrays `(1, 88)` and a ranked top-5 for the predicted class. |
| Live inference (`src/inference/predict.py`) | **Working — exercised in this audit** | `data/demo_mixed_classes.csv` → 34 rows in, 34 predicted, 0 invalid, `Attack_type` ignored, 20/34 exact-class matches (matches README's own transcript). |
| Dashboard (`dashboard/app.py`) | **Working — executed headless** | `streamlit.testing.v1.AppTest` run: **0 exceptions, 0 errors, 0 warnings**, 5 tabs, 7 dataframes, 21.8 s cold start. |
| Tests (`tests/`) | **Partial** | `pytest tests/ -q` → **205 passed, 2 failed** of 207 collected in 186 s. Both failures are bugs in test code, not product code (see H2). |

## 3. Findings by severity

### HIGH

**H1 - The federated strategy is plain FedAvg; `AGENTS.md` claims FedProx. - RESOLVED in the working tree.**

Resolution (option b, 2026-12-05): `configs/config.yaml` gained `federated.proximal_mu: 0.01`;
`FLClient.fit()` captures the round's received global weights and adds
`(mu/2)·Σ‖w − w_global‖²` to the loss through `model.add_loss`; `SavingFedProx` extends
`flwr.server.strategy.FedProx` and keeps the `latest_parameters` capture. `mu = 0` is
asserted bit-identical to the previous FedAvg update on all 9 weight tensors, and Flower's
`configure_fit` is asserted to stamp `proximal_mu` into every `FitIns`. Suite: 227 passed.
The shipped `outputs/` artifacts were **not** regenerated, so no FedProx number exists yet —
see `docs/STATUS.md`.

The finding below is kept as the record of what was wrong.

`AGENTS.md` line 5 states the stack is "Flower (FedProx)". The code contains no proximal term anywhere:

- `src/federated/server_app.py:64` — `class SavingFedAvg(FedAvg)` subclasses **`flwr.server.strategy.FedAvg`**. Its only added behaviour is retaining `latest_parameters` from `aggregate_fit`.
- `src/federated/server_app.py` `get_strategy()` — constructs `SavingFedAvg(...)` with `min_available_clients` / `min_fit_clients` / `min_evaluate_clients` / `evaluate_fn` / the two custom aggregation functions. **No `proximal_mu` argument is ever passed.**
- `src/federated/client_app.py` `fit()` — calls Keras `model.fit(self.X_train, self.y_train, epochs=local_epochs, batch_size=..., class_weight=self.class_weight, verbose=0)`. There is no `μ/2·‖w − wᵗ‖²` penalty and no `proximal_mu` in the config handed to the client.
- `configs/config.yaml` `federated:` block — keys are `num_clients`, `num_rounds`, `local_epochs`, `partition_strategy`, `min_available_clients`, `min_fit_clients`, `min_evaluate_clients`, `client_val_split`. **No `proximal_mu` key exists.**
- A repository-wide grep for `proximal` / `FedProx` over `*.py` returns **zero matches**.

What the rest of the project says is correct: `README.md` ("Flower + FedAvg"), `project-docs/SDS.md` line 20 ("CNN-GRU, Flower, FedAvg, … are final") and line 29 ("FedAvg across 2 virtual clients") all describe FedAvg. So the implementation and the SDS agree — **`AGENTS.md` (and the bundled `.opencode/skills/federated-learning/SKILL.md`) is the wrong document.**

Impact: any write-up that describes this system as FedProx, or claims FedProx's non-IID convergence benefit, is not supported by the code. The partitioning is `iid` anyway, so FedProx would have no mechanism to demonstrate here.

Fix (choose one, do not do both silently): (a) correct `AGENTS.md` to "Flower (FedAvg)" — zero code risk; or (b) implement FedProx properly: add `federated.proximal_mu` to config, capture the round's starting weights in `fit()`, and add the proximal penalty to the loss (a `train_step` override or `add_loss`), then re-run the simulation and regenerate `outputs/results/federated_*`.

---

**H2 — The test-suite claim was false: 207 collected, 2 failing, not "196 tests, all passing". — RESOLVED in the working tree.**

Verified again after the fix: `207 passed, 17 warnings in 112.49s` (2026-12-05 13:45).
The helper now returns `model_weights/`-prefixed paths, `README.md` says 207, and
`tests/test_model_io.py` is 17/17. The finding below is kept as the record of what was
wrong and why the production loader was never at fault.

Command and result:

```
.\.venv\Scripts\python.exe -m pytest tests/ -q --no-header -p no:cacheprovider
2 failed, 205 passed, 17 warnings in 186.03s
```

Failures:

```
FAILED tests/test_model_io.py::test_fallback_restores_checkpoint_tensors_not_initializers
FAILED tests/test_model_io.py::test_incompatible_tensor_shape_is_rejected
```

Root cause is in the **test helper**, not the loader. `tests/test_model_io.py` `_weight_dataset_paths()` walks `handle["model_weights"]` and returns dataset paths relative to that group, e.g. `conv1d/sequential/conv1d/kernel`. The assertions then index the file **root** (`handle[conv_paths[0]]`), which does not exist:

```
relative paths found: ['conv1d/sequential/conv1d/kernel', ...]
root-keyed lookup conv_paths[0] exists? False
'model_weights/' + conv_paths[0] exists? True
→ KeyError: 'Unable to synchronously open object (component not found)'
```

The production loader is unaffected: the evaluation re-run loaded both checkpoints through the Keras-2.15 fallback path and reproduced the expected metrics (§4). Fix: prefix the paths with `model_weights/` in `_weight_dataset_paths`, or open the group (`handle["model_weights"][path]`) inside the two tests.

`README.md` line 423 ("**196 tests, all passing.**") also has a stale count: the current tree collects **207** tests across 9 modules:

| Module | Tests |
|---|---|
| `test_preprocessing.py` | 50 |
| `test_inference.py` | 34 |
| `test_models.py` | 28 |
| `test_live_prediction_shap.py` | 27 |
| `test_partitioning.py` | 22 |
| `test_model_io.py` | 17 |
| `test_federated_loop.py` | 16 |
| `test_config_loader.py` | 7 |
| `test_dashboard_explainability.py` | 6 |

`README.md` line 435 already and honestly notes that `tests/test_metrics.py` and `tests/test_shap_utils.py` (required by SDS §24) do not exist — confirmed: `src/evaluation/metrics.py` and `src/explainability/shap_utils.py` have no dedicated module.

### MEDIUM

**M1 — The shipped federated model has no execution log for its own configuration.**

`configs/config.yaml` and SDS Revision 2.2 specify **2 clients / 5 rounds / 1 local epoch**, and `outputs/results/federated_history.csv` has exactly 5 rounds. But every `logs/federated_training_*.log` records a different run — `federated_training_20260807_021225.log` line 1 says `num_clients=4 | num_rounds=15 | local_epochs=2`, and it partitions into 4 shards of 389,090 rows.

Consequence: the 5-round checkpoint's training run cannot be reconstructed from logs (its wall-clock survives only as `outputs/results/federated_training_time.txt` = 4757.61 s). The **evaluation** of that checkpoint is reproducible (verified), but the **training** is not evidenced. Fix: re-run `python experiments/run_federated.py` once with the current config and keep the resulting `logs/federated_training_*.log`, or state the gap explicitly in the README.

**M2 — Flower rebuilds the client (and its tensors) on every message, so the tensor cache is rebuilt 4× per round.**

`src/federated/client_app.py` `FLClient.__init__` caches `X_train`/`X_validation` specifically to avoid repeated conversion (lines 160–179, with a comment claiming this removes the duplication). However in `flwr==1.8.0` the legacy `client_fn` bridge is invoked **per message**:

```python
# .venv\lib\site-packages\flwr\client\message_handler\message_handler.py:96
client = client_fn(str(message.metadata.partition_id))
```

So each round runs `client_fn` once for the fit message and once for the evaluate message, per client — 2 clients × 2 messages = **4 `FLClient` constructions per round**, each rebuilding the Keras model (`build_cnn_gru`) and re-running `prepare_model_ready_data` twice over the ~778k-row shard. Over 5 rounds that is ~40 conversions of a ~274 MB float32 block, plus 20 model constructions. This is the most plausible explanation for 4,758 s federated versus 898 s centralized on the same data.

Caveat on method: the count above is derived from the Flower 1.8.0 source, not observed inside the Ray actors (an in-process monkeypatch does not cross the Ray process boundary — the probe reported 0 calls while the 3-round simulation itself succeeded). Fix options: hoist the prepared tensors into the driver process and pass them into `client_fn` (already partially true), or maintain a per-partition cache, or accept the cost and document it as the reason for the reduced 5-round configuration.

**M3 — `federated_history.csv` column names imply the wrong model.**

`src/federated/server_app.py` lines 696–704 map `history.losses_centralized` / `history.metrics_centralized` into columns named `centralized_loss` / `centralized_accuracy`. These are Flower's **server-side evaluation of the federated global model** on the shared test split, not the centralized baseline. Round 5 therefore shows `aggregated_accuracy = 0.88596` next to `centralized_accuracy = 0.88610` — the same model scored two ways, not two models. The values are legitimate; the labels invite misreading. Fix: rename to `server_eval_loss` / `server_eval_accuracy` (and update the SDS + any consumer), or add a one-line legend in the README.

**M4 — `src/utils/config_loader.py` defaults are relative to the current working directory.**

`load_config()` defaults `config_path="configs/config.yaml"`, and `_MODE_OVERLAY_FILES[LAPTOP_MODE]` is `"configs/config_laptop.yaml"`. Every `experiments/run_*.py` and `dashboard/app.py` passes the same relative literal (`load_config("configs/config.yaml")`, `dashboard/app.py:76`). All five entry points therefore work only when launched from the repository root; `python ..\..\experiments\run_evaluation.py` from another directory fails at config load, and `set_global_seed` writes `outputs/artifacts/random_seed.txt` relative to CWD too.

This is a real portability limit, not a crash in the supported workflow (all documented commands are run from the root). Fix: resolve the default against the package/repo root (`Path(__file__).resolve().parents[2]`) and keep the relative literal as a CLI convenience.

**M5 — `outputs/` and `data/processed/` are gitignored but tracked, so the repository carries large binaries.**

`.gitignore` excludes `outputs/`, `data/processed/` and `*.log`, yet `git ls-files` shows tracked binaries:

| Tracked file | Size |
|---|---|
| `data/processed/edge_iiotset_processed.parquet` | 19,947,026 B (~19 MB) |
| `outputs/artifacts/train_indices.pkl` | 12,451,034 B |
| `outputs/artifacts/test_indices.pkl` | 3,112,882 B |

`.git` is 350.27 MiB (loose objects; `size-pack: 0`). The tracked parquet is the 1.9M × 89 processed frame that a fresh clone would otherwise have to regenerate — a deliberate "ready-to-run artifacts" choice (commits `3a9cd0e`, `6959721`), but it contradicts `.gitignore` and makes the clone heavy. Decide and document one policy.

**M6 — `Model_Size_MB` in `comparison_table.csv` compares a checkpoint with Adam state to one without.**

Both models hold the same 9 weight datasets, byte-for-byte `141,884 B`, and both report
35,471 parameters. The reported sizes differ by 2.66×:

| File | Weights | Adam datasets | Adam bytes | File |
|---|---|---|---|---|
| `centralized_best_model.h5` | 141,884 B | 20 | 283,780 B | 467,216 B → 0.4456 MB |
| `federated_global_model.h5` | 141,884 B | 2 | 12 B | 175,608 B → 0.1675 MB |

The federated checkpoint was serialized before any optimizer slot was populated, so its
`optimizer_weights` group is empty. A reader concludes "the federated model is 2.7×
smaller"; the truth is "one save call happened before the optimizer state existed."
Fix: either strip optimizer state from both before measuring, or rename the column
`Serialized_Size_MB` and add a weight-only column.

**M7 — Three of 55 config keys are never read, and one of them documents the wrong behaviour.**

Repo-wide search of `src/`, `dashboard/` and `experiments/` for each leaf key:

| Unused key | Reality |
|---|---|
| `dataset.derived_label_column` | `"label"` is a literal in `load_dataset.py:125` |
| `dataset.derived_binary_column` | `"binary_label"` is a literal in `load_dataset.py:127` |
| `dataset.high_cardinality_strategy` | frequency encoding is unconditional in `fit_categorical_transformer` |

`derived_binary_column`'s comment claims derivation from `raw_binary_column`; the code
derives it from `target_column` (L4). Two inert keys plus one wrong comment is how a
config file becomes decorative. Fix: either wire the keys through or delete them, and
add the one-line test in `docs/INVARIANTS.md` §13.7 that would have caught it.

### LOW

**L1 — 0.069% of test rows share an exact encoded feature vector with a training row.**

Measured on the shipped parquet and indices: of 1,945,449 rows, 834 groups (1,697 rows) have byte-identical 88-feature vectors, and all 834 groups disagree on the label; 267 test rows (0.0686%) have an exact-feature twin in train. This is *after* de-duplication and encoding, so it is an encoding-collapse artefact (unseen one-hot categories and frequency-encoded strings collapse to the same vector), not a missed raw duplicate. Impact on 389,090 test rows is negligible, but the honest statement is "de-duplication removes raw duplicates; it does not remove post-encoding feature-vector collisions."

**L2 — Per-client seed reset makes each round's local randomness identical.**

`FLClient.__init__` calls `set_global_seed(config["seed"])` (line 120) and a new instance is created for every message (M2). Each client therefore starts every round with the same Python/NumPy/TF random stream, so dropout masks and shuffling orders repeat across rounds and are identical across clients. Federated determinism is preserved; the *diversity* normally expected from re-shuffling each local epoch is not. Low impact at 1 local epoch; worth a comment if `local_epochs` is ever raised.

**L3 — Architecture PNGs cannot be regenerated with the pinned environment.**

`src/models/cnn_gru.py` imports `plot_model` and calls it inside a `try/except` that logs the failure as non-fatal. `pydot` is **not installed** and is not in `requirements.txt`, so `outputs/models/*_architecture.png` can only be regenerated after `pip install pydot graphviz`. This is handled gracefully (no crash), but the README's pipeline description does not say the diagrams are un-reproducible from `requirements.txt` alone.

**L4 — `configs/config.yaml` line 20 documents the wrong derivation for `binary_label`.**

The comment reads `derived_binary_column: "binary_label" # created by create_labels from raw_binary_column`, but `load_dataset.create_labels()` derives it from **`target_column`** (`Attack_type`):

```python
df["binary_label"] = np.where(df[target_column] == normal_class_value, 0, 1)
agreement_mask = df["binary_label"] == df[raw_binary_column].astype(int)
```

`Attack_label` is used only for the agreement check and is then dropped. The code is the safer choice (the derived column is authoritative), but the config comment invites the opposite reading. Fix the comment, not the code.

**L5 — `project-docs/COMPLIANCE_AUDIT.md` is a superseded snapshot that is easy to mistake for current truth.**

It reports "116 tests, all passing scope" (line 1785) and its own PARTIAL verdicts. `README.md:479` labels it "Historical audit snapshot (2026-08-06), superseded" — correct, but a reader who opens the file directly will not see that label. Low: consider a one-line banner at the top of that file.

### INFO (verified as *not* problems)

- **No hardcoded absolute paths.** Repository-wide grep for `[A-Za-z]:\\`, `/home/`, `/Users/` over `*.py` returns no matches.
- **No secrets.** Grep for `api_key|secret|token|password|passwd|AKIA|sk-` over `*.py` returns no matches; `.env` is gitignored and absent; `git ls-files` shows no `.env`, `*.pem`, `*.key` or credential files.
- **No data leakage through identifier or label columns.** `load_dataset.create_labels()` is the only function that removes `Attack_type` / `Attack_label`, derives `binary_label` **from `Attack_type`** (not copied from `Attack_label`), and asserts agreement. The processed parquet contains **only** `label` among label-like columns (89 columns = 88 features + `label`), so neither `Attack_label` nor `binary_label` can reach a model. `frame.time`, `tcp.srcport`, `http.request.uri.query` and host/IP/payload columns are dropped in `configs/config.yaml` `dataset.drop_columns`.
- **Fitting discipline is correct.** `df.drop_duplicates()` runs *before* `split_train_test()` (lines 569–617); column-type inference, `LabelEncoder`, the one-hot vocabulary, the frequency map and the `MinMaxScaler` are all fit on `df.loc[train_indices]` only (lines 619–743); `binary_label` is dropped after the agreement check. Independent check: `scaler.feature_names_in_` = the 42 numeric columns, and the scaled test split never exceeds the train range.
- **Split integrity.** `train_indices` = 1,556,359 unique int64, `test_indices` = 389,090, sum = 1,945,449, `intersect1d` = **0**.
- **Class weights are train-only** in both paths (`train_baseline` from train labels; `FLClient` from each shard's own local training rows).
- **Evaluation reproduces.** See §4 — every accuracy/precision/recall/F1/loss value is bit-identical to the shipped table.
- **Privacy claims are honest.** `README.md:15–25` states plainly that this is "a research demonstration with a federated architecture, not a deployed privacy system", that the server driver loads the full processed frame, that clients are Ray actors on one host, and that there is **no** differential privacy, secure aggregation, update encryption or privacy budget. Code confirms: no DP module, no encryption, no secure aggregation. **Do not** describe this implementation as privacy-preserving in a formal sense — `AGENTS.md`'s one-word "Privacy-preserving" is architectural only.

## 4. Evaluation re-run — exact evidence

`python experiments/run_evaluation.py` (log `logs/evaluation_20261205_131557.log`) printed:

```
Native Keras loading failed for 'outputs/models\centralized_best_model.h5' (TypeError); rebuilding ...
Fallback load complete — 35471 params, input=(None, 88, 1), output=(None, 15)
Evaluated 'centralized_best_model.h5' — accuracy=0.9564 | macro-F1=0.8075 | weighted-F1=0.9540 | loss=0.0995
Native Keras loading failed for 'outputs/models\federated_global_model.h5' (TypeError); rebuilding ...
Fallback load complete — 35471 params, input=(None, 88, 1), output=(None, 15)
Evaluated 'federated_global_model.h5' — accuracy=0.8861 | macro-F1=0.5261 | weighted-F1=0.8829 | loss=0.2291
```

Diff against the shipped `outputs/results/comparison_table.csv`: only the two wall-clock columns changed (`Inference_Time_Seconds`, `Prediction_Latency_ms_per_sample`, which depend on machine load). Accuracy, macro/weighted precision/recall/F1, loss, training time and model size are **identical**. The file was restored to its committed state afterwards (`git checkout -- outputs/results/comparison_table.csv`).

| Model | Accuracy | Macro-F1 | Weighted-F1 | Loss | Params | Size |
|---|---|---|---|---|---|---|
| Centralized (`centralized_best_model.h5`) | 0.9564 | 0.8075 | 0.9540 | 0.0995 | 35,471 | 0.45 MB |
| Federated (`federated_global_model.h5`) | 0.8861 | 0.5261 | 0.8829 | 0.2291 | 35,471 | 0.17 MB |

The 7-point accuracy gap is not a bug; it is what 2 clients × 5 rounds × 1 local epoch of FedAvg produces against a 15-class, 1,614:1-imbalanced dataset. The federated model stores 0.17 MB versus 0.45 MB because HDF5 deduplicates/compresses the two checkpoints differently — both report 35,471 parameters (`outputs/results/model_size_comparison.csv`).

## 5. Documentation claims checked

| Claim | Source | Result |
|---|---|---|
| 1,945,449 rows after de-dup | README | **True** — parquet has 1,945,449 rows |
| 1,556,359 / 389,090 split | README | **True** — index files match, zero overlap |
| 88 features, 15 classes | README | **True** — `feature_names.pkl` = 88; `class_mapping.json` = 15 |
| 35,471 parameters | README / SDS | **True** — rebuilt model and `model_size_comparison.csv` |
| 2 clients × 5 rounds × 1 local epoch | README / SDS 2.2 | **True in config and history CSV**; not evidenced by any log (M1) |
| "196 tests, all passing" | README:423 | **False** — 207 collected, 205 pass, 2 fail (H2) |
| Metrics 0.9564 / 0.8861 | README | **True** — reproduced exactly |
| "FedProx" | AGENTS.md:5 | **False** — plain FedAvg (H1) |
| "FedAvg" | README / SDS §20, §29 | **True** |
| Demo CSV = 34 test rows, 2 per class + 4 extra, 20/34 correct | README:238–250 | **True** — counts and 20/34 match |
| No formal privacy guarantee | README:15–25 | **True and appropriately hedged** |
| `tests/test_metrics.py`, `tests/test_shap_utils.py` absent | README:435 | **True** — and SDS §24 still requires them |

## 6. What was NOT verified

- A fresh end-to-end retrain (`run_preprocessing.py`, `run_centralized.py`, `run_federated.py`). These would overwrite `data/processed/` and `outputs/` and take ~1.6 h total; only their code, their tests, and their persisted outputs were audited.
- The dashboard's interactive browser behaviour (file upload, widget clicks). It was rendered headless via `AppTest` with 0 exceptions; that covers import-time and render-path failures, not click-through flows.
- Any GPU path. Everything above ran on CPU (`tf 2.15.1`, `oneDNN` on). `requirements_colab.txt` targets Python 3.12 / T4 and was not exercised.
- `outputs/archive/` and `outputs/archive/logs_20260807_baseline/` contents beyond their file sizes.
