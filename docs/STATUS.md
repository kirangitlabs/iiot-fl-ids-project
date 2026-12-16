# Status — SecureNet-IIoT

Last updated: 2026-12-16 (Phase 3 experiment plumbing: shared validation split, five architectures, run bundles; FedProx code with FedAvg artifacts)
Full findings: `docs/AUDIT.md`. Modules and data flow: `docs/ARCHITECTURE.md`.
Proved/refuted invariants: `docs/INVARIANTS.md`.

## At a glance

| Area | Status | One-line evidence |
|---|---|---|
| Environment | **OK** | TF 2.15.1, flwr 1.8.0, ray 2.6.3, sklearn 1.6.1, shap 0.44.1, streamlit 1.39.1; `pip check` clean |
| Preprocessing | **OK** | 50/50 tests pass; 1,945,449 rows → 1,556,359 / 389,090 split, 0 overlap; encoders/scaler fit on train only |
| Model | **OK** | 35,471 params, 88×1 input, 15 outputs; 28/28 tests pass |
| Centralized baseline | **OK (artifact)** | `centralized_best_model.h5` scores 0.9564 / macro-F1 0.8075; full retrain not re-run |
| Federated simulation | **OK in code (FedProx), artifact still FedAvg** | `SavingFedProx(FedProx)` + proximal term in `FLClient.fit`, `mu=0` bit-identical to FedAvg; shipped `federated_global_model.h5` (0.8861 / macro-F1 0.5261) predates the change |
| Evaluation | **OK, re-run** | `experiments/run_evaluation.py` reproduced every shipped metric bit-identically |
| SHAP | **OK, run** | GradientExplainer on persisted background `(100, 88, 1)` → 15 class arrays + ranked top-5 |
| Live inference | **OK, run** | Demo CSV: 34/34 scored, 0 invalid, 20/34 exact-class matches |
| Dashboard | **OK, run headless** | `streamlit.testing.v1.AppTest`: 5 tabs, 0 uncaught exceptions / 0 error widgets / 0 warnings, 16.4 s (2026-12-16) |
| Tests | **OK** | **246 passed, 0 failed** of 246 (227 previous + 19 Phase 3 synthetic) |

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q                     # 246 tests; add --basetemp=<writable dir> if %TEMP% is access-denied
.\.venv\Scripts\python.exe experiments\run_federated.py            # full 2x5 run, writes outputs/runs/<timestamp>/
.\.venv\Scripts\python.exe experiments\run_federated_smoke.py      # 1 round, small sample, ~33 s
.\.venv\Scripts\python.exe experiments\run_evaluation.py           # ~9 min (563 s measured 2026-12-16), rewrites outputs/results/
.\.venv\Scripts\streamlit.exe run dashboard\app.py                 # must be launched from the repo root
```

All entry points resolve `configs/config.yaml` **relative to the current directory** — run them from the repository root.

## Blockers / open defects

1. **FedProx implemented; no full FedProx run yet (open).** `configs/config.yaml` now has
   `federated.proximal_mu: 0.01`; `FLClient.fit()` saves the round's global weights and adds
   `(mu/2)·Σ‖w − w_global‖²` via `model.add_loss`; the server builds
   `SavingFedProx(flwr.server.strategy.FedProx)`, which stamps `proximal_mu` into every
   `FitIns`. `mu = 0` is asserted bit-identical to FedAvg. The shipped
   `outputs/models/federated_global_model.h5` and `outputs/results/federated_history.csv`
   are unchanged FedAvg artifacts — **do not pair them with the FedProx code path**. A full
   `experiments/run_federated.py` run is required to produce FedProx numbers.
2. **Resolved: 2 failing tests.** `_weight_dataset_paths()` in `tests/test_model_io.py`
   now prefixes `model_weights/`, so the returned paths index the file root as the tests
   expect. The README's test count was corrected from 196 to 207. Suite after the FedProx
   work: **227 passed, 0 failed**.
3. **No training log for the shipped federated model — documented.** Every
   `logs/federated_training_*.log` records 4 clients × 15 rounds; the shipped checkpoint and
   `federated_history.csv` are 2 clients × 5 rounds. README §Results now states this
   explicitly; the provenance is the persisted artifacts plus the reproduced evaluation.
4. **Per-message client rebuild — data half fixed, model rebuild intentional.** Flower
   1.8.0 still calls `client_fn` per fit/evaluate message, but `client_fn` now caches each
   client's prepared tensors in a per-simulation dict (`PreparedClientData`), so the
   split + `prepare_model_ready_data` + class-weight work happens once, not 4× per round.
   The Keras model is still rebuilt per message **on purpose**: that resets the Adam state
   each round, which is what makes the `mu = 0` path reproduce the previous FedAvg
   trajectory exactly.
5. **Misleading CSV column names — documented.** `federated_history.csv` `centralized_*`
   columns are server-side evaluation of the *federated* model on each round, not the
   centralized baseline. README §Results now says so.
6. **`Model_Size_MB` is not a model comparison (open, cosmetic).** Same weights
   (141,884 B) and same 35,471 params; the 0.4456 vs 0.1675 MB gap is Adam state present
   in one checkpoint and absent in the other. See `docs/AUDIT.md` M6.
7. **Three unused config keys (open, cosmetic).** `derived_label_column`,
   `derived_binary_column`, `high_cardinality_strategy` are never read; the two column
   names are hardcoded. See `docs/AUDIT.md` M7.

## Measured performance headroom

"100× faster" is not reachable by optimisation; it would require changing the experiment
(fewer rows, fewer rounds, a smaller model), which changes the results. Measured ceiling
on this machine (16 logical cores, CPU-only TF 2.15.1), 40,000 rows, one epoch, identical
model:

| Lever | Change | Speed-up |
|---|---|---|
| `TF_NUM_INTRAOP_THREADS` | default → 4 | **1.23×** (6.81 s → 5.52 s); 1→4 threads is 1.63×; 8 threads is *worse* |
| Batch size | 128 → 64 | **1.35×** (7.06 s → 5.23 s); 256 and 512 are 2.5× slower than 128 |
| `GRU(unroll=True)` | False → True | **1.22×**, bit-identical predictions (`max_abs_diff = 0.0`), same 35,471 params |
| Stacked, realistic | all three | ≈ **1.6×** |

The federated loop is where the wall-clock is lost, not the model. A centralized epoch on
1.24 M rows takes ~90 s; a federated round on the same 1.24 M rows takes ~951 s
(4,757.6 s ÷ 5 rounds) — a **10.5×** structural penalty, of which measured work accounts
for ~220 s (2 × 81 s fit, ~45 s evaluation, 15.6 s of client construction). The rest is
Flower/Ray orchestration and per-message data movement, and closing it needs a profiler
trace, not a guess.

## Next step

The method path is now coded and tested; what remains is the expensive part — producing
FedProx numbers and not mixing them with the old ones.

- **Full run (multi-hour, needs re-training):** `python experiments/run_federated.py`.
  By default it writes `outputs/runs/federated_<timestamp>_mu<value>/`, so the shipped
  FedAvg artifacts are untouched. Compare a `--mu 0.0` run against a `--mu 0.01` run in
  their own folders before deciding whether FedProx is better on this dataset and
  partitioning (the default partition is IID, where FedProx has little to fix — the
  interesting comparison is with a non-IID partition).
- **Publish:** only after a full run, copy/replace the canonical artifacts with
  `--canonical` (this overwrites `outputs/models` and `outputs/results`) and re-run
  `experiments/run_evaluation.py`; then update the README numbers.
- **Smoke re-check:** `python experiments/run_federated_smoke.py --mu 0.0` and
  `--mu 0.01` both complete in ~33 s and write an isolated `smoke_manifest.json`.

## Housekeeping

- Phase 3 change set applied 2026-12-16 (code and synthetic tests only, no
  training on real data, not committed). One stratified validation split
  (20%, seed 42) carved from the existing training indices:
  `train_final_indices.pkl` 1,245,087 rows + `validation_indices.pkl`
  311,272 rows; `test_indices.pkl` unchanged (SHA-256 verified before/after).
  Centralized training passes `validation_data` explicitly; federated
  clients partition only the final training rows, evaluate each round on
  the shared validation set, and the test split is evaluated once after the
  last round. One balanced class-weight set from the final training labels
  serves all five architectures (ANN 13,327; 1D-CNN 10,511; LSTM 27,151;
  CNN-LSTM 43,535; CNN-GRU 35,471 params at 88x15) and both federated runs.
  `experiments/run_experiment.py` is the shared script; runs land in
  timestamped folders with config, commit, versions, history, model,
  metrics, per-class report, confusion matrix, training time and latency.
  `dataset.drop_features` (default empty, all 88) supports one later
  ablation. Suite: **246 passed** with a project-local basetemp.
- FedProx change set applied 2026-12-05 (no full training run). Touched:
  `configs/config.yaml` (`federated.proximal_mu`, `federated.run_dir`),
  `src/federated/client_app.py`, `src/federated/server_app.py`,
  `experiments/run_federated.py` (new `--mu`, `--run-dir`, `--canonical`),
  new `experiments/run_federated_smoke.py`, `tests/test_federated_loop.py`,
  `tests/test_config_loader.py`, `docs/INVARIANTS.md` (INV-23, INV-19), `AGENTS.md`.
  Suite after the change: **227 passed in 92.51 s**. Smoke run:
  `outputs/runs/fedprox_smoke_20261205_140248_mu0.01/` (1 round, 2 clients,
  3,000 train / 750 test rows, 15/15 classes, 33.26 s wall clock). Its metrics
  (accuracy 0.067) are **not results** — one round on 3k rows.
- Cleanup applied 2026-12-05 (approved: junk only): removed 13 `__pycache__` directories
  outside `.venv`, `.pytest_cache/`, and 6 zero-byte log files. Suite re-run afterwards:
  **207 passed in 68.83 s**. No tracked file was deleted and no source was modified by
  the cleanup.
- Cleanup/audit applied 2026-12-16: deleted the stale pre-Parquet
  `data/processed/edge_iiotset_processed.csv` (643.7 MB, 2,219,201 rows, superseded by the
  deduped `.parquet` at 1,945,449 rows; config already pointed at Parquet) and the
  byte-identical duplicate logs under `outputs/archive/logs_20260807_baseline/` (22 files,
  incl. 6 zero-byte), plus caches. Kept the baseline results snapshot in the archive.
  Removed one unused test import, fixed two pandas FutureWarnings in `test_inference.py`,
  added `pyproject.toml` (`testpaths`), corrected two layout lines in the README.
  Verification: **227 passed** (`pytest -q`, needs `--basetemp` on this machine because the
  default `%TEMP%\pytest-of-*` dir is access-denied), live inference on
  `data/demo_mixed_classes.csv` scored 34/34, federated smoke completed (mu=0.01, 1 round),
  `run_evaluation.py` reproduced every stored metric bit-identically (timing fields only
  moved; `comparison_table.csv` restored). No tracked file was deleted.
- Lint pass 2026-12-16 (ruff 0.17.7 from a throwaway temp venv, `--isolated` so the project
  environment and `requirements.txt` are untouched). Correctness rules (`F`, `E9`) are clean
  after three minimal fixes: removed a dead `model = _load_model(...)` assignment in
  `dashboard/app.py` (the upload path loads the model inside `_predict_uploaded_file`),
  resolved the quoted `tensorflow` annotation in `src/utils/model_io.py` with a
  `TYPE_CHECKING` import, and renamed two unused unpacked test variables (`_metrics`,
  `_cat_cols`). The remaining 86 findings are style-only and were deliberately left alone
  rather than restyling the repo: 29 import-order, 23 implicit-`Optional`, 12 logging idiom,
  9 redundant `int()`, 6 intentional broad UI catches, 7 misc. Suite after the fixes:
  **227 passed in 64.39 s**.
- Dashboard re-verified after the lint fixes via `streamlit.testing.v1.AppTest` (the same
  harness that executes every tab's code): 5 tabs, 0 uncaught exceptions, 0 error widgets,
  0 warnings, 16.4 s.
- Full FedProx training was **not** re-run: `experiments/run_federated.py` is still the
  multi-hour job described in blocker 1, and the canonical artifacts remain the shipped
  FedAvg ones; every other check (tests, evaluation replay, smoke, inference, dashboard)
  completed without touching them.
- Invariant findings that did not become audit findings are in `docs/INVARIANTS.md`
  (23 propositions: 18 proved, 4 counterexamples, 1 partial after INV-23 was implemented).

- `data/` 1,823.8 MB (6 files), `outputs/` 17.6 MB (68 files), `logs/` 0.1 MB (23 files), `.venv/` 2,034.1 MB — all excluded from this audit's inspection except names and sizes.
- `.git` is 350 MiB because `data/processed/edge_iiotset_processed.parquet` (19.9 MB) and `outputs/artifacts/train_indices.pkl` (12.5 MB) are tracked despite being gitignored. Decide one policy.
- Git state at audit time: branch `master`, commit `6a30311 before audit`, working tree clean (the evaluation re-run's timestamp-only diff was reverted).
