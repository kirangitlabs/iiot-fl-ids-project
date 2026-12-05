# Status — SecureNet-IIoT

Last updated: 2026-12-05 (documentation-only path applied; no production code changed)
Full findings: `docs/AUDIT.md`. Modules and data flow: `docs/ARCHITECTURE.md`.

## At a glance

| Area | Status | One-line evidence |
|---|---|---|
| Environment | **OK** | TF 2.15.1, flwr 1.8.0, ray 2.6.3, sklearn 1.6.1, shap 0.44.1, streamlit 1.39.1; `pip check` clean |
| Preprocessing | **OK** | 50/50 tests pass; 1,945,449 rows → 1,556,359 / 389,090 split, 0 overlap; encoders/scaler fit on train only |
| Model | **OK** | 35,471 params, 88×1 input, 15 outputs; 28/28 tests pass |
| Centralized baseline | **OK (artifact)** | `centralized_best_model.h5` scores 0.9564 / macro-F1 0.8075; full retrain not re-run |
| Federated simulation | **OK (artifact), NOT FedProx** | `federated_global_model.h5` scores 0.8861 / macro-F1 0.5261; strategy is stock FedAvg |
| Evaluation | **OK, re-run** | `experiments/run_evaluation.py` reproduced every shipped metric bit-identically |
| SHAP | **OK, run** | GradientExplainer on persisted background `(100, 88, 1)` → 15 class arrays + ranked top-5 |
| Live inference | **OK, run** | Demo CSV: 34/34 scored, 0 invalid, 20/34 exact-class matches |
| Dashboard | **OK, run headless** | 5 tabs, 0 exceptions / 0 errors / 0 warnings, 21.8 s |
| Tests | **OK** | **207 passed, 0 failed** of 207; `_weight_dataset_paths()` now returns file-root paths |

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q           # ~186 s
.\.venv\Scripts\python.exe experiments\run_evaluation.py # ~314 s, rewrites outputs/results/
.\.venv\Scripts\streamlit.exe run dashboard\app.py       # must be launched from the repo root
```

All entry points resolve `configs/config.yaml` **relative to the current directory** — run them from the repository root.

## Blockers / open defects

1. **FedAvg, not FedProx — documented.** `AGENTS.md` now says "Flower (FedAvg; FedProx not
   yet implemented)". `server_app.py:64` still subclasses `FedAvg`, `client_app.py fit()`
   has no proximal term, and `configs/config.yaml` has no `proximal_mu`. README and SDS
   correctly say FedAvg. Remaining work is the method path below, not a doc fix.
2. **Resolved: 2 failing tests.** `_weight_dataset_paths()` in `tests/test_model_io.py`
   now prefixes `model_weights/`, so the returned paths index the file root as the tests
   expect. The README's test count was corrected from 196 to 207. Suite: 207/207 passing.
3. **No training log for the shipped federated model — documented.** Every
   `logs/federated_training_*.log` records 4 clients × 15 rounds; the shipped checkpoint and
   `federated_history.csv` are 2 clients × 5 rounds. README §Results now states this
   explicitly; the provenance is the persisted artifacts plus the reproduced evaluation.
4. **Per-message client rebuild (open).** Flower 1.8.0 calls `client_fn` on every
   fit/evaluate message, so `FLClient.__init__` (and its tensor caching) runs 4× per round —
   the likely bulk of the 4,758 s federated training time.
5. **Misleading CSV column names — documented.** `federated_history.csv` `centralized_*`
   columns are server-side evaluation of the *federated* model on each round, not the
   centralized baseline. README §Results now says so.

## Next step

The documentation-only path is complete: `AGENTS.md` says FedAvg, the test helper is fixed,
and the README's test count and provenance notes are corrected. Remaining open item is
blocker 4 (per-message client rebuild).

- **Method path (multi-hour, needs re-training):** implement FedProx (`federated.proximal_mu`, starting weights captured per round, proximal penalty in `FLClient.fit`), then re-run `experiments/run_federated.py` and `experiments/run_evaluation.py` and regenerate the federated artifacts. Do not keep the old numbers if the algorithm changes.
- **Performance path:** cache `FLClient` construction across messages to remove the per-round rebuild.

## Housekeeping

- `data/` 1,823.8 MB (6 files), `outputs/` 17.6 MB (68 files), `logs/` 0.1 MB (23 files), `.venv/` 2,034.1 MB — all excluded from this audit's inspection except names and sizes.
- `.git` is 350 MiB because `data/processed/edge_iiotset_processed.parquet` (19.9 MB) and `outputs/artifacts/train_indices.pkl` (12.5 MB) are tracked despite being gitignored. Decide one policy.
- Git state at audit time: branch `master`, commit `6a30311 before audit`, working tree clean (the evaluation re-run's timestamp-only diff was reverted).
