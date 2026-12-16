# Invariants — SecureNet-IIoT

Every invariant below is stated as a closed proposition over the *shipped artifacts*
(not the intent in a docstring), then either proved from the data or refuted with a
minimal reproduction. Evidence was collected on 2026-12-05 against commit `6a30311`;
INV-19, INV-23 and the config-key count were re-checked on the FedProx working tree.

Status legend: **PROVED** = held on the real artifacts; **COUNTEREXAMPLE** = false as
stated, with the smallest failing case; **PARTIAL** = true only under a narrower reading.

Probe scripts live outside the repository
(`%TEMP%\opencode\invariants_probe*.py`, `dup_check.py`, `leak_check.py`,
`client_cost.py`, `thread_bench.py`, `unroll_bench.py`) and are not part of the project.

---

## Summary

| ID | Invariant | Status | Evidence |
|---|---|---|---|
| INV-1 | Train and test indices partition all rows exactly once | **PROVED** | 1,556,359 + 389,090 = 1,945,449; overlap 0; both unique |
| INV-2 | `label_encoder.classes_` equals `class_mapping` values, in order | **PROVED** | 15 classes, `True` |
| INV-3 | Feature count closes: numeric + one-hot + frequency = 88 | **PROVED** | 42 + 46 + 0 = 88; name overlap 0 |
| INV-4 | `feature_names` ⊆ parquet columns; only extra column is `label` | **PROVED** | 88 present, extras `['label']` |
| INV-5 | Every scaled feature lies in [0, 1] | **COUNTEREXAMPLE** | `icmp.checksum` test max 1.0000153 > 1.0 |
| INV-6 | Every class appears in both splits | **PROVED** | 15 / 15; min test support 72 (MITM) |
| INV-7 | Balanced class weights satisfy Σ (n_c/n)·w_c = 1 | **PROVED** | 1.000000000000 |
| INV-8 | No test row shares an encoded feature vector with a train row | **COUNTEREXAMPLE** | 834 groups / 1,697 rows; 267 test rows (0.0686%) |
| INV-9 | Same seed ⇒ bit-identical initial weights | **PROVED** | 35,471 params, `array_equal` on all tensors |
| INV-10 | Model output is a probability simplex | **PROVED** | rows sum to 1 ± 1e-5 |
| INV-11 | `accuracy` equals `recall_weighted` identically | **PROVED** | delta = 0.0 |
| INV-12 | `compute_all_metrics` never recomputes loss | **PROVED** | `loss is None` |
| INV-13 | FedAvg aggregation is the exact example-weighted mean | **PROVED** | matches closed form to 1e-12 |
| INV-14 | Round indices are 1..N consecutive; accuracies in [0,1] | **PROVED** | `[1,2,3,4,5]`, `between(0,1)` |
| INV-15 | Required upload columns exist in the raw CSV header | **PROVED** | 48 required, 0 missing |
| INV-16 | Prediction fields agree with the probability matrix | **PROVED** | argmax, max, Normal↔status all match |
| INV-17 | Dashboard never trains, partitions or preprocesses | **PROVED** (static) | 0 call sites in `dashboard/app.py` |
| INV-18 | Inference never fits a transform and never persists | **PROVED** (static) | 0 hits for `.fit(`, `to_csv`, `pickle.dump`, `write_processed` |
| INV-19 | Every config key is consumed by code | **COUNTEREXAMPLE** | 3 of 57 leaf keys never read (`derived_label_column`, `derived_binary_column`, `high_cardinality_strategy`); the two FedProx keys added later are both read |
| INV-20 | `Model_Size_MB` measures the model | **COUNTEREXAMPLE** | same weights; 283,780 B of Adam state present in one file only |
| INV-21 | De-duplication guarantees no cross-split duplicate | **PARTIAL** | true at byte level, false after encoding (INV-8) |
| INV-22 | No hardcoded absolute paths or secrets | **PROVED** | repo-wide grep, `pip check` clean |
| INV-23 | The federated strategy applies a FedProx proximal term | **PROVED** (code) | `SavingFedProx(FedProx)` + `proximal_mu` in config + `(mu/2)‖w−w_global‖²` in `FLClient.fit`; `mu=0` bit-identical to FedAvg in tests. The shipped 5-round artifact still predates this change |

---

## 1. Data partition (INV-1)

**Claim.** With `T = train_indices`, `S = test_indices`, `N = 1,945,449`:
`T ∩ S = ∅`, `T ∪ S = {0..N-1}`, `|T| + |S| = N`, and both index arrays are duplicate-free.

**Proof (exhaustive, not sampled).** `numpy.intersect1d(T, S)` has length 0;
`len(set(T)) == len(T)` and the same for `S`; the cardinalities sum exactly to the row
count of the processed parquet. This is a finite check over the whole population, so it
is a proof for the shipped split, not evidence about a re-run.

**Why it can be trusted structurally.** `split_train_test()` runs once in
`run_preprocessing_pipeline()` and both arrays are persisted; every downstream stage
(`server_app`, `train_baseline`, `compare_fl_vs_centralized`) *loads* those arrays rather
than re-splitting. Two stages cannot disagree about the split because only one stage
invents it.

## 2. Class-space coherence (INV-2, INV-6, INV-14)

`class_mapping.json` is `{0: "…", …, 14: "…"}` with contiguous integer keys, and
`label_encoder.classes_` is the same sequence in the same order. Since
`LabelEncoder` sorts, the mapping is only stable because it was *written from* the fitted
encoder — a two-source-of-truth hazard that currently holds.

All 15 classes survive stratification in both splits (minimum 72 test rows for `MITM`),
so no per-class metric is computed over an empty denominator. That is the precondition
for `compute_all_metrics`' macro averages to be finite (INV-11's companion check:
`all(np.isfinite(...))` is `True`).

## 3. Feature-count closure (INV-3, INV-4)

```
numeric (42)  +  one-hot (46 from 6 sources)  +  frequency (0)  =  88  =  len(feature_names)
```

The three name lists are pairwise disjoint (`numeric ∩ one-hot = ∅`), and the union is a
subset of the 89 parquet columns whose only remainder is the target `label`.

**Why it closes.** `run_preprocessing_pipeline()` writes
`feature_columns = [c for c in df.columns if c != "label"]` *after* transforming, and
`prepare_model_ready_data()` asserts the input tensor width against
`len(feature_names)`. The model's `Input(shape=(88, 1))` is therefore derived, not typed
by hand — the count cannot silently drift as long as `build_cnn_gru` is called with
`input_shape=(len(feature_columns), 1)`.

## 4. Scale range — **refuted** (INV-5)

**Statement that fails.** ∀ feature *f*, ∀ row *r*: `0 ≤ x[f, r] ≤ 1`.

**Counterexample.** `icmp.checksum`, maximum over the test split = `1.000015259`, against
a training maximum of exactly `1.000000000`. Every other column and every minimum obey
the bound (`global min = 0.0`, `columns with min < 0 = 0`).

**Why it must fail.** `MinMaxScaler` maps the *training* range onto [0, 1]. It is a
monotone transform, not a clipping transform; any test value beyond the training maximum
maps beyond 1. `icmp.checksum` genuinely exceeds the training maximum in 267+ test rows.

**Consequence.** Any test of the form `assert 0 <= X <= 1` is a *wrong* test and should be
`assert -eps <= X <= 1 + eps`, or better, `assert X.min() >= -eps` plus a separate
"no NaN / no Inf" assertion. The model is unaffected — a value of 1.000015 is inside the
trained input distribution's support, and clipping it would introduce a discontinuity.
This is a documentation error waiting to become a flaky test, not a defect.

## 5. Cross-split duplicates — **refuted** (INV-8, INV-21)

**Statement that fails.** No test row is indistinguishable from a train row.

**Counterexample.** Group all 1,945,449 rows by their 88-feature vector:

| Quantity | Value |
|---|---|
| Groups containing ≥ 2 rows | **834** |
| Rows inside those groups | **1,697** |
| Groups whose members disagree on `label` | **834 (100%)** |
| Test rows matching a train row exactly | **267 (0.0686 % of test)** |

**Why.** `drop_duplicates()` runs on the **raw** frame, before encoding. Two raw rows
that differ in a dropped identifier column, or that collapse onto the same one-hot
pattern, become identical after encoding. The de-duplication therefore proves something
narrower than it appears to: *no byte-identical raw row crosses the split*, not *no
identical model input crosses the split*.

**Sharpest form of the contradiction.** All 834 groups are label-conflicting. So the
mapping `88 features → label` is not a function on this dataset: there exist distinct
rows with identical inputs and different targets. That is a property of Edge-IIoTset
(and of any dataset where the label depends on dropped columns such as `ip.src_host`),
not a bug in the split. It bounds achievable accuracy: a deterministic classifier cannot
be correct on both members of a conflicting pair, and it explains part of the gap
between 0.9564 centralized accuracy and 1.0.

**Recommended wording** (if this is documented anywhere): "duplicate *raw* rows are
removed before splitting; 0.069 % of test rows remain indistinguishable from a training
row after encoding, by construction."

## 6. Determinism (INV-9)

Two fresh `build_cnn_gru()` calls separated by `set_global_seed(42)` produce
`np.array_equal` weights across all 9 tensors. Note the precondition: `set_global_seed`
must be called *immediately before* the build, because Keras' Glorot initializer draws
from the global TF RNG at layer-construction time. `FLClient.__init__` does exactly this
before every build — which is also the cause of `docs/AUDIT.md` L2 (every local client
starts each round from an identical draw).

## 7. Metric algebra (INV-10 … INV-13)

- **Simplex.** `model.predict` returns rows summing to 1 within 1e-5 — a float32 softmax,
  so exact equality is not available and should not be asserted.
- **`accuracy == recall_weighted`.** Exact, delta `0.0`, because
  `recall_weighted = Σ_c (n_c/n)·TP_c/n_c = Σ_c TP_c / n = accuracy`. This is an algebraic
  identity, not a coincidence; the two columns in `comparison_table.csv` are redundant by
  construction.
- **`loss` is never recomputed.** `compute_all_metrics` returns `loss=None` and every
  caller fills it from `model.evaluate()`. This prevents the classic bug of comparing a
  Keras loss against a hand-rolled cross-entropy with different label smoothing.
- **FedAvg is an exact weighted mean.** For `(100, 0.4), (300, 0.8)` the aggregate is
  `0.7000000000` — matching `(100·0.4 + 300·0.8)/400` to 1e-12. Both
  `weighted_average_fit` and `weighted_average_eval` divide by the sum of example counts;
  weighting by *client count* instead would be a silent algorithm change, and it is not
  present.

## 8. Interface contracts (INV-15 … INV-18)

- **Upload schema.** 48 required columns, all present in the raw CSV header, 0 missing.
  The dashboard's "Expected input columns (48)" expander is accurate.
- **Prediction output.** `predicted_class[i] == class_names[argmax(proba[i])]`,
  `confidence[i] == max(proba[i])`, and `status == "Normal"` iff
  `predicted_class == "Normal"` — all three checked over 34 demo rows, all `True`. Rows
  in = rows out = 34, invalid = 0.
- **Dashboard read-only.** Static call-graph search over `dashboard/app.py` finds zero
  call sites of `train_centralized_model`, `run_federated_simulation`, `partition_iid`,
  `run_preprocessing_pipeline`. The docstring's claim is therefore consistent with the
  code today. (Static search proves absence of *these* calls; it does not prove absence
  of all side effects — `AppTest` confirmed 0 exceptions and no artifact mtimes changed.)
- **Inference purity.** Zero matches for `.fit(`, `to_csv`, `to_parquet`, `pickle.dump`,
  `write_processed` in `src/inference/predict.py`. Transforms are applied, never fitted.

## 9. Configuration is fully consumed — **refuted** (INV-19)

**Statement that fails.** Every leaf key in `configs/config.yaml` changes behaviour.

**Counterexample.** 3 of 55 leaf keys are never read anywhere in `src/`, `dashboard/` or
`experiments/`:

| Key | Effect today |
|---|---|
| `dataset.derived_label_column` | none — `"label"` is a literal in `load_dataset.py:125` and `encode_normalize.py:455` |
| `dataset.derived_binary_column` | none — `"binary_label"` is a literal in `load_dataset.py:127` |
| `dataset.high_cardinality_strategy` | none — frequency encoding is hardcoded in `fit_categorical_transformer` |

The first two are worse than merely inert: the comment on `derived_binary_column` claims
it is derived from `raw_binary_column`, which contradicts `create_labels()`. A reader who
trusts the config gets the wrong data lineage (see `docs/AUDIT.md` L4).

## 10. `Model_Size_MB` is comparable — **refuted** (INV-20)

**Statement that fails.** The size column in `comparison_table.csv` compares two models.

**Counterexample.** Both checkpoints hold the same 9 weight datasets totalling exactly
`141,884 B`; both declare 35,471 parameters.

| File | Weight bytes | Optimizer datasets | Optimizer bytes | File bytes |
|---|---|---|---|---|
| `centralized_best_model.h5` | 141,884 | 20 | 283,780 | 467,216 |
| `federated_global_model.h5` | 141,884 | 2 | 12 | 175,608 |

The 2.66× difference is entirely Adam's moment vectors in the centralized checkpoint.
The federated model was serialized before any optimizer slot was populated, so its
`optimizer_weights` group is an empty shell. The table's
`0.4456 MB vs 0.1675 MB` therefore measures *save timing*, not model complexity.

Deployment-relevant reading: the federated artifact really is 0.17 MB on disk and loads
the same 35,471 parameters — but a like-for-like weight-only comparison is 141,884 B for
both.

## 11. The strategy is FedProx — **proved in code, not yet in the shipped artifact** (INV-23)

Originally refuted (`docs/AUDIT.md` H1): `SavingFedAvg` extended
`flwr.server.strategy.FedAvg`, `get_strategy()` passed no `proximal_mu`, `FLClient.fit()`
had no proximal term, `configs/config.yaml` had no `proximal_mu`, and a repo-wide search
for `proximal` in `*.py` returned zero matches.

Now implemented and proved at the unit level:

| Element | Where | Evidence |
|---|---|---|
| `SavingFedProx(FedProx)` with the parameter capture kept | `src/federated/server_app.py` | `isinstance(strategy, FedProx)`; `SavingFedAvg` is an alias |
| `proximal_mu` reaches the strategy | `federated.proximal_mu` → `get_strategy()` | missing key → `0.0`; negative → `ValueError` |
| Server stamps `proximal_mu` into every `FitIns` | `FedProx.configure_fit` (inherited) | stub client manager: every `FitIns.config["proximal_mu"] == 0.125` |
| Client adds `(mu/2)·Σ‖w−w_global‖²` to the training loss | `FLClient.__init__` / `fit` via `model.add_loss` | `mu=40` moves weights strictly closer to the received global weights than `mu=0` |
| `mu=0` is exactly FedAvg | `FLClient.fit` | `array_equal` on all 9 tensors against a fresh model fitted without the penalty |
| Evaluation loss excludes the penalty | `FLClient.evaluate` (mu pinned to 0) | matches a penalty-free `model.evaluate` to 1e-6 |
| Aggregation is unchanged | `FedProx.aggregate_fit` → `FedAvg.aggregate_fit` | INV-13 still holds: exact example-weighted mean |

Scope limit: the shipped `federated_global_model.h5` / `federated_history.csv` predate this
change and were produced under FedAvg. Until `experiments/run_federated.py` is re-run, no
production number demonstrates FedProx. The 1-round smoke run
(`experiments/run_federated_smoke.py`, `outputs/runs/fedprox_smoke_20261205_140248_mu0.01/`)
only proves the path executes; its metrics are not results.

---

## 12. What is *not* proven

| Proposition | Why not |
|---|---|
| "Re-running preprocessing reproduces the shipped parquet" | not re-run (37 s per log, but would overwrite tracked artifacts); every *derived* artifact is consistent with the parquet, which is weaker than bit-reproducibility |
| "The shipped federated model is the product of the shipped 2-client/5-round config" | no matching log exists (`docs/AUDIT.md` M1) |
| "The shipped federated artifacts were produced by the FedProx code path" | they predate it; both `federated_global_model.h5` and `federated_history.csv` are FedAvg outputs, and no full FedProx run has been done |
| "Training is deterministic end-to-end" | only initialization is proven identical; cuDNN/oneDNN reduction order and Ray actor scheduling are not bit-deterministic |
| "Per-round wall-clock is bounded by X" | no profiler trace of the federated run, only total time and per-round log timestamps |

## 13. Invariants worth adding as tests

These are cheap, deterministic, and each one currently has no guard:

1. `len(train_indices) + len(test_indices) == len(parquet)` and
   `intersect1d(...) == 0` — one line, catches any future re-split bug.
2. `len(numeric) + len(onehot) + len(freq) == len(feature_names)` — guards INV-3.
3. `set(classes_) == set(class_mapping.values())` **and** order equality — guards INV-2.
4. `Σ (n_c/n)·w_c ≈ 1` — guards INV-7.
5. `model.output_shape[-1] == len(class_mapping)` — already implicit, never asserted.
6. `required_columns ⊆ raw_csv_header` — guards INV-15 against a schema drift.
7. Every leaf config key appears in the source tree — guards INV-19 and would have caught
   the three dead keys.

Assertion 1 and 3 are the two that would actually have caught a real defect; the rest are
regression insurance.
