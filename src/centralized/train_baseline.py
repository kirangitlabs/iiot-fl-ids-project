"""Centralized CNN-GRU baseline training for the IIoT Federated IDS project.

Owns the centralized training path (SDS Section 14.7): trains one of the
five Phase 3 architectures (default: the frozen CNN-GRU) on the final
training rows and persists every centralized artifact named in SDS
Section 9.

Phase 3 changes:
  - Validation is explicit: ``validation_data`` built from the shared
    saved validation indices (``src.utils.splits``), exactly the rows
    the federated runs validate on. No Keras-internal split fraction.
  - One balanced class-weight set computed from the final training
    labels here is the same dict every architecture and both federated
    runs use.
  - ``dataset.drop_features`` can drop named features for one ablation
    run (default: all features).
  - With ``run_dir`` set, artifacts go to a fresh timestamped run folder
    together with a ``run_manifest.json`` bundle (config, commit,
    versions, metrics, per-class report, confusion matrix, latency) via
    ``src.utils.run_artifacts``. Without it, the canonical
    ``outputs/models`` + ``outputs/results`` layout is unchanged.

Ownership and reuse rules:
  - The model is built exclusively via
    ``src.models.architectures.build_model`` (CNN-GRU delegates to the
    frozen ``build_cnn_gru`` unchanged).
  - Tensors are built exclusively via ``prepare_model_ready_data``; the
    reshape/one-hot logic is never reimplemented here.
  - ``num_classes`` is derived at runtime as ``len(class_mapping)``.
  - ``centralized_best_model.h5`` (lowest ``val_loss``) is the only centralized
    model downstream code reads; ``centralized_last_model.h5`` is audit-only.
  - ``time.time()`` wraps only the ``.fit()`` call — never surrounding I/O,
    artifact persistence, or diagram generation.
"""

import json
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.models.architectures import build_model, normalize_architecture
from src.models.cnn_gru import (
    get_model_summary_string,
    save_model_architecture_diagram,
)
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.dataio import read_processed
from src.utils.run_artifacts import (
    get_commit_hash,
    get_versions,
    sanitize_config,
    save_test_evaluation,
    write_run_manifest,
)
from src.utils.splits import (
    compute_balanced_class_weights,
    load_or_make_train_validation_split,
    resolve_feature_columns,
)



def train_centralized_model(
    config: dict,
    logger: logging.Logger = None,
    architecture: str = "cnn_gru",
    run_dir: str = None,
    evaluate_test: bool = True,
) -> None:
    """Train the centralized baseline and persist all artifacts.

    Trains with ``EarlyStopping`` + ``ModelCheckpoint``, times only ``.fit()``,
    and writes the best/last models, model summary, architecture diagram,
    per-epoch history CSV, and training-time file (SDS Section 14.7).
    Validation rows are passed explicitly as ``validation_data`` from the
    shared saved validation indices.

    Args:
        config: Fully loaded config dict from ``load_config()``.
        logger: Optional logger from ``experiments/run_centralized.py``.
            Modules under ``src/`` never construct their own log file (SDS
            Section 13), so omitting it yields a handler-less logger rather
            than a new log file.
        architecture: One of the five Phase 3 architectures. Only the
            architecture differs between compared runs.
        run_dir: Optional fresh timestamped run folder. When given,
            artifacts go to ``<run_dir>/models`` and ``<run_dir>/results``
            plus a ``run_manifest.json`` bundle, and an existing best
            model there is never overwritten. When omitted, the canonical
            ``paths.models_dir`` / ``paths.results_dir`` are used.
        evaluate_test: When ``False``, skip test-tensor preparation and
            the held-out test evaluation entirely. Used only for
            timing-only runs (e.g. one-epoch GPU timing); no test metrics
            are produced. Defaults to ``True``.

    Raises:
        FileExistsError: If ``run_dir`` already holds a centralized model.
        Propagates any Keras training or I/O exception after logging the full
        stack trace at ERROR level.
    """
    architecture = normalize_architecture(architecture)
    if logger is None:
        logger = logging.getLogger("centralized_training")

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        if run_dir:
            models_dir = os.path.join(run_dir, "models")
            results_dir = os.path.join(run_dir, "results")
            existing_best = os.path.join(
                models_dir, "centralized_best_model.h5"
            )
            if os.path.exists(existing_best):
                raise FileExistsError(
                    f"Refusing to overwrite the existing centralized "
                    f"model at '{existing_best}'. Use a new run directory."
                )
        else:
            models_dir = config["paths"]["models_dir"]
            results_dir = config["paths"]["results_dir"]

        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        logger.info("=== train_centralized_model starting ===")
        logger.info(
            "Training config summary — architecture=%s | epochs=%s | "
            "batch_size=%s | learning_rate=%s | loss=%s | "
            "early_stopping_monitor=%s | early_stopping_patience=%s | "
            "run_dir=%s",
            architecture,
            config["training"]["centralized_epochs"],
            config["training"]["batch_size"],
            config["training"]["learning_rate"],
            config["training"]["loss"],
            config["training"]["early_stopping_monitor"],
            config["training"]["early_stopping_patience"],
            run_dir or "canonical (outputs/models + outputs/results)",
        )

        # ---- Load processed dataset -------------------------------------
        processed_csv_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )
        logger.info("Loading processed dataset from '%s'", processed_csv_path)
        df = read_processed(processed_csv_path)

        logger.info(
            "Processed dataset loaded: %d rows x %d columns",
            df.shape[0],
            df.shape[1],
        )
        logger.info(
            "Class distribution: %s", df["label"].value_counts().to_dict()
        )

        # ---- Load preprocessing artifacts -------------------------------
        def _load_pickle(filename: str):
            path = os.path.join(artifacts_dir, filename)
            with open(path, "rb") as handle:
                return pickle.load(handle)

        train_indices = _load_pickle("train_indices.pkl")
        test_indices = _load_pickle("test_indices.pkl")
        all_feature_columns = _load_pickle("feature_names.pkl")
        label_encoder = _load_pickle("label_encoder.pkl")

        class_mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
        with open(class_mapping_path, "r", encoding="utf-8") as handle:
            class_mapping = json.load(handle)

        # num_classes is always derived, never hardcoded (SDS Section 6).
        num_classes = len(class_mapping)
        class_names = [
            class_mapping[str(index)] for index in range(num_classes)
        ]

        # Phase 3 feature ablation: drop named features (default: none).
        dropped_features = list(
            (config.get("dataset") or {}).get("drop_features") or []
        )
        feature_columns = resolve_feature_columns(
            all_feature_columns, dropped_features
        )
        num_features = len(feature_columns)

        # Phase 3 shared split: final training rows + shared validation
        # rows, carved out of the existing training indices only. The
        # test indices are loaded unchanged and never enter either set.
        final_train_indices, validation_indices = (
            load_or_make_train_validation_split(
                df, train_indices, artifacts_dir, config
            )
        )
        logger.info(
            "Artifacts loaded — source train=%d rows | final train=%d "
            "rows | validation=%d rows | test=%d rows | features=%d "
            "(dropped=%s) | classes=%d | architecture=%s",
            len(train_indices),
            len(final_train_indices),
            len(validation_indices),
            len(test_indices),
            num_features,
            dropped_features,
            num_classes,
            architecture,
        )

        # ---- Build model-ready tensors (sole owner: prepare_model_ready_data)
        X_train, y_train = prepare_model_ready_data(
            df,
            final_train_indices,
            feature_columns,
            label_encoder,
            num_classes,
        )
        X_validation, y_validation = prepare_model_ready_data(
            df,
            validation_indices,
            feature_columns,
            label_encoder,
            num_classes,
        )
        X_test, y_test = (None, None)
        if evaluate_test:
            X_test, y_test = prepare_model_ready_data(
                df, test_indices, feature_columns, label_encoder, num_classes
            )
        logger.info(
            "Tensors prepared — X_train=%s, y_train=%s, "
            "X_validation=%s, y_validation=%s, X_test=%s, y_test=%s",
            X_train.shape,
            y_train.shape,
            X_validation.shape,
            y_validation.shape,
            getattr(X_test, "shape", "skipped (timing-only)"),
            getattr(y_test, "shape", "skipped (timing-only)"),
        )

        # ---- Build the model (sole owner: build_model) -------------------
        model = build_model(
            architecture,
            input_shape=(num_features, 1),
            num_classes=num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )
        summary_text = get_model_summary_string(model)
        logger.debug("Model summary:\n%s", summary_text)

        # ---- Callbacks ---------------------------------------------------
        best_model_path = os.path.join(models_dir, "centralized_best_model.h5")
        last_model_path = os.path.join(models_dir, "centralized_last_model.h5")

        callbacks = [
            EarlyStopping(
                monitor=config["training"]["early_stopping_monitor"],
                patience=config["training"]["early_stopping_patience"],
                restore_best_weights=True,
            ),
            ModelCheckpoint(
                filepath=best_model_path,
                monitor=config["training"]["early_stopping_monitor"],
                save_best_only=True,
            ),
        ]

        # ---- Class weights ------------------------------------------------
        # Edge-IIoTset is imbalanced by a factor of ~1600:1 (Normal vs
        # Fingerprinting). Unweighted categorical crossentropy lets the model
        # reach ~96% accuracy while never once predicting the rarest attack
        # classes, because ignoring a 1,001-row class costs 0.045% accuracy.
        # For an IDS, a missed attack class is the failure mode that matters,
        # so the loss is rebalanced by inverse class frequency.
        #
        # Weights are computed from the FINAL TRAINING labels only — the
        # validation split and the test split must not influence any
        # fitted quantity. This exact dict is the one shared set used by
        # all five architectures and both federated runs.
        class_weight = None
        if config["training"].get("use_class_weights", False):
            class_weight = compute_balanced_class_weights(
                np.argmax(y_train, axis=1), num_classes=num_classes
            )
            logger.info(
                "Class weights enabled (balanced, computed on final "
                "training rows only, shared across all runs): %s",
                {
                    class_names[cls]: round(weight, 4)
                    for cls, weight in class_weight.items()
                },
            )
        else:
            logger.warning(
                "Class weights are disabled. With a %d:1 imbalance the model "
                "can score high accuracy while ignoring rare attack classes.",
                int(
                    df["label"].value_counts().max()
                    / max(df["label"].value_counts().min(), 1)
                ),
            )

        # ---- Train (time.time() wraps ONLY the .fit() call) --------------
        logger.info("Starting centralized training ...")
        start_time = time.time()
        history = model.fit(
            X_train,
            y_train,
            epochs=config["training"]["centralized_epochs"],
            batch_size=config["training"]["batch_size"],
            validation_data=(X_validation, y_validation),
            class_weight=class_weight,
            callbacks=callbacks,
        )
        training_time_seconds = time.time() - start_time


        # ---- Per-epoch logging ------------------------------------------
        history_df = pd.DataFrame(history.history)
        history_df.insert(0, "epoch", range(1, len(history_df) + 1))
        for row in history_df.itertuples(index=False):
            logger.info(
                "Epoch %d — loss=%.6f accuracy=%.6f val_loss=%.6f "
                "val_accuracy=%.6f",
                row.epoch,
                row.loss,
                row.accuracy,
                row.val_loss,
                row.val_accuracy,
            )

        best_val_loss = float(history_df["val_loss"].min())
        logger.info(
            "Training complete — epochs_run=%d | total_training_time=%.4f "
            "seconds | best val_loss=%.6f",
            len(history_df),
            training_time_seconds,
            best_val_loss,
        )

        # ---- Persist the last-epoch model (audit-only) -------------------
        # restore_best_weights=True means the in-memory model holds the best
        # weights at this point; it is saved for audit purposes and is never
        # loaded by any downstream evaluation, comparison, or dashboard code.
        model.save(last_model_path)
        logger.info("Saved last model (audit-only) to '%s'", last_model_path)
        logger.info(
            "Best model (lowest val_loss) saved by ModelCheckpoint to '%s'",
            best_model_path,
        )

        # ---- Persist model summary and architecture diagram --------------
        summary_path = os.path.join(models_dir, "centralized_model_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as handle:
            handle.write(summary_text)
        logger.info("Saved model summary to '%s'", summary_path)

        diagram_path = os.path.join(models_dir, "centralized_architecture.png")
        save_model_architecture_diagram(model, diagram_path)
        if os.path.exists(diagram_path):
            logger.info("Saved architecture diagram to '%s'", diagram_path)
        else:
            logger.warning(
                "Architecture diagram was not produced at '%s' "
                "(pydot/graphviz likely unavailable; non-fatal).",
                diagram_path,
            )

        # ---- Persist history CSV ----------------------------------------
        history_csv_path = os.path.join(results_dir, "centralized_history.csv")
        history_df.to_csv(history_csv_path, index=False)
        logger.info(
            "Saved training history (%d rows) to '%s'",
            len(history_df),
            history_csv_path,
        )

        # ---- Persist training time ---------------------------------------
        training_time_path = os.path.join(
            results_dir, "centralized_training_time.txt"
        )
        with open(training_time_path, "w", encoding="utf-8") as handle:
            handle.write(str(training_time_seconds))
        logger.info(
            "Saved training time (%.4f s) to '%s'",
            training_time_seconds,
            training_time_path,
        )

        # ---- Held-out test-set evaluation (logged, not persisted here) ----
        # Milestone 4's validation checks require the achieved test-set
        # accuracy to be logged, so this step is mandatory. It runs only after
        # every artifact above is already safely on disk, so an interruption
        # here can never cost the completed training run.
        #
        # batch_size is passed explicitly from config: Keras would otherwise
        # default to 32, which halves the throughput of this pass for no
        # reason. verbose=1 is deliberate — a silent multi-minute evaluation
        # over 389,090 samples is indistinguishable from a hung process, which
        # invites an interrupt. The progress bar goes to stdout only and never
        # pollutes the log file.
        if not evaluate_test:
            logger.info(
                "Timing-only run: held-out test-set evaluation skipped "
                "(no test tensors prepared, no metrics.json). All training "
                "artifacts above are already saved."
            )
        elif run_dir:
            logger.info(
                "Evaluating on held-out test set — %d samples, "
                "batch_size=%s (~%d batches); this pass is compute-bound "
                "and may take a few minutes. All artifacts above are "
                "already saved.",
                len(X_test),
                config["training"]["batch_size"],
                -(-len(X_test) // config["training"]["batch_size"]),
            )
            # Phase 3 run bundle: one test evaluation, latency measured
            # on that same pass, metrics/report/confusion persisted, and
            # a manifest carrying config + commit + versions.
            test_metrics = save_test_evaluation(
                model,
                X_test,
                y_test,
                class_names=class_names,
                results_dir=results_dir,
                training_time_seconds=training_time_seconds,
                batch_size=config["training"]["batch_size"],
            )
            manifest = {
                "mode": "centralized",
                "architecture": architecture,
                "parameter_count": int(model.count_params()),
                "commit_hash": get_commit_hash(),
                "versions": get_versions(),
                "config": sanitize_config(config),
                "num_features": num_features,
                "feature_columns": feature_columns,
                "dropped_features": dropped_features,
                "source_train_count": int(len(train_indices)),
                "final_train_count": int(len(final_train_indices)),
                "validation_count": int(len(validation_indices)),
                "test_count": int(len(test_indices)),
                "class_names": class_names,
                "class_weight": {
                    str(cls): float(weight)
                    for cls, weight in (class_weight or {}).items()
                },
                "training_time_seconds": float(training_time_seconds),
                "test_evaluated": True,
                "model_file": best_model_path
                if os.path.exists(best_model_path)
                else last_model_path,
                "last_model_file": last_model_path,
                "history_file": history_csv_path,
                "metrics": test_metrics,
            }
            manifest_path = write_run_manifest(run_dir, manifest)
            logger.info(
                "Saved run bundle manifest to '%s' — test loss=%.6f "
                "accuracy=%.6f macro-F1=%.6f latency=%.4f ms/sample",
                manifest_path,
                test_metrics["loss"],
                test_metrics["accuracy"],
                test_metrics["f1_macro"],
                test_metrics["prediction_latency_ms_per_sample"],
            )
        else:
            logger.info(
                "Evaluating on held-out test set — %d samples, "
                "batch_size=%s (~%d batches); this pass is compute-bound "
                "and may take a few minutes. All artifacts above are "
                "already saved.",
                len(X_test),
                config["training"]["batch_size"],
                -(-len(X_test) // config["training"]["batch_size"]),
            )
            eval_start = time.time()
            test_loss, test_accuracy = model.evaluate(
                X_test,
                y_test,
                batch_size=config["training"]["batch_size"],
                verbose=1,
            )
            logger.info(
                "Held-out test-set evaluation — loss=%.6f accuracy=%.6f "
                "(random-guess baseline for %d classes ~= %.6f) | "
                "evaluation wall-clock=%.2f seconds",
                test_loss,
                test_accuracy,
                num_classes,
                1.0 / num_classes,
                time.time() - eval_start,
            )
        if run_dir and not evaluate_test:
            manifest = {
                "mode": "centralized",
                "architecture": architecture,
                "parameter_count": int(model.count_params()),
                "commit_hash": get_commit_hash(),
                "versions": get_versions(),
                "config": sanitize_config(config),
                "num_features": num_features,
                "feature_columns": feature_columns,
                "dropped_features": dropped_features,
                "source_train_count": int(len(train_indices)),
                "final_train_count": int(len(final_train_indices)),
                "validation_count": int(len(validation_indices)),
                "test_count": int(len(test_indices)),
                "class_names": class_names,
                "class_weight": {
                    str(cls): float(weight)
                    for cls, weight in (class_weight or {}).items()
                },
                "training_time_seconds": float(training_time_seconds),
                "test_evaluated": False,
                "timing_only": True,
                "model_file": best_model_path
                if os.path.exists(best_model_path)
                else last_model_path,
                "last_model_file": last_model_path,
                "history_file": history_csv_path,
                "metrics": None,
            }
            manifest_path = write_run_manifest(run_dir, manifest)
            logger.info(
                "Saved timing-only run bundle manifest to '%s' (no test "
                "evaluation; training_time_seconds=%.4f)",
                manifest_path,
                training_time_seconds,
            )

        logger.info("=== train_centralized_model complete ===")

    except KeyboardInterrupt:
        # KeyboardInterrupt derives from BaseException, not Exception, so the
        # handler below would never see it. Logging it explicitly means a
        # manual Ctrl+C leaves a visible record instead of a log that simply
        # stops mid-run with no explanation.
        logger.warning(
            "train_centralized_model interrupted by user (KeyboardInterrupt). "
            "Any artifact logged as saved above is complete and valid on disk."
        )
        raise
    except Exception:
        logger.error(
            "train_centralized_model failed — full traceback:", exc_info=True
        )
        raise
