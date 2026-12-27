"""GRU-only and 1D-CNN deep-learning baselines for Edge-IIoTset.

Reuses the exact same processed dataset, saved train/validation/test indices,
balanced class weights, preprocessing, evaluation metrics, and seed as the
centralized CNN-GRU baseline, without modifying any existing project files.

  - ``cnn1d``:    delegates directly to ``src.models.architectures.build_model``.
  - ``gru_only``: defined locally with the identical shared head and compile
                  settings (``GRU -> Dropout -> Dense -> Dense(out)``).

Usage:
    python experiments/run_dl_baselines.py --sample 5000 --epochs 2
    python experiments/run_dl_baselines.py
"""

import argparse
from datetime import datetime, timezone
import json
import os
import pickle
import sys
import time

import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GRU
from tensorflow.keras.optimizers import Adam

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import (
    compute_all_metrics,
    generate_classification_report,
    generate_confusion_matrix,
)
from src.models.architectures import build_model
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.utils.run_artifacts import get_commit_hash, get_versions
from src.utils.seed import set_global_seed
from src.utils.splits import compute_balanced_class_weights, resolve_feature_columns


def _load_pickle(artifacts_dir: str, filename: str):
    path = os.path.join(artifacts_dir, filename)
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _subsample_indices(indices: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    """Deterministically subsample indices for a quick trial without re-splitting."""
    indices = np.asarray(indices)
    if sample_size is None or sample_size <= 0 or sample_size >= len(indices):
        return indices
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(indices), size=sample_size, replace=False)
    return indices[np.sort(chosen)]


def _make_unique_run_dir(base_dir: str, requested_dir: str = None, is_sample: bool = False) -> str:
    """Return a fresh directory path under outputs/runs/ that does not already exist."""
    if requested_dir is not None:
        if os.path.exists(requested_dir):
            raise FileExistsError(
                f"Refusing to overwrite existing run directory: '{requested_dir}'"
            )
        return requested_dir

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = "dl_baselines_sample" if is_sample else "dl_baselines"
    candidate = os.path.join(base_dir, f"{prefix}_{timestamp}")
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(base_dir, f"{prefix}_{timestamp}_{suffix}")
        suffix += 1
    return candidate


def build_gru_only(input_shape, num_classes: int, model_config: dict, training_config: dict):
    """Build and compile a GRU-only model using the shared config head."""
    model = Sequential(
        [
            GRU(
                units=model_config["gru_units"],
                return_sequences=False,
                input_shape=input_shape,
            ),
            Dropout(rate=model_config["dropout_rate"]),
            Dense(
                units=model_config["dense_units"],
                activation=model_config["dense_activation"],
            ),
            Dense(
                units=num_classes,
                activation=model_config["output_activation"],
            ),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=training_config["learning_rate"]),
        loss=training_config["loss"],
        metrics=["accuracy"],
    )
    return model


def _build_baseline(name: str, input_shape, num_classes: int, config: dict):
    if name == "cnn1d":
        return build_model(
            "cnn1d",
            input_shape=input_shape,
            num_classes=num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )
    if name == "gru_only":
        return build_gru_only(
            input_shape=input_shape,
            num_classes=num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )
    raise ValueError(f"Unknown baseline '{name}'.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Run GRU-only and 1D-CNN centralized baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional subsample size per split for a quick trial.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override (defaults to training.centralized_epochs).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional new output directory under outputs/runs/ (must not exist).",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seed = int(config["seed"])
    set_global_seed(seed)

    artifacts_dir = config["paths"]["artifacts_dir"]
    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )

    runs_base = os.path.join("outputs", "runs")
    run_dir = _make_unique_run_dir(
        runs_base, requested_dir=args.run_dir, is_sample=bool(args.sample)
    )
    models_dir = os.path.join(run_dir, "models")
    results_dir = os.path.join(run_dir, "results")
    os.makedirs(models_dir, exist_ok=False)
    os.makedirs(results_dir, exist_ok=False)

    print(f"Loading processed dataset from '{processed_path}' ...")
    df = read_processed(processed_path)

    train_final_indices = np.asarray(_load_pickle(artifacts_dir, "train_final_indices.pkl"))
    validation_indices = np.asarray(_load_pickle(artifacts_dir, "validation_indices.pkl"))
    test_indices = np.asarray(_load_pickle(artifacts_dir, "test_indices.pkl"))
    all_feature_columns = _load_pickle(artifacts_dir, "feature_names.pkl")
    label_encoder = _load_pickle(artifacts_dir, "label_encoder.pkl")

    with open(os.path.join(artifacts_dir, "class_mapping.json"), "r", encoding="utf-8") as fh:
        class_mapping = json.load(fh)

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]

    dropped_features = list((config.get("dataset") or {}).get("drop_features") or [])
    feature_columns = resolve_feature_columns(all_feature_columns, dropped_features)
    num_features = len(feature_columns)

    total_train_available = len(train_final_indices)
    total_val_available = len(validation_indices)
    total_test_available = len(test_indices)

    train_idx = _subsample_indices(train_final_indices, args.sample, seed)
    val_idx = _subsample_indices(validation_indices, args.sample, seed + 1)
    test_idx = _subsample_indices(test_indices, args.sample, seed + 2)

    training_cfg = config["training"]
    epochs = int(args.epochs) if args.epochs is not None else int(training_cfg["centralized_epochs"])
    batch_size = int(training_cfg["batch_size"])
    use_class_weights = bool(training_cfg.get("use_class_weights", True))

    print(
        f"Data loaded — classes={num_classes} | features={num_features} | "
        f"train={len(train_idx)}/{total_train_available} | "
        f"val={len(val_idx)}/{total_val_available} | "
        f"test={len(test_idx)}/{total_test_available} | "
        f"epochs={epochs} | batch_size={batch_size} | seed={seed}"
    )

    X_train, y_train = prepare_model_ready_data(
        df, train_idx, feature_columns, label_encoder, num_classes
    )
    X_val, y_val = prepare_model_ready_data(
        df, val_idx, feature_columns, label_encoder, num_classes
    )
    X_test, y_test = prepare_model_ready_data(
        df, test_idx, feature_columns, label_encoder, num_classes
    )

    class_weights = None
    if use_class_weights:
        y_train_int = np.argmax(y_train, axis=1)
        class_weights = compute_balanced_class_weights(y_train_int, num_classes)
        # For small --sample trials that omit a very rare class, fill missing keys
        for cls_id in range(num_classes):
            class_weights.setdefault(cls_id, 1.0)

    y_test_int = np.argmax(y_test, axis=1)
    all_metrics = {}

    for name in ("cnn1d", "gru_only"):
        print(f"\nBuilding and training {name} ...")
        set_global_seed(seed)
        model = _build_baseline(name, (num_features, 1), num_classes, config)
        param_count = int(model.count_params())

        best_path = os.path.join(models_dir, f"{name}_best_model.h5")
        callbacks = [
            EarlyStopping(
                monitor=training_cfg["early_stopping_monitor"],
                patience=training_cfg["early_stopping_patience"],
                restore_best_weights=True,
            ),
            ModelCheckpoint(
                filepath=best_path,
                monitor=training_cfg["early_stopping_monitor"],
                save_best_only=True,
            ),
        ]

        t0 = time.time()
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=2,
        )
        train_time_sec = time.time() - t0
        epochs_run = len(history.history.get("loss", []))
        print(f"Finished {name} ({epochs_run} epochs) in {train_time_sec:.2f}s (params={param_count})")

        test_loss, _ = model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
        pred_t0 = time.time()
        probs = model.predict(X_test, batch_size=batch_size, verbose=0)
        predict_time_sec = time.time() - pred_t0
        y_pred_int = np.argmax(probs, axis=1)

        metrics = compute_all_metrics(y_test_int, y_pred_int, class_names)
        metrics["loss"] = float(test_loss)
        metrics["train_time_sec"] = round(train_time_sec, 4)
        metrics["predict_time_sec"] = round(predict_time_sec, 4)
        metrics["epochs_run"] = epochs_run
        metrics["param_count"] = param_count
        all_metrics[name] = metrics

        generate_classification_report(
            y_test_int,
            y_pred_int,
            class_names,
            os.path.join(results_dir, f"{name}_classification_report.txt"),
        )
        generate_confusion_matrix(
            y_test_int,
            y_pred_int,
            class_names,
            os.path.join(results_dir, f"{name}_confusion_matrix.png"),
        )

        print(
            f"  accuracy={metrics['accuracy']:.4f} | "
            f"f1_macro={metrics['f1_macro']:.4f} | "
            f"f1_weighted={metrics['f1_weighted']:.4f} | "
            f"loss={metrics['loss']:.4f} | "
            f"predict_time={metrics['predict_time_sec']:.2f}s"
        )

        # Persist results immediately after each model finishes
        with open(os.path.join(results_dir, f"{name}_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

        summary = {
            "seed": seed,
            "num_classes": num_classes,
            "num_features": num_features,
            "use_class_weights": use_class_weights,
            "batch_size": batch_size,
            "epochs": epochs,
            "sample": args.sample,
            "train_rows": int(len(train_idx)),
            "val_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "total_train_final_rows": int(total_train_available),
            "total_val_rows": int(total_val_available),
            "total_test_rows": int(total_test_available),
            "git_commit": get_commit_hash(),
            "versions": get_versions(),
            "metrics": all_metrics,
        }
        with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  Saved weights and metrics for {name} to '{run_dir}'")

    print(f"\nAll DL baselines finished. Results saved to '{run_dir}'")


if __name__ == "__main__":
    main()
