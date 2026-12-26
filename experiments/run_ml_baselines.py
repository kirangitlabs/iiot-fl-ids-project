"""Logistic Regression and Random Forest baselines for Edge-IIoTset.

Uses the existing processed dataset, preprocessing artifacts, and saved
``train_final_indices.pkl`` / ``test_indices.pkl`` splits without re-splitting.
Reports the same metrics as ``src.evaluation.metrics.compute_all_metrics`` and
writes results to a fresh timestamped directory under ``outputs/runs/`` without
ever overwriting existing files.

Usage:
    python experiments/run_ml_baselines.py
    python experiments/run_ml_baselines.py --sample 5000
    python experiments/run_ml_baselines.py --sample 5000 --run-dir outputs/runs/ml_trial
"""

import argparse
from datetime import datetime, timezone
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import (
    compute_all_metrics,
    generate_classification_report,
    generate_confusion_matrix,
)
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.utils.run_artifacts import get_commit_hash, get_versions
from src.utils.seed import set_global_seed
from src.utils.splits import resolve_feature_columns


SEED = 42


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
    prefix = "ml_baselines_sample" if is_sample else "ml_baselines"
    candidate = os.path.join(base_dir, f"{prefix}_{timestamp}")
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(base_dir, f"{prefix}_{timestamp}_{suffix}")
        suffix += 1
    return candidate


def _evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    results_dir: str,
    train_time_sec: float,
) -> dict:
    """Evaluate a fitted sklearn classifier using the project's metric helpers."""
    num_classes = len(class_names)
    pred_start = time.time()
    y_pred = model.predict(X_test)
    predict_time_sec = time.time() - pred_start

    metrics = compute_all_metrics(y_test, y_pred, class_names)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        # Align probabilities to full class range [0..num_classes-1] in case a
        # small --sample run did not contain every class during training.
        if probs.shape[1] != num_classes:
            full_probs = np.zeros((probs.shape[0], num_classes), dtype=np.float64)
            for col_idx, cls in enumerate(model.classes_):
                full_probs[:, int(cls)] = probs[:, col_idx]
            probs = full_probs
        metrics["loss"] = float(
            log_loss(y_test, probs, labels=list(range(num_classes)))
        )

    metrics["train_time_sec"] = round(train_time_sec, 4)
    metrics["predict_time_sec"] = round(predict_time_sec, 4)

    report_path = os.path.join(results_dir, f"{name}_classification_report.txt")
    generate_classification_report(y_test, y_pred, class_names, report_path)

    cm_path = os.path.join(results_dir, f"{name}_confusion_matrix.png")
    generate_confusion_matrix(y_test, y_pred, class_names, cm_path)

    return metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Logistic Regression and Random Forest baselines."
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
        help="Optional subsample size per split (train/test) for a quick trial.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional new output directory under outputs/runs/ (must not exist).",
    )
    args = parser.parse_args(argv)

    set_global_seed(SEED)
    config = load_config(args.config)

    artifacts_dir = config["paths"]["artifacts_dir"]
    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )
    runs_base = os.path.join("outputs", "runs")
    run_dir = _make_unique_run_dir(
        runs_base, requested_dir=args.run_dir, is_sample=bool(args.sample)
    )
    os.makedirs(run_dir, exist_ok=False)
    results_dir = os.path.join(run_dir, "results")
    os.makedirs(results_dir, exist_ok=False)

    print(f"Loading processed dataset from '{processed_path}' ...")
    df = read_processed(processed_path)

    train_final_indices = np.asarray(_load_pickle(artifacts_dir, "train_final_indices.pkl"))
    test_indices = np.asarray(_load_pickle(artifacts_dir, "test_indices.pkl"))
    all_feature_columns = _load_pickle(artifacts_dir, "feature_names.pkl")
    label_encoder = _load_pickle(artifacts_dir, "label_encoder.pkl")

    with open(os.path.join(artifacts_dir, "class_mapping.json"), "r", encoding="utf-8") as fh:
        class_mapping = json.load(fh)

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]

    dropped_features = list((config.get("dataset") or {}).get("drop_features") or [])
    feature_columns = resolve_feature_columns(all_feature_columns, dropped_features)

    total_train_available = len(train_final_indices)
    total_test_available = len(test_indices)

    train_idx = _subsample_indices(train_final_indices, args.sample, SEED)
    test_idx = _subsample_indices(test_indices, args.sample, SEED + 1)

    print(
        f"Data loaded — classes={num_classes} | features={len(feature_columns)} | "
        f"train={len(train_idx)}/{total_train_available} | "
        f"test={len(test_idx)}/{total_test_available} | seed={SEED}"
    )

    X_train_3d, y_train_oh = prepare_model_ready_data(
        df, train_idx, feature_columns, label_encoder, num_classes
    )
    X_test_3d, y_test_oh = prepare_model_ready_data(
        df, test_idx, feature_columns, label_encoder, num_classes
    )

    X_train = np.squeeze(X_train_3d, axis=-1)
    X_test = np.squeeze(X_test_3d, axis=-1)
    y_train = np.argmax(y_train_oh, axis=1)
    y_test = np.argmax(y_test_oh, axis=1)

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            random_state=SEED,
            max_iter=1000,
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    all_metrics = {}
    for model_name, model in models.items():
        print(f"\nTraining {model_name} ...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time_sec = time.time() - t0
        print(f"Finished {model_name} training in {train_time_sec:.2f}s")

        metrics = _evaluate_model(
            model_name,
            model,
            X_test,
            y_test,
            class_names,
            results_dir,
            train_time_sec,
        )
        all_metrics[model_name] = metrics
        print(
            f"  accuracy={metrics['accuracy']:.4f} | "
            f"f1_macro={metrics['f1_macro']:.4f} | "
            f"f1_weighted={metrics['f1_weighted']:.4f} | "
            f"loss={metrics['loss']:.4f} | "
            f"predict_time={metrics['predict_time_sec']:.2f}s"
        )

    summary = {
        "seed": SEED,
        "num_classes": num_classes,
        "class_weight": "balanced",
        "num_features": len(feature_columns),
        "sample": args.sample,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "total_train_final_rows": int(total_train_available),
        "total_test_rows": int(total_test_available),
        "git_commit": get_commit_hash(),
        "versions": get_versions(),
        "metrics": all_metrics,
    }

    summary_path = os.path.join(run_dir, "metrics.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nSaved results to '{run_dir}'")


if __name__ == "__main__":
    main()
