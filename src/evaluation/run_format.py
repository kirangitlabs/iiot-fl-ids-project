"""Write one model run in the common SecureNet-IIoT run-folder format.

Every run (centralized or federated) writes the same five artifacts into its
run folder under ``outputs/runs/``:

  - ``config.json``       model, seed, hyperparameters, data version
  - ``history.csv``       per-epoch (or per-round) training/validation scores
  - ``predictions.csv``   true label, predicted label, class probabilities
  - ``metrics.json``      every comparison metric, plus training time
  - ``model.*``           saved model, loadable by the dashboard
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.evaluation.metrics import compute_all_metrics
from src.models.registry import DISPLAY_NAMES, TRAINING_MODE

METRIC_COLUMNS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
]


def make_run_id(result_name: str, seed: int) -> str:
    """Return a sortable, unique run folder name."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{result_name}_seed{int(seed)}_{stamp}"


def save_run_artifacts(
    result_name: str,
    seed: int,
    run_dir: str,
    config: dict,
    history_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    class_names: list,
    training_time_seconds: float,
    save_model_fn,
    model_file: str,
    hyperparameters: dict = None,
    extra: dict = None,
) -> dict:
    """Write every artifact for one finished run and return its metrics.

    Args:
        result_name: One of the six comparison result names.
        seed: Run seed.
        run_dir: Destination folder (created if absent).
        config: Project config used for the run.
        history_df: Per-epoch / per-round history table.
        y_true: True integer labels on the test set.
        y_pred: Predicted integer labels on the test set.
        probabilities: Class probabilities on the test set.
        class_names: Ordered class names.
        training_time_seconds: Wall-clock training seconds.
        save_model_fn: Callable ``(path) -> None`` that saves the model.
        model_file: Filename (e.g. ``model.h5`` or ``model.json``).
        hyperparameters: Hyperparameters recorded in ``config.json``.
        extra: Additional metrics merged into ``metrics.json``.

    Returns:
        dict: The metrics dictionary written to ``metrics.json``.
    """
    os.makedirs(run_dir, exist_ok=True)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    class_names = list(class_names)
    num_classes = len(class_names)

    metrics = compute_all_metrics(y_true, y_pred, class_names)
    metrics.pop("loss", None)
    per_class = f1_score(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    metrics["per_class_f1"] = {
        class_names[i]: float(per_class[i]) for i in range(num_classes)
    }
    metrics["training_time_seconds"] = float(training_time_seconds)

    # ---- history.csv -----------------------------------------------------
    history_path = os.path.join(run_dir, "history.csv")
    history_df.to_csv(history_path, index=False)

    # ---- predictions.csv -------------------------------------------------
    prediction_columns = {
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [class_names[i] for i in y_true],
        "predicted_label": [class_names[i] for i in y_pred],
    }
    probabilities = np.asarray(probabilities, dtype=np.float64)
    for index in range(num_classes):
        prediction_columns[f"prob_{class_names[index]}"] = probabilities[:, index]
    pd.DataFrame(prediction_columns).to_csv(
        os.path.join(run_dir, "predictions.csv"), index=False
    )

    # ---- model file ------------------------------------------------------
    model_path = os.path.join(run_dir, model_file)
    save_model_fn(model_path)

    # ---- metrics.json ----------------------------------------------------
    metrics.update(
        {
            "model": result_name,
            "display_name": DISPLAY_NAMES[result_name],
            "training_mode": TRAINING_MODE[result_name],
            "seed": int(seed),
            "class_names": class_names,
            "num_features": int((extra or {}).get("num_features", 0)),
            "num_classes": num_classes,
            "model_file": model_file,
        }
    )
    if extra:
        metrics.update(extra)
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    # ---- config.json -----------------------------------------------------
    config_payload = {
        "model": result_name,
        "display_name": DISPLAY_NAMES[result_name],
        "training_mode": TRAINING_MODE[result_name],
        "seed": int(seed),
        "hyperparameters": hyperparameters or {},
        "model_file": model_file,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "train_rows": (extra or {}).get("train_rows"),
            "validation_rows": (extra or {}).get("val_rows"),
            "test_rows": (extra or {}).get("test_rows"),
            "num_features": (extra or {}).get("num_features"),
            "num_classes": num_classes,
            "class_names": class_names,
        },
    }
    with open(
        os.path.join(run_dir, "config.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(config_payload, handle, indent=2)

    return metrics
