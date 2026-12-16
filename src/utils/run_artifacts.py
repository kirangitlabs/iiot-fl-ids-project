"""Timestamped run-bundle helpers: provenance, versions, test metrics.

Every Phase 3 run (centralized for any of the five architectures, and
federated CNN-GRU under FedAvg or FedProx) writes into a fresh
timestamped folder holding: the config snapshot, git commit hash,
library versions, history, model, test metrics, the per-class report,
the confusion matrix (PNG + CSV), training time, and prediction
latency. This module owns the shared pieces of that bundle so the
centralized and federated paths cannot drift apart.

Nothing here trains. :func:`save_test_evaluation` evaluates a finished
model on the test split exactly once, measures prediction latency over
that same pass, and persists the metric files.
"""

import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy
import pandas


def get_commit_hash(repo_dir="."):
    """Return the current git commit hash, or ``"not found"``.

    Returns ``"not found"`` when git is unavailable, the directory is
    not a repository, or the command fails for any reason. Provenance
    must never be invented.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return "not found"
    if result.returncode != 0:
        return "not found"
    commit = result.stdout.strip()
    return commit if commit else "not found"


def get_versions():
    """Return a JSON-safe dict of runtime versions.

    Keys: ``python``, ``tensorflow``, ``numpy``, ``pandas``,
    ``scikit-learn``, ``flwr``. A library that cannot be imported is
    reported as ``"not found"`` rather than raising.
    """
    versions = {"python": sys.version.split()[0]}
    for module_name, key in (
        ("tensorflow", "tensorflow"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("flwr", "flwr"),
    ):
        try:
            module = __import__(module_name)
            versions[key] = str(getattr(module, "__version__", "not found"))
        except Exception:  # noqa: BLE001 - report, never crash a saved run
            versions[key] = "not found"
    return versions


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, numpy.integer):
        return int(value)
    if isinstance(value, numpy.floating):
        return float(value)
    return str(value)


def sanitize_config(config):
    """Return a JSON-safe deep copy of a config dict for a run manifest.

    The federated runtime block holds live objects (a fitted
    ``LabelEncoder``, dataframes) that cannot be serialised; it is
    dropped. Everything else is converted recursively so
    ``json.dump`` always succeeds.
    """
    snapshot = copy.deepcopy(config or {})
    snapshot.pop("runtime", None)
    return _json_safe(snapshot)


def create_timestamped_run_dir(base_dir, label):
    """Create and return ``<base_dir>/<label>_<YYYYmmdd_HHMMSS>``.

    Raises:
        FileExistsError: If that exact timestamped folder already
            exists, so a run is never silently merged into another.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"{label}_{timestamp}")
    if os.path.exists(run_dir):
        raise FileExistsError(
            f"Run directory '{run_dir}' already exists. Use a new "
            f"--run-dir or wait for the next second."
        )
    os.makedirs(run_dir)
    return run_dir


def write_run_manifest(run_dir, manifest):
    """Write ``run_manifest.json`` into ``run_dir`` and return its path."""
    os.makedirs(run_dir, exist_ok=True)
    manifest_path = os.path.join(run_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(manifest), handle, indent=2)
    return manifest_path


def save_test_evaluation(
    model,
    X_test,
    y_test,
    class_names,
    results_dir,
    training_time_seconds=None,
    batch_size=32,
):
    """Evaluate once on the test split and persist the metric bundle.

    ``loss`` comes from ``model.evaluate`` (never recomputed).
    Accuracy / macro / weighted metrics and the per-class table come
    from the project's single metric functions. Prediction latency is
    the wall-clock of one ``model.predict`` pass divided by the number
    of samples, in milliseconds.

    Writes into ``results_dir``: ``metrics.json``,
    ``classification_report.txt``, ``confusion_matrix.png`` and
    ``confusion_matrix.csv``.

    Returns:
        dict: The metrics dict exactly as written to ``metrics.json``
            (JSON-safe scalars plus a ``per_class`` mapping).
    """
    from sklearn.metrics import precision_recall_fscore_support

    from src.evaluation.metrics import (
        compute_all_metrics,
        generate_classification_report,
        generate_confusion_matrix,
    )

    os.makedirs(results_dir, exist_ok=True)

    loss, _accuracy = model.evaluate(
        X_test, y_test, batch_size=batch_size, verbose=0
    )

    start = time.time()
    probabilities = model.predict(X_test, batch_size=batch_size, verbose=0)
    inference_time_seconds = float(time.time() - start)

    y_true = numpy.argmax(y_test, axis=1)
    y_pred = numpy.argmax(probabilities, axis=1)

    metrics = compute_all_metrics(y_true, y_pred, list(class_names))
    metrics["loss"] = float(loss)
    metrics["training_time_seconds"] = (
        float(training_time_seconds)
        if training_time_seconds is not None
        else None
    )
    metrics["inference_time_seconds"] = inference_time_seconds
    num_samples = int(len(X_test))
    metrics["prediction_latency_ms_per_sample"] = float(
        inference_time_seconds / max(num_samples, 1) * 1000.0
    )
    metrics["num_test_samples"] = num_samples
    metrics["parameter_count"] = int(model.count_params())

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    metrics["per_class"] = {
        str(name): {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    }

    generate_classification_report(
        y_true,
        y_pred,
        list(class_names),
        os.path.join(results_dir, "classification_report.txt"),
    )
    matrix = generate_confusion_matrix(
        y_true,
        y_pred,
        list(class_names),
        os.path.join(results_dir, "confusion_matrix.png"),
    )
    pandas.DataFrame(
        matrix, index=list(class_names), columns=list(class_names)
    ).to_csv(os.path.join(results_dir, "confusion_matrix.csv"))

    with open(
        os.path.join(results_dir, "metrics.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(_json_safe(metrics), handle, indent=2)

    return metrics
