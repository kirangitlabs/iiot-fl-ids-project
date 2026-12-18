"""Tests for the SecureNet-IIoT five-model comparison additions.

Covers the frozen split and class weights, the comparison table / graphs,
the XGBoost adapter, and (when TensorFlow is installed) the Keras adapters.
No real dataset is used: fixtures are synthetic.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from src.preprocessing.freeze_split import (
    freeze_split,
    load_class_weights,
    load_frozen_split,
)
from src.evaluation.compare_models import run_comparison


def _make_frozen_fixture(tmp_path):
    """Create a tiny processed dataset and preprocessing artifacts."""
    rng = np.random.RandomState(0)
    labels_pool = ["Normal", "DDoS", "MITM"]
    rows = []
    for index in range(300):
        rows.append(
            {
                "f1": rng.rand(),
                "f2": rng.rand(),
                "label": labels_pool[index % 3],
            }
        )
    df = pd.DataFrame(rows)

    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir()
    artifacts_dir.mkdir()
    df.to_parquet(processed_dir / "processed.parquet", index=False)

    train_indices = np.arange(0, 240)
    test_indices = np.arange(240, 300)
    label_encoder = LabelEncoder().fit(labels_pool)
    class_mapping = {str(i): c for i, c in enumerate(label_encoder.classes_)}

    for name, obj in (
        ("train_indices.pkl", train_indices),
        ("test_indices.pkl", test_indices),
        ("label_encoder.pkl", label_encoder),
        ("feature_names.pkl", ["f1", "f2"]),
    ):
        with open(artifacts_dir / name, "wb") as handle:
            pickle.dump(obj, handle)
    with open(artifacts_dir / "class_mapping.json", "w", encoding="utf-8") as fh:
        json.dump(class_mapping, fh)

    config = {
        "seed": 42,
        "paths": {
            "processed_data_dir": str(processed_dir),
            "processed_data_file": "processed.parquet",
            "artifacts_dir": str(artifacts_dir),
        },
        "experiment": {"validation_size": 0.2},
    }
    return config, df


def test_freeze_split_writes_disjoint_split_and_weights(tmp_path):
    config, df = _make_frozen_fixture(tmp_path)
    summary = freeze_split(config)

    train, val, test = load_frozen_split(config)
    assert summary["train_rows"] == len(train)
    assert summary["validation_rows"] == len(val)
    assert summary["test_rows"] == len(test)
    assert len(train) + len(val) == 240
    assert set(train).isdisjoint(set(val))
    assert set(train).isdisjoint(set(test))
    assert set(val).isdisjoint(set(test))
    # Stratified: every class is present in the validation split.
    assert set(df.loc[val, "label"]) == {"Normal", "DDoS", "MITM"}

    weights = load_class_weights(config)
    assert len(weights) == 3
    assert all(weight > 0 for weight in weights.values())


def test_freeze_split_is_reproducible(tmp_path):
    config, _ = _make_frozen_fixture(tmp_path)
    freeze_split(config)
    first = load_frozen_split(config)
    freeze_split(config)
    second = load_frozen_split(config)
    for left, right in zip(first, second):
        assert np.array_equal(left, right)


def _write_fake_run(runs_dir, model, seed, f1_macro, timestamp="20260101-000000"):
    run_dir = os.path.join(runs_dir, f"{model}_seed{seed}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    class_names = ["Normal", "DDoS", "MITM"]
    metrics = {
        "model": model,
        "display_name": model,
        "training_mode": "centralized",
        "seed": seed,
        "accuracy": 0.9,
        "precision_macro": 0.8,
        "recall_macro": 0.7,
        "f1_macro": f1_macro,
        "precision_weighted": 0.85,
        "recall_weighted": 0.9,
        "f1_weighted": 0.88,
        "training_time_seconds": 12.5,
        "class_names": class_names,
        "per_class_f1": {"Normal": 0.99, "DDoS": f1_macro, "MITM": 0.6},
        "num_features": 2,
        "num_classes": 3,
        "model_file": "model.h5",
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh)
    pd.DataFrame(
        {
            "y_true": [0, 1, 2, 1],
            "y_pred": [0, 1, 2, 2],
            "true_label": ["Normal", "DDoS", "MITM", "DDoS"],
            "predicted_label": ["Normal", "DDoS", "MITM", "MITM"],
            "prob_Normal": [0.9, 0.1, 0.1, 0.1],
            "prob_DDoS": [0.05, 0.8, 0.1, 0.3],
            "prob_MITM": [0.05, 0.1, 0.8, 0.6],
        }
    ).to_csv(os.path.join(run_dir, "predictions.csv"), index=False)
    pd.DataFrame({"epoch": [1, 2], "val_loss": [1.0, 0.8], "val_f1_macro": [0.5, 0.7]}).to_csv(
        os.path.join(run_dir, "history.csv"), index=False
    )
    return run_dir


def test_compare_models_table_and_graphs(tmp_path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "comparison"
    _write_fake_run(str(runs_dir), "mlp", 42, 0.7)
    _write_fake_run(str(runs_dir), "cnn_gru", 42, 0.8)
    _write_fake_run(str(runs_dir), "cnn_gru_federated", 42, 0.75)

    result = run_comparison(str(runs_dir), str(output_dir), seed=42)
    table = result["table"]
    assert len(table) == 6
    assert set(result["runs_found"]) == {"mlp", "cnn_gru", "cnn_gru_federated"}
    assert "xgboost" in result["missing"]

    csv = pd.read_csv(output_dir / "comparison_table.csv")
    assert list(csv["Result"])[0] == "CNN-GRU federated"
    assert csv.loc[csv["Result"] == "MLP", "Macro F1"].iloc[0] == "0.7000"
    assert csv.loc[csv["Result"] == "XGBoost", "Macro F1"].iloc[0] == "not run"

    markdown = (output_dir / "comparison_table.md").read_text(encoding="utf-8")
    assert "**0.8000**" in markdown  # best macro-F1 highlighted
    html = (output_dir / "comparison_table.html").read_text(encoding="utf-8")
    assert "not run" in html
    assert (output_dir / "grouped_metrics_bar.png").is_file()
    assert (output_dir / "per_class_f1_heatmap.png").is_file()
    assert (output_dir / "training_curves.png").is_file()
    assert (output_dir / "gap_federated_vs_centralized.png").is_file()
    assert (output_dir / "training_time_bar.png").is_file()
    assert (output_dir / "confusion_matrix_mlp.png").is_file()


def test_compare_models_handles_no_runs(tmp_path):
    result = run_comparison(str(tmp_path / "runs"), str(tmp_path / "out"), seed=42)
    assert result["runs_found"] == []
    assert len(result["missing"]) == 6
    assert (tmp_path / "out" / "comparison_table.csv").is_file()


def test_xgboost_adapter_fit_predict_save(tmp_path):
    xgboost = pytest.importorskip("xgboost")
    from src.models.xgboost_model import XGBoostAdapter

    rng = np.random.RandomState(1)
    X_train = rng.rand(120, 4, 1).astype(np.float32)
    y_train = rng.randint(0, 3, 120)
    X_val = rng.rand(40, 4, 1).astype(np.float32)
    y_val = rng.randint(0, 3, 40)
    X_test = rng.rand(15, 4, 1).astype(np.float32)

    adapter = XGBoostAdapter(
        num_classes=3,
        model_config={
            "n_estimators": 5,
            "max_depth": 2,
            "learning_rate": 0.3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "early_stopping_rounds": 2,
            "tree_method": "hist",
            "n_jobs": 1,
        },
        seed=42,
        num_features=4,
    )
    history = adapter.fit(
        X_train, y_train, X_val, y_val, class_weight={0: 1.0, 1: 2.0, 2: 3.0}
    )
    assert {"epoch", "val_loss", "val_f1_macro"} <= set(history.columns)
    assert len(history) >= 1
    probabilities = adapter.predict_proba(X_test)
    assert probabilities.shape == (15, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4)
    assert adapter.predict(X_test).shape == (15,)

    path = str(tmp_path / "model.json")
    adapter.save(path)
    from src.models.xgboost_model import XGBoostPredictor

    predictor = XGBoostPredictor.load(path, 3)
    assert predictor.predict_proba(X_test).shape == (15, 3)


def test_keras_adapters_fit_and_predict():
    pytest.importorskip("tensorflow")
    from src.models.registry import build_adapter
    from src.utils.config_loader import load_config

    config = load_config("configs/config.yaml")
    rng = np.random.RandomState(2)
    X_train = rng.rand(40, 6, 1).astype(np.float32)
    y_train = rng.randint(0, 3, 40)
    X_val = rng.rand(15, 6, 1).astype(np.float32)
    y_val = rng.randint(0, 3, 15)
    X_test = rng.rand(7, 6, 1).astype(np.float32)

    for name in ("mlp", "cnn1d", "lstm", "cnn_gru"):
        adapter = build_adapter(name, 6, 3, config, seed=42)
        adapter.max_epochs = 1
        history = adapter.fit(X_train, y_train, X_val, y_val)
        assert "val_f1_macro" in history.columns
        probabilities = adapter.predict_proba(X_test)
        assert probabilities.shape == (7, 3)
        assert adapter.predict(X_test).shape == (7,)
