"""Phase 3 synthetic-data tests.

Covers: the shared stratified train/validation split, shared balanced class
weights, the drop-features config option, the five architecture builders on
one shared config (including CNN-GRU at exactly 35,471 params for the
production shape), shared-validation federated client data preparation, the
server-side validation evaluator, run-artifact saving, and one tiny
centralized training run on synthetic CSV data in a temp folder.

No test reads the real processed dataset and no test trains on real data.
"""

import json
import pickle

import numpy
import pandas
import pytest
from sklearn.preprocessing import LabelEncoder

from src.federated.client_app import prepare_client_data
from src.federated.server_app import make_server_side_evaluate_fn
from src.models.architectures import ARCHITECTURES, build_model
from src.utils.config_loader import load_config
from src.utils.run_artifacts import (
    get_commit_hash,
    get_versions,
    save_test_evaluation,
)
from src.utils.splits import (
    compute_balanced_class_weights,
    make_stratified_validation_split,
    resolve_feature_columns,
)


# ---------------------------------------------------------------------------
# Stratified validation split (seed 42, fraction from config)
# ---------------------------------------------------------------------------

def _indexed_labels():
    indices = numpy.arange(100, dtype=numpy.int64)
    labels = numpy.array(["a"] * 60 + ["b"] * 30 + ["c"] * 10)
    return indices, labels


def test_validation_split_is_stratified_and_disjoint():
    indices, labels = _indexed_labels()
    final_train, validation = make_stratified_validation_split(
        indices, labels, validation_fraction=0.2, seed=42
    )
    assert len(validation) == 20
    assert len(final_train) == 80
    assert set(final_train.tolist()).isdisjoint(validation.tolist())
    assert sorted(
        final_train.tolist() + validation.tolist()
    ) == indices.tolist()
    # Stratified: class proportions preserved (60/30/10 -> val 12/6/2).
    val_labels = labels[numpy.isin(indices, validation)]
    counts = pandas.Series(val_labels).value_counts().to_dict()
    assert counts == {"a": 12, "b": 6, "c": 2}


def test_validation_split_is_deterministic_for_seed_42():
    indices, labels = _indexed_labels()
    first = make_stratified_validation_split(indices, labels, 0.2, 42)
    second = make_stratified_validation_split(indices, labels, 0.2, 42)
    numpy.testing.assert_array_equal(first[0], second[0])
    numpy.testing.assert_array_equal(first[1], second[1])


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_validation_split_rejects_bad_fraction(fraction):
    indices, labels = _indexed_labels()
    with pytest.raises(ValueError):
        make_stratified_validation_split(indices, labels, fraction, 42)


# ---------------------------------------------------------------------------
# One balanced class-weight set from final training labels
# ---------------------------------------------------------------------------

def test_balanced_class_weights_from_training_labels_only():
    y_int = numpy.array([0] * 90 + [1] * 9 + [2] * 1)
    weights = compute_balanced_class_weights(y_int, num_classes=3)
    assert weights[0] == pytest.approx(100 / (3 * 90))
    assert weights[1] == pytest.approx(100 / (3 * 9))
    assert weights[2] == pytest.approx(100 / 3)


# ---------------------------------------------------------------------------
# Drop-features option (default: all features)
# ---------------------------------------------------------------------------

def test_resolve_feature_columns_default_keeps_all():
    assert resolve_feature_columns(["a", "b", "c"]) == ["a", "b", "c"]
    assert resolve_feature_columns(["a", "b", "c"], []) == ["a", "b", "c"]


def test_resolve_feature_columns_drops_named_features():
    assert resolve_feature_columns(["a", "b", "c"], ["b"]) == ["a", "c"]


def test_resolve_feature_columns_rejects_unknown_feature():
    with pytest.raises(ValueError, match="b"):
        resolve_feature_columns(["a", "b"], ["missing_feature"])


# ---------------------------------------------------------------------------
# Production config: Phase 3 keys
# ---------------------------------------------------------------------------

def test_production_config_phase3_keys():
    config = load_config("configs/config.yaml")
    assert config["dataset"]["validation_fraction"] == pytest.approx(0.2)
    assert config["dataset"]["validation_seed"] == 42
    assert config["dataset"]["drop_features"] == []
    assert "validation_split" not in config["training"]
    assert "client_val_split" not in config["federated"]


# ---------------------------------------------------------------------------
# Five architectures, one shared config. CNN-GRU stays at 35,471 params.
# ---------------------------------------------------------------------------

EXPECTED_PARAMS_88_15 = {
    "ann": 13327,
    "cnn1d": 10511,
    "lstm": 27151,
    "cnn_lstm": 43535,
    "cnn_gru": 35471,
}


def test_all_five_architectures_build_on_shared_config():
    config = load_config("configs/config.yaml")
    assert set(ARCHITECTURES) == set(EXPECTED_PARAMS_88_15)
    for architecture in ARCHITECTURES:
        model = build_model(
            architecture,
            input_shape=(88, 1),
            num_classes=15,
            model_config=config["model"],
            training_config=config["training"],
        )
        output = model.predict(
            numpy.zeros((2, 88, 1), dtype="float32"), verbose=0
        )
        assert output.shape == (2, 15)
        assert model.count_params() == EXPECTED_PARAMS_88_15[architecture]


def test_build_model_rejects_unknown_architecture():
    config = load_config("configs/config.yaml")
    with pytest.raises(ValueError, match="architecture"):
        build_model(
            "transformer",
            input_shape=(88, 1),
            num_classes=15,
            model_config=config["model"],
            training_config=config["training"],
        )


# ---------------------------------------------------------------------------
# Federated client data: no local holdout, shared validation + shared weights
# ---------------------------------------------------------------------------

def _client_config():
    feature_columns = ["f0", "f1", "f2"]
    label_encoder = LabelEncoder().fit(["DDoS", "Normal", "Scan"])
    shard = pandas.DataFrame(
        {
            "f0": numpy.arange(30, dtype=float),
            "f1": numpy.arange(30, dtype=float),
            "f2": numpy.arange(30, dtype=float),
            "label": [["DDoS", "Normal", "Scan"][i % 3] for i in range(30)],
        }
    )
    validation = shard.iloc[:12].copy()
    return shard, validation, {
        "seed": 42,
        "model": {
            "conv_filters": 4,
            "conv_kernel_size": 3,
            "conv_padding": "same",
            "conv_activation": "relu",
            "pool_size": 2,
            "gru_units": 4,
            "gru_return_sequences": False,
            "dropout_rate": 0.1,
            "dense_units": 8,
            "dense_activation": "relu",
            "output_activation": "softmax",
        },
        "training": {
            "learning_rate": 0.001,
            "loss": "categorical_crossentropy",
            "batch_size": 4,
            "use_class_weights": True,
        },
        "federated": {"local_epochs": 1},
        "runtime": {
            "feature_columns": feature_columns,
            "label_encoder": label_encoder,
            "num_classes": 3,
            "validation_data": validation,
            "class_weight": {0: 2.0, 1: 3.0, 2: 5.0},
        },
    }


def test_prepare_client_data_uses_all_shard_rows_and_shared_validation():
    shard, validation, config = _client_config()
    prepared = prepare_client_data(0, shard, config)
    # No extra client holdout: every shard row trains.
    assert prepared.num_train_examples == len(shard)
    assert prepared.X_train.shape[0] == len(shard)
    # Shared validation set, identical for every client.
    assert prepared.num_validation_examples == len(validation)
    assert prepared.X_validation.shape[0] == len(validation)
    # One shared class-weight set supplied by the orchestrator wins.
    assert prepared.class_weight == {0: 2.0, 1: 3.0, 2: 5.0}


def test_server_evaluate_fn_scores_shared_validation():
    _, validation, config = _client_config()
    config["model"].update({"conv_filters": 4, "gru_units": 4, "dense_units": 8})
    import logging

    features = validation[["f0", "f1", "f2"]].to_numpy(dtype="float32")
    x_val = features.reshape(-1, 3, 1)
    y_val = numpy.eye(3, dtype="float32")[
        numpy.arange(len(validation)) % 3
    ]
    model = build_model(
        "cnn_gru", (3, 1), 3, config["model"], config["training"]
    )
    evaluate_fn = make_server_side_evaluate_fn(
        config,
        x_val,
        y_val,
        num_features=3,
        num_classes=3,
        logger=logging.getLogger("test_validation_eval"),
    )
    loss, metrics = evaluate_fn(1, model.get_weights(), {})
    assert loss >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# Run artifacts
# ---------------------------------------------------------------------------

def test_commit_hash_and_versions():
    commit = get_commit_hash()
    assert commit == "not found" or len(commit) == 40
    versions = get_versions()
    assert versions["python"]
    assert versions["tensorflow"]


def test_save_test_evaluation_writes_run_bundle_files(tmp_path):
    config = load_config("configs/config.yaml")
    model = build_model(
        "ann", (6, 1), 3, config["model"], config["training"]
    )
    x_test = numpy.random.RandomState(0).rand(12, 6, 1).astype("float32")
    y_test = numpy.eye(3, dtype="float32")[numpy.arange(12) % 3]
    metrics = save_test_evaluation(
        model,
        x_test,
        y_test,
        class_names=["DDoS", "Normal", "Scan"],
        results_dir=str(tmp_path / "results"),
        training_time_seconds=1.5,
        batch_size=4,
    )
    assert metrics["parameter_count"] == model.count_params()
    assert metrics["prediction_latency_ms_per_sample"] >= 0.0
    assert set(metrics["per_class"]) == {"DDoS", "Normal", "Scan"}
    for name in (
        "metrics.json",
        "classification_report.txt",
        "confusion_matrix.png",
        "confusion_matrix.csv",
    ):
        assert (tmp_path / "results" / name).exists()
    saved = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert saved["f1_macro"] == metrics["f1_macro"]


# ---------------------------------------------------------------------------
# Tiny centralized run on synthetic data, explicit validation_data
# ---------------------------------------------------------------------------

def test_training_source_uses_no_keras_internal_validation_split():
    source = (
        __import__("pathlib").Path("src/centralized/train_baseline.py")
        .read_text(encoding="utf-8")
    )
    # The Keras keyword (with ``=``) must be gone; the helper name
    # ``load_or_make_train_validation_split`` legitimately contains the
    # substring, so match the kwarg form specifically.
    assert "validation_split=" not in source
    assert '["validation_split"]' not in source
    assert "validation_data" in source


def _build_synthetic_artifacts(tmp_path):
    """Write a tiny synthetic dataset plus all preprocessing artifacts."""
    rng = numpy.random.RandomState(7)
    num_rows = 90
    frame = pandas.DataFrame(
        {f"f{i}": rng.rand(num_rows) for i in range(6)}
    )
    labels = [["DDoS", "Normal", "Scan"][i % 3] for i in range(num_rows)]
    frame["label"] = labels

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source_train = numpy.arange(72, dtype=numpy.int64)
    test_indices = numpy.arange(72, 90, dtype=numpy.int64)
    final_train, validation = make_stratified_validation_split(
        source_train, numpy.array(labels)[source_train], 0.25, 42
    )

    def dump(name, obj):
        with open(artifacts / name, "wb") as handle:
            pickle.dump(obj, handle)

    dump("train_indices.pkl", source_train)
    dump("train_final_indices.pkl", final_train)
    dump("validation_indices.pkl", validation)
    dump("test_indices.pkl", test_indices)
    dump("feature_names.pkl", [f"f{i}" for i in range(6)])
    label_encoder = LabelEncoder().fit(["DDoS", "Normal", "Scan"])
    dump("label_encoder.pkl", label_encoder)
    class_mapping = {
        str(i): name for i, name in enumerate(label_encoder.classes_)
    }
    (artifacts / "class_mapping.json").write_text(
        json.dumps(class_mapping), encoding="utf-8"
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame.to_csv(data_dir / "synthetic.csv", index=False)

    config = {
        "seed": 42,
        "paths": {
            "processed_data_dir": str(data_dir),
            "processed_data_file": "synthetic.csv",
            "artifacts_dir": str(artifacts),
            "models_dir": str(tmp_path / "models"),
            "results_dir": str(tmp_path / "results"),
            "logs_dir": str(tmp_path / "logs"),
        },
        "dataset": {
            "validation_fraction": 0.25,
            "validation_seed": 42,
            "drop_features": ["f5"],
        },
        "model": {
            "conv_filters": 4,
            "conv_kernel_size": 3,
            "conv_padding": "same",
            "conv_activation": "relu",
            "pool_size": 2,
            "gru_units": 4,
            "gru_return_sequences": False,
            "lstm_units": 4,
            "dropout_rate": 0.1,
            "dense_units": 8,
            "dense_activation": "relu",
            "output_activation": "softmax",
        },
        "training": {
            "learning_rate": 0.01,
            "loss": "categorical_crossentropy",
            "batch_size": 8,
            "centralized_epochs": 1,
            "early_stopping_monitor": "val_loss",
            "early_stopping_patience": 3,
            "use_class_weights": True,
        },
    }
    return config, final_train, validation


def test_centralized_training_synthetic_run_bundle(tmp_path):
    from src.centralized.train_baseline import train_centralized_model

    config, final_train, validation = _build_synthetic_artifacts(tmp_path)

    run_dir = tmp_path / "run1"
    train_centralized_model(
        config, architecture="ann", run_dir=str(run_dir)
    )

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["architecture"] == "ann"
    assert manifest["num_features"] == 5
    assert manifest["dropped_features"] == ["f5"]
    assert manifest["validation_count"] == len(validation)
    assert manifest["final_train_count"] == len(final_train)
    assert manifest["test_evaluated"] is True
    assert manifest["metrics"] is not None
    assert (run_dir / "models" / "centralized_last_model.h5").exists()
    assert (run_dir / "results" / "metrics.json").exists()
    assert (run_dir / "results" / "classification_report.txt").exists()
    assert (run_dir / "results" / "confusion_matrix.csv").exists()
    history = pandas.read_csv(run_dir / "results" / "centralized_history.csv")
    assert "val_loss" in history.columns
    assert "val_accuracy" in history.columns


def test_centralized_timing_only_skips_test_evaluation(tmp_path):
    from src.centralized.train_baseline import train_centralized_model

    config, final_train, validation = _build_synthetic_artifacts(tmp_path)

    run_dir = tmp_path / "timing_run"
    train_centralized_model(
        config,
        architecture="ann",
        run_dir=str(run_dir),
        evaluate_test=False,
    )

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["test_evaluated"] is False
    assert manifest["timing_only"] is True
    assert manifest["metrics"] is None
    assert manifest["training_time_seconds"] > 0
    assert (run_dir / "results" / "metrics.json").exists() is False
    assert (run_dir / "results" / "confusion_matrix.csv").exists() is False
    assert (run_dir / "results" / "classification_report.txt").exists() is False
    assert (run_dir / "results" / "centralized_history.csv").exists()
    assert (run_dir / "results" / "centralized_training_time.txt").exists()


@pytest.mark.parametrize("mode", ["centralized", "federated"])
def test_run_experiment_forwards_skip_test_eval(monkeypatch, tmp_path, mode):
    import src.centralized.train_baseline as train_baseline
    import src.federated.server_app as server_app
    from experiments import run_experiment

    captured = {}

    def fake_centralized(config, logger, architecture, run_dir,
                         evaluate_test=True):
        captured["evaluate_test"] = evaluate_test
        captured["run_dir"] = run_dir

    def fake_federated(config, logger, run_dir, architecture,
                       evaluate_test=True):
        captured["evaluate_test"] = evaluate_test
        captured["run_dir"] = run_dir

    monkeypatch.setattr(
        train_baseline, "train_centralized_model", fake_centralized
    )
    monkeypatch.setattr(
        server_app, "run_federated_simulation", fake_federated
    )

    run_dir = tmp_path / f"{mode}_run"
    run_experiment.main(
        [
            "--mode", mode,
            "--architecture", "ann",
            "--run-dir", str(run_dir),
            "--skip-test-eval",
        ]
    )
    assert captured["evaluate_test"] is False
    assert captured["run_dir"] == str(run_dir)


@pytest.mark.parametrize(
    "server_cols",
    [
        ("centralized_loss", "centralized_accuracy"),
        ("validation_loss", "validation_accuracy"),
    ],
)
def test_convergence_plot_reads_old_and_new_federated_history(
    tmp_path, server_cols
):
    import pandas as pd

    from src.evaluation.compare_fl_vs_centralized import (
        generate_convergence_plot,
    )

    fed_path = tmp_path / "federated_history.csv"
    cen_path = tmp_path / "centralized_history.csv"
    out_path = tmp_path / "convergence_plot.png"

    pd.DataFrame(
        {
            "round": [1, 2],
            "aggregated_loss": [0.8, 0.4],
            "aggregated_accuracy": [0.7, 0.85],
            server_cols[0]: [0.79, 0.39],
            server_cols[1]: [0.71, 0.86],
        }
    ).to_csv(fed_path, index=False)
    pd.DataFrame(
        {
            "epoch": [1, 2],
            "loss": [0.9, 0.5],
            "accuracy": [0.65, 0.82],
            "val_loss": [0.85, 0.45],
            "val_accuracy": [0.68, 0.84],
        }
    ).to_csv(cen_path, index=False)

    generate_convergence_plot(str(fed_path), str(cen_path), str(out_path))
    assert out_path.exists()
    assert out_path.stat().st_size > 0
