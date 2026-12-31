"""Tests verifying chunked CSV inference matches non-chunked predict_dataframe exactly."""

import io
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.inference.chunked import predict_csv_chunked
from src.inference.predict import (
    InvalidInputError,
    load_inference_artifacts,
    predict_dataframe,
)
from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    fit_categorical_transformer,
)
from src.utils.config_loader import load_config


class _DeterministicModel:
    """Stateless Keras-like stub producing deterministic softmax scores from inputs."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.predict_calls = 0

    def predict(self, X, verbose=0):
        self.predict_calls += 1
        X_arr = np.asarray(X, dtype=np.float32).reshape(len(X), -1)
        scores = np.zeros((len(X), self.num_classes), dtype=np.float32)
        for c in range(self.num_classes):
            # Simple linear combination so predictions depend strictly on feature values.
            weights = np.cos(np.arange(X_arr.shape[1], dtype=np.float32) * (c + 1) * 0.37)
            scores[:, c] = X_arr @ weights + 0.1 * c
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture()
def mini_artifacts() -> dict:
    raw = pd.DataFrame(
        {
            "tcp.dstport": [80.0, 443.0, 1883.0, 22.0],
            "tcp.flags": [2.0, 16.0, 24.0, 2.0],
            "mqtt.msgtype": [0.0, 0.0, 1.0, 3.0],
            "mqtt.len": [0.0, 0.0, 12.0, 24.0],
            "http.request.method": ["GET", "POST", "0", "0"],
            "mqtt.protoname": ["0", "0", "MQTT", "MQTT"],
        }
    )
    numeric_columns = ["tcp.dstport", "tcp.flags", "mqtt.msgtype", "mqtt.len"]
    cat_columns = ["http.request.method", "mqtt.protoname"]
    enc = fit_categorical_transformer(raw, cat_columns, [])
    encoded = apply_categorical_transformer(raw, enc)
    scaler = MinMaxScaler().fit(encoded[numeric_columns])
    class_mapping = {"0": "DDoS_TCP", "1": "Normal", "2": "MITM"}
    return {
        "feature_columns": numeric_columns + list(enc["onehot_feature_names"]),
        "categorical_encoder": enc,
        "scaler": scaler,
        "class_mapping": class_mapping,
        "class_names": [class_mapping[str(i)] for i in range(3)],
        "num_classes": 3,
        "numeric_columns": numeric_columns,
        "normal_class_value": "Normal",
    }


def _assert_reports_match(chunk_res, chunk_rep, full_res, full_rep):
    # 1. Per-row predictions & exact original 1-based row numbers.
    pd.testing.assert_frame_equal(chunk_res, full_res, atol=1e-6, rtol=1e-6)

    # 2. Top-level counts & skipped row numbers.
    assert chunk_rep["status"] == full_rep["status"]
    assert chunk_rep["blocked"] == full_rep["blocked"]
    assert chunk_rep["num_input_rows"] == full_rep["num_input_rows"]
    assert chunk_rep["num_valid_rows"] == full_rep["num_valid_rows"]
    assert chunk_rep["num_predicted_rows"] == full_rep["num_predicted_rows"]
    assert chunk_rep["invalid_row_numbers"] == full_rep["invalid_row_numbers"]
    assert np.array_equal(chunk_rep["row_numbers"], full_rep["row_numbers"])
    assert chunk_rep["model_input_shape"] == full_rep["model_input_shape"]

    # 3. Schema report parity.
    cs = chunk_rep["schema_report"]
    fs = full_rep["schema_report"]
    for key in (
        "match_level",
        "matched",
        "mapped_aliases",
        "missing_filled",
        "extra_ignored",
        "empty_columns_excluded",
        "bad_values_per_column",
        "num_expected",
        "num_matched",
        "num_missing",
        "num_extra",
        "low_match_warning",
        "num_sanitized_cells",
        "num_rows_with_sanitized_values",
    ):
        assert cs[key] == fs[key], f"Mismatch in schema_report[{key!r}]"
    assert cs["match_ratio"] == pytest.approx(fs["match_ratio"])
    assert cs["out_of_range_warnings"] == fs["out_of_range_warnings"]

    # 4. Real accuracy evaluation parity.
    ce = chunk_rep["evaluation"]
    fe = full_rep["evaluation"]
    if fe is None:
        assert ce is None
    else:
        assert ce is not None
        assert ce["label_column"] == fe["label_column"]
        assert ce["present_true_labels"] == fe["present_true_labels"]
        assert ce["unknown_labels"] == fe["unknown_labels"]
        assert ce["num_unknown_label_rows"] == fe["num_unknown_label_rows"]
        assert ce["num_skipped_bad_rows"] == fe["num_skipped_bad_rows"]
        assert ce["num_evaluated_rows"] == fe["num_evaluated_rows"]
        if fe["accuracy"] is None:
            assert ce["accuracy"] is None
            assert ce["macro_f1"] is None
            assert ce["confusion_matrix"] is None
        else:
            assert ce["accuracy"] == pytest.approx(fe["accuracy"], abs=1e-12)
            assert ce["macro_f1"] == pytest.approx(fe["macro_f1"], abs=1e-12)
            pd.testing.assert_frame_equal(
                ce["confusion_matrix"], fe["confusion_matrix"]
            )

    # 5. Incident Report parity.
    ci = chunk_rep["incident_report"]
    fi = full_rep["incident_report"]
    assert ci["unreliable"] == fi["unreliable"]
    assert ci["match_level"] == fi["match_level"]
    assert ci["total_predicted_rows"] == fi["total_predicted_rows"]
    assert ci["total_predicted_attacks"] == fi["total_predicted_attacks"]
    assert len(ci["entries"]) == len(fi["entries"])
    for c_ent, f_ent in zip(ci["entries"], fi["entries"]):
        for key in (
            "predicted_attack",
            "severity",
            "row_count",
            "top_source_ips",
            "top_target_ips",
            "first_seen",
            "last_seen",
            "meaning",
            "precautions",
        ):
            assert c_ent[key] == f_ent[key], f"Mismatch in incident entry[{key!r}]"
        assert c_ent["share_of_attacks"] == pytest.approx(f_ent["share_of_attacks"])
        assert c_ent["avg_confidence"] == pytest.approx(f_ent["avg_confidence"], abs=1e-6)


def test_chunked_matches_full_exact_with_bad_rows_labels_and_incident_report(
    mini_artifacts, tmp_path
):
    # 12 rows split across chunks of 3 (4 chunks).
    # Includes:
    # - Bad rows (>50% non-numeric) in chunk 1 (row 2) and chunk 3 (row 8)
    # - Partially bad row (<=50% bad) sanitized to 0 (row 5)
    # - Out-of-range numeric value (row 11)
    # - Unknown & blank Attack_type labels
    # - Earliest timestamp placed in LAST chunk and latest in FIRST chunk
    rows = [
        [80, 2, 0, 0, "GET", "0", " Normal ", "10.0.0.1", "10.0.0.2", "0.0.0.0", "0.0.0.0", "2026-12-31 12:00:00"],
        ["bad", "bad", "bad", 0, "GET", "0", "DDoS_TCP", "10.0.0.9", "10.0.0.2", "0.0.0.0", "0.0.0.0", "2026-12-31 11:00:00"],
        [443, 16, 1, 12, "POST", "MQTT", "DDoS_TCP", "10.0.0.3", "10.0.0.4", "0.0.0.0", "0.0.0.0", "2026-12-31 10:30:00"],
        [1883, 24, 3, 24, "0", "MQTT", "MITM", "0.0.0.0", "10.0.0.5", "192.168.1.10", "0.0.0.0", "2026-12-31 09:00:00"],
        ["bad", 2, 0, 0, "GET", "0", "UnknownAttack", "10.0.0.3", "10.0.0.4", "0.0.0.0", "0.0.0.0", "2026-12-31 10:00:00"],
        [22, 2, 0, 0, "0", "0", "", "10.0.0.6", "10.0.0.7", "0.0.0.0", "0.0.0.0", "2026-12-31 08:30:00"],
        [80, 16, 1, 12, "GET", "MQTT", "DDoS_TCP", "10.0.0.3", "10.0.0.4", "0.0.0.0", "0.0.0.0", "2026-12-31 07:45:00"],
        ["bad", "inf", "bad", "nan", "0", "0", "MITM", "10.0.0.8", "10.0.0.9", "0.0.0.0", "0.0.0.0", "2026-12-31 07:00:00"],
        [443, 2, 0, 0, "POST", "0", "Normal", "10.0.0.1", "10.0.0.2", "0.0.0.0", "0.0.0.0", "2026-12-31 06:00:00"],
        [1883, 24, 1, 12, "0", "MQTT", "MITM", "10.0.0.3", "10.0.0.4", "0.0.0.0", "0.0.0.0", "2026-12-31 05:00:00"],
        [99999, 16, 3, 24, "GET", "MQTT", "DDoS_TCP", "10.0.0.11", "10.0.0.12", "0.0.0.0", "0.0.0.0", "2026-12-31 04:00:00"],
        [22, 2, 0, 0, "0", "0", "DDoS_TCP", "10.0.0.3", "10.0.0.4", "0.0.0.0", "0.0.0.0", "2026-12-31 01:00:00"],
    ]
    cols = [
        "tcp.dstport",
        "tcp.flags",
        "mqtt.msgtype",
        "mqtt.len",
        "http.request.method",
        "mqtt.protoname",
        "Attack_type",
        "ip.src_host",
        "ip.dst_host",
        "arp.src.proto_ipv4",
        "arp.dst.proto_ipv4",
        "frame.time",
    ]
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows, columns=cols).to_csv(csv_path, index=False)

    full_df = pd.read_csv(csv_path, low_memory=False)
    model = _DeterministicModel(mini_artifacts["num_classes"])

    full_res, full_rep, full_X = predict_dataframe(
        full_df, model, mini_artifacts, return_features=True, use_adapter=True
    )
    chunk_res, chunk_rep, chunk_X = predict_csv_chunked(
        str(csv_path),
        model,
        mini_artifacts,
        chunk_size=3,
        return_features=True,
        max_shap_rows=None,
    )

    assert chunk_rep["num_chunks"] == 4
    assert chunk_rep["invalid_row_numbers"] == [2, 8]
    _assert_reports_match(chunk_res, chunk_rep, full_res, full_rep)
    np.testing.assert_allclose(chunk_X, full_X, atol=1e-6)


def test_chunked_empty_column_only_in_first_chunk_verified(mini_artifacts, tmp_path):
    # mqtt.protoname is blank in chunk 1 (rows 1-2) but populated in chunk 2 (row 3).
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 443, 1883, 22],
            "tcp.flags": [2, 16, 24, 2],
            "mqtt.msgtype": [0, 0, 1, 3],
            "mqtt.len": [0, 0, 12, 24],
            "http.request.method": ["GET", "POST", "0", "0"],
            "mqtt.protoname": ["", np.nan, "MQTT", "MQTT"],
        }
    )
    csv_path = tmp_path / "empty_first_chunk.csv"
    df.to_csv(csv_path, index=False)
    full_df = pd.read_csv(csv_path, low_memory=False)
    model = _DeterministicModel(mini_artifacts["num_classes"])

    full_res, full_rep = predict_dataframe(full_df, model, mini_artifacts, use_adapter=True)
    chunk_res, chunk_rep = predict_csv_chunked(
        str(csv_path), model, mini_artifacts, chunk_size=2, empty_column_check="auto"
    )
    assert chunk_rep["schema_report"]["empty_column_check"] == "full_file"
    assert chunk_rep["schema_report"]["empty_columns_excluded"] == []
    _assert_reports_match(chunk_res, chunk_rep, full_res, full_rep)


def test_chunked_completely_empty_column_excluded(mini_artifacts, tmp_path):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 443, 1883, 22],
            "tcp.flags": [2, 16, 24, 2],
            "mqtt.msgtype": [0, 0, 1, 3],
            "mqtt.len": [0, 0, 12, 24],
            "http.request.method": ["GET", "POST", "0", "0"],
            "mqtt.protoname": ["", "   ", np.nan, ""],
        }
    )
    csv_path = tmp_path / "empty_all.csv"
    df.to_csv(csv_path, index=False)
    full_df = pd.read_csv(csv_path, low_memory=False)
    model = _DeterministicModel(mini_artifacts["num_classes"])

    full_res, full_rep = predict_dataframe(full_df, model, mini_artifacts, use_adapter=True)
    chunk_res, chunk_rep = predict_csv_chunked(
        str(csv_path), model, mini_artifacts, chunk_size=2, empty_column_check="auto"
    )
    assert chunk_rep["schema_report"]["match_level"] == "Partial, predictions unreliable"
    assert chunk_rep["schema_report"]["empty_columns_excluded"] == ["mqtt.protoname"]
    _assert_reports_match(chunk_res, chunk_rep, full_res, full_rep)


def test_chunked_blocked_low_match_and_no_valid_rows(mini_artifacts, tmp_path):
    model = _DeterministicModel(mini_artifacts["num_classes"])

    # Blocked (<50% match) across multiple chunks must report total row count.
    low_csv = tmp_path / "low.csv"
    low_df = pd.DataFrame({"unrelated_a": [1, 2, 3, 4, 5], "unrelated_b": [6, 7, 8, 9, 10]})
    low_df.to_csv(low_csv, index=False)
    res, rep = predict_csv_chunked(str(low_csv), model, mini_artifacts, chunk_size=2)
    _, full_rep = predict_dataframe(low_df, model, mini_artifacts, use_adapter=True)
    assert rep["blocked"] is True
    assert rep["status"] == "blocked_low_match"
    assert rep["num_input_rows"] == 5
    assert rep["num_input_rows"] == full_rep["num_input_rows"]
    assert rep["num_chunks"] == 3
    assert len(res) == 0
    assert model.predict_calls == 0

    # No valid rows (>50% bad numeric on all rows)
    bad_csv = tmp_path / "all_bad.csv"
    pd.DataFrame(
        {
            "tcp.dstport": ["bad", "bad"],
            "tcp.flags": ["bad", "bad"],
            "mqtt.msgtype": ["bad", "bad"],
            "mqtt.len": [0, 0],
            "http.request.method": ["GET", "POST"],
            "mqtt.protoname": ["0", "MQTT"],
        }
    ).to_csv(bad_csv, index=False)
    res2, rep2 = predict_csv_chunked(str(bad_csv), model, mini_artifacts, chunk_size=1)
    assert rep2["blocked"] is True
    assert rep2["status"] == "no_valid_rows"
    assert rep2["invalid_row_numbers"] == [1, 2]
    assert len(res2) == 0
    assert model.predict_calls == 0


def test_chunked_shap_sample_is_bounded_and_streams_bytesio(mini_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80 + i for i in range(10)],
            "tcp.flags": [2] * 10,
            "mqtt.msgtype": [0] * 10,
            "mqtt.len": [0] * 10,
            "http.request.method": ["GET"] * 10,
            "mqtt.protoname": ["0"] * 10,
        }
    )
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    model = _DeterministicModel(mini_artifacts["num_classes"])

    res, rep, X_sample = predict_csv_chunked(
        buf,
        model,
        mini_artifacts,
        chunk_size=3,
        return_features=True,
        max_shap_rows=4,
    )
    assert len(res) == 10
    assert X_sample.shape[0] == 4
    assert rep["shap_sample_truncated"] is True
    assert rep["shap_sample_row_numbers"] == [1, 2, 3, 4]


def test_chunked_empty_csv_raises(mini_artifacts):
    model = _DeterministicModel(mini_artifacts["num_classes"])
    with pytest.raises(InvalidInputError):
        predict_csv_chunked(io.BytesIO(b""), model, mini_artifacts)


def test_chunked_real_demo_csv_matches_full(tmp_path):
    demo_path = "data/demo_mixed_classes_v2.csv"
    if not os.path.exists(demo_path) or not os.path.exists("outputs/artifacts_v2"):
        pytest.skip("v2 demo CSV or artifacts missing")

    cfg = load_config("configs/config.yaml")
    cfg["paths"]["artifacts_dir"] = os.path.join("outputs", "artifacts_v2")
    artifacts = load_inference_artifacts(cfg)
    model = _DeterministicModel(artifacts["num_classes"])

    full_df = pd.read_csv(demo_path, low_memory=False)
    full_res, full_rep = predict_dataframe(full_df, model, artifacts, use_adapter=True)
    chunk_res, chunk_rep = predict_csv_chunked(demo_path, model, artifacts, chunk_size=10)

    assert chunk_rep["num_chunks"] >= 3
    _assert_reports_match(chunk_res, chunk_rep, full_res, full_rep)
