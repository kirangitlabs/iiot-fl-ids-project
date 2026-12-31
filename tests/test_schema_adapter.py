"""Unit tests for the upgraded opt-in schema adapter in src/inference/predict.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.inference.predict import (
    InvalidInputError,
    adapt_dataframe_for_inference,
    predict_dataframe,
    suggest_column_mappings,
)
from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    fit_categorical_transformer,
)


class _DummyModel:
    """Minimal Keras-like stub returning deterministic softmax probabilities."""

    def __init__(self, num_classes: int, pred_sequence=None):
        self.num_classes = num_classes
        self.pred_sequence = pred_sequence
        self.last_input = None
        self.predict_called = False

    def predict(self, X, verbose=0):
        self.predict_called = True
        self.last_input = np.asarray(X)
        probs = np.zeros((len(X), self.num_classes), dtype=np.float32)
        if self.pred_sequence is not None:
            for i, cls_idx in enumerate(self.pred_sequence):
                probs[i, cls_idx] = 1.0
        else:
            probs[:, 1] = 1.0  # Normal
        return probs


@pytest.fixture()
def adapter_artifacts() -> dict:
    """Miniature inference bundle with numeric and one-hot categorical columns."""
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

    categorical_encoder = fit_categorical_transformer(raw, cat_columns, [])
    encoded = apply_categorical_transformer(raw, categorical_encoder)
    scaler = MinMaxScaler()
    scaler.fit(encoded[numeric_columns])

    feature_columns = numeric_columns + list(categorical_encoder["onehot_feature_names"])
    class_mapping = {"0": "DDoS_TCP", "1": "Normal", "2": "Password"}
    return {
        "feature_columns": feature_columns,
        "categorical_encoder": categorical_encoder,
        "scaler": scaler,
        "class_mapping": class_mapping,
        "class_names": [class_mapping[str(i)] for i in range(3)],
        "num_classes": 3,
        "numeric_columns": numeric_columns,
        "normal_class_value": "Normal",
    }


# ---------------------------------------------------------------------------
# 1. Match levels & empty-column exclusion
# ---------------------------------------------------------------------------

def test_full_match_reports_full_level(adapter_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 443],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [0, 0],
            "mqtt.len": [0, 0],
            "http.request.method": ["GET", "POST"],
            "mqtt.protoname": ["0", "0"],
        }
    )
    adapted, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert sr["match_level"] == "Full"
    assert report["status"] == "ok"
    assert report["blocked"] is False
    assert sr["num_expected"] == 6
    assert sr["num_matched"] == 6
    assert sr["num_missing"] == 0
    assert sr["num_extra"] == 0
    assert sr["match_ratio"] == 1.0
    assert sr["low_match_warning"] is False
    assert sr["mapped_aliases"] == {}
    assert sr["num_sanitized_cells"] == 0
    assert sr["num_rows_with_sanitized_values"] == 0
    assert len(adapted) == 2


def test_partial_match_50_to_99_percent_is_unreliable_but_allowed(adapter_artifacts):
    df = pd.DataFrame(
        {
            " dst_port ": [1883, 80],
            "TCP.FLAGS": [24, 2],
            "mqtt_messagetype": [1, 0],
            "mqtt_messagelength": [12, 0],
            "custom_new_col": ["foo", "bar"],
            "Attack_type": ["Normal", "Normal"],
        }
    )
    adapted, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert sr["match_level"] == "Partial, predictions unreliable"
    assert report["status"] == "ok"
    assert report["blocked"] is False
    assert sr["num_matched"] == 4
    assert sr["num_missing"] == 2
    assert set(sr["missing_filled"]) == {"http.request.method", "mqtt.protoname"}
    assert sr["extra_ignored"] == ["custom_new_col", "Attack_type"]
    assert sr["mapped_aliases"] == {
        " dst_port ": "tcp.dstport",
        "TCP.FLAGS": "tcp.flags",
        "mqtt_messagetype": "mqtt.msgtype",
        "mqtt_messagelength": "mqtt.len",
    }
    assert (adapted["http.request.method"] == "0").all()
    assert (adapted["mqtt.protoname"] == "0").all()
    assert sr["low_match_warning"] is False


def test_below_50_percent_blocks_prediction_without_calling_model(adapter_artifacts):
    model = _DummyModel(num_classes=3)
    df = pd.DataFrame({"mqtt_messagetype": [1, 3], "unrelated": ["x", "y"]})
    results, report, X = predict_dataframe(
        df, model, adapter_artifacts, return_features=True, use_adapter=True
    )
    sr = report["schema_report"]

    assert model.predict_called is False
    assert report["status"] == "blocked_low_match"
    assert report["blocked"] is True
    assert sr["match_level"] == "Blocked"
    assert "50%" in report["blocked_reason"]
    assert len(results) == 0
    assert X.shape == (0, len(adapter_artifacts["feature_columns"]), 1)
    assert sr["num_matched"] == 1
    assert sr["num_missing"] == 5
    assert sr["extra_ignored"] == ["unrelated"]
    assert sr["low_match_warning"] is True


def test_empty_column_is_not_counted_as_matched(adapter_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 443],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [np.nan, np.nan],
            "mqtt.len": ["   ", ""],
            "http.request.method": ["GET", "POST"],
            "mqtt.protoname": ["0", "0"],
        }
    )
    _, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert sr["num_matched"] == 4
    assert sr["num_missing"] == 2
    assert set(sr["empty_columns_excluded"]) == {"mqtt.msgtype", "mqtt.len"}
    assert sr["match_level"] == "Partial, predictions unreliable"


# ---------------------------------------------------------------------------
# 2. Bad data row skipping, counts & no-valid-rows status
# ---------------------------------------------------------------------------

def test_skips_rows_with_more_than_half_bad_numeric_and_counts_sanitized(adapter_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, "bad", np.inf, 443],
            "tcp.flags": [2, -np.inf, np.nan, 16],
            "mqtt.msgtype": [0, "x", 1, 3],
            "mqtt.len": [0, 12, 24, "oops"],
            "http.request.method": ["GET", "GET", "POST", "POST"],
            "mqtt.protoname": ["0", "MQTT", "MQTT", "0"],
        }
    )
    # Row 1: 0/4 bad (keep, clean)
    # Row 2: 3/4 bad (skip!)
    # Row 3: 2/4 bad (keep, sanitize 2 cells)
    # Row 4: 1/4 bad (keep, sanitize 1 cell)
    adapted, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert report["status"] == "ok"
    assert report["blocked"] is False
    assert report["invalid_row_numbers"] == [2]
    assert report["row_numbers"].tolist() == [1, 3, 4]
    assert sr["bad_values_per_column"] == {
        "tcp.dstport": 2,
        "tcp.flags": 2,
        "mqtt.msgtype": 1,
        "mqtt.len": 1,
    }
    assert sr["num_sanitized_cells"] == 3
    assert sr["num_rows_with_sanitized_values"] == 2
    assert np.isfinite(
        adapted[adapter_artifacts["numeric_columns"]].to_numpy(dtype=float)
    ).all()


def test_no_valid_rows_returns_status_and_keeps_report(adapter_artifacts):
    model = _DummyModel(num_classes=3)
    df = pd.DataFrame(
        {
            "tcp.dstport": ["bad", np.inf],
            "tcp.flags": [np.nan, -np.inf],
            "mqtt.msgtype": ["x", "y"],
            "mqtt.len": [0, 0],
            "http.request.method": ["GET", "POST"],
            "mqtt.protoname": ["0", "0"],
        }
    )
    results, report, X = predict_dataframe(
        df, model, adapter_artifacts, return_features=True, use_adapter=True
    )
    sr = report["schema_report"]

    assert model.predict_called is False
    assert report["status"] == "no_valid_rows"
    assert report["blocked"] is True
    assert "No valid rows" in report["blocked_reason"]
    assert report["invalid_row_numbers"] == [1, 2]
    assert sr["num_matched"] == 6
    assert sr["bad_values_per_column"] == {
        "tcp.dstport": 2,
        "tcp.flags": 2,
        "mqtt.msgtype": 2,
    }
    assert len(results) == 0
    assert X.shape[0] == 0


def test_empty_dataframe_raises(adapter_artifacts):
    with pytest.raises(InvalidInputError, match="no data rows"):
        adapt_dataframe_for_inference(pd.DataFrame(), adapter_artifacts)


# ---------------------------------------------------------------------------
# 3. Column mapping review, uniqueness, risky flags & protocol checks
# ---------------------------------------------------------------------------

def test_suggest_rejects_duplicates_and_flags_risky_dst_port(adapter_artifacts):
    df = pd.DataFrame(
        {
            "dst_port": [53, 1883],
            "dport": [80, 443],
            "proto": ["UDP", "TCP"],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [0, 1],
            "mqtt.len": [0, 12],
        }
    )
    suggestion = suggest_column_mappings(df, adapter_artifacts)

    # Never maps two source columns to the same target.
    targets = list(suggestion["mappings"].values())
    assert len(targets) == len(set(targets))
    assert any(r["source"] == "dst_port" and r["target"] == "tcp.dstport" for r in suggestion["risky_mappings"])
    assert any("UDP" in w and "tcp.dstport" in w for w in suggestion["protocol_warnings"])


def test_user_mapping_duplicate_target_raises(adapter_artifacts):
    df = pd.DataFrame(
        {
            "col_a": [80, 443],
            "col_b": [22, 23],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [0, 1],
        }
    )
    with pytest.raises(InvalidInputError, match="same target column"):
        adapt_dataframe_for_inference(
            df,
            adapter_artifacts,
            column_mapping={"col_a": "tcp.dstport", "col_b": "tcp.dstport"},
        )


def test_user_mapping_cannot_map_attack_type(adapter_artifacts):
    df = pd.DataFrame({"Attack_type": ["Normal", "Normal"], "tcp.flags": [2, 16]})
    with pytest.raises(InvalidInputError, match="Label column"):
        adapt_dataframe_for_inference(
            df,
            adapter_artifacts,
            column_mapping={"Attack_type": "mqtt.protoname"},
        )


def test_udp_column_mapped_to_tcp_warns(adapter_artifacts):
    df = pd.DataFrame(
        {
            "udp_dstport": [53, 123],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [0, 1],
            "mqtt.len": [0, 12],
        }
    )
    _, report = adapt_dataframe_for_inference(
        df,
        adapter_artifacts,
        column_mapping={
            "udp_dstport": "tcp.dstport",
            "tcp.flags": "tcp.flags",
            "mqtt.msgtype": "mqtt.msgtype",
            "mqtt.len": "mqtt.len",
        },
    )
    assert any("UDP" in w and "tcp.dstport" in w for w in report["schema_report"]["protocol_warnings"])


# ---------------------------------------------------------------------------
# 4. Scaler range check
# ---------------------------------------------------------------------------

def test_out_of_range_values_trigger_scaler_warning(adapter_artifacts):
    # Training tcp.dstport range is [22, 1883]; 50000 is far outside.
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 50000],
            "tcp.flags": [2, 16],
            "mqtt.msgtype": [0, 1],
            "mqtt.len": [0, 12],
            "http.request.method": ["GET", "POST"],
            "mqtt.protoname": ["0", "MQTT"],
        }
    )
    _, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    warnings = report["schema_report"]["out_of_range_warnings"]

    assert len(warnings) == 1
    assert warnings[0]["column"] == "tcp.dstport"
    assert warnings[0]["out_of_range_count"] == 1


# ---------------------------------------------------------------------------
# 5. Real accuracy, label trimming, unknown labels & row-number alignment
# ---------------------------------------------------------------------------

def test_real_accuracy_and_row_alignment_after_skipping_rows(adapter_artifacts):
    # Row 1: Normal (pred Normal) -> correct
    # Row 2: bad (>50% bad numeric) -> SKIPPED
    # Row 3: " Password " (trimmed -> Password; pred DDoS_TCP) -> wrong
    # Row 4: "UnknownAttack" -> unknown label reported, excluded from metrics
    # Row 5: "Normal" (pred Normal) -> correct
    model = _DummyModel(num_classes=3, pred_sequence=[1, 0, 2, 1])
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, "bad", 1883, 443, 22],
            "tcp.flags": [2, np.nan, 24, 16, 2],
            "mqtt.msgtype": [0, "oops", 1, 0, 0],
            "mqtt.len": [0, 12, 12, 0, 0],
            "http.request.method": ["GET", "GET", "0", "POST", "0"],
            "mqtt.protoname": ["0", "0", "MQTT", "0", "0"],
            "Attack_type": ["Normal", "Normal", " Password ", "UnknownAttack", "Normal"],
        }
    )
    results, report, X = predict_dataframe(
        df, model, adapter_artifacts, return_features=True, use_adapter=True
    )
    ev = report["evaluation"]

    # Attack_type never passed into model features.
    assert "Attack_type" in report["schema_report"]["extra_ignored"]
    assert X.shape[0] == 4

    # Original 1-based row numbers stay aligned across results, report, CSV, and X.
    expected_rows = [1, 3, 4, 5]
    assert results["row"].tolist() == expected_rows
    assert report["row_numbers"].tolist() == expected_rows
    assert report["invalid_row_numbers"] == [2]
    assert results.loc[0, "predicted_class"] == "Normal"   # row 1
    assert results.loc[1, "predicted_class"] == "DDoS_TCP" # row 3
    assert results.loc[2, "predicted_class"] == "Password" # row 4
    assert results.loc[3, "predicted_class"] == "Normal"   # row 5

    # X rows correspond to original rows [1, 3, 4, 5]: row 1 dstport=80, row 5 dstport=22 (scaled min=0.0).
    dstport_idx = adapter_artifacts["feature_columns"].index("tcp.dstport")
    assert np.isclose(X[3, dstport_idx, 0], 0.0)  # original row 5 has tcp.dstport=22 (min)

    # Metrics computed strictly over predicted rows with known true labels (rows 1, 3, 5).
    assert ev["num_skipped_bad_rows"] == 1
    assert ev["num_unknown_label_rows"] == 1
    assert ev["unknown_labels"] == ["UnknownAttack"]
    assert ev["present_true_labels"] == ["Normal", "Password"]
    assert ev["num_evaluated_rows"] == 3
    assert np.isclose(ev["accuracy"], 2 / 3)
    # Normal: TP=2, FP=0, FN=0 -> F1=1.0; Password: TP=0, FP=0, FN=1 -> F1=0.0 => macro F1 = 0.5
    assert np.isclose(ev["macro_f1"], 0.5)
    assert ev["confusion_matrix"].to_numpy().sum() == 3


def test_strict_validation_unchanged_when_use_adapter_false(adapter_artifacts):
    model = _DummyModel(num_classes=3)
    df = pd.DataFrame({"mqtt.msgtype": [1, 3]})
    with pytest.raises(InvalidInputError, match="missing"):
        predict_dataframe(df, model, adapter_artifacts, use_adapter=False)
