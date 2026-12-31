"""Unit tests for the opt-in schema adapter in src/inference/predict.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.inference.predict import (
    InvalidInputError,
    adapt_dataframe_for_inference,
    predict_dataframe,
)
from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    fit_categorical_transformer,
)


class _DummyModel:
    """Minimal Keras-like stub returning deterministic softmax probabilities."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.last_input = None

    def predict(self, X, verbose=0):
        self.last_input = np.asarray(X)
        probs = np.zeros((len(X), self.num_classes), dtype=np.float32)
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


def test_exact_match_reports_all_matched(adapter_artifacts):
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

    assert sr["num_expected"] == 6
    assert sr["num_matched"] == 6
    assert sr["num_missing"] == 0
    assert sr["num_extra"] == 0
    assert sr["match_ratio"] == 1.0
    assert sr["low_match_warning"] is False
    assert sr["mapped_aliases"] == {}
    assert sr["num_sanitized_cells"] == 0
    assert len(adapted) == 2


def test_aliases_case_whitespace_and_extra_columns(adapter_artifacts):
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
    # Missing categorical columns filled with absent sentinel "0".
    assert (adapted["http.request.method"] == "0").all()
    assert (adapted["mqtt.protoname"] == "0").all()
    assert sr["low_match_warning"] is False


def test_partial_csv_triggers_low_match_and_zero_fills(adapter_artifacts):
    df = pd.DataFrame({"mqtt_messagetype": [1, 3], "unrelated": ["x", "y"]})
    adapted, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert sr["num_matched"] == 1
    assert sr["num_missing"] == 5
    assert sr["extra_ignored"] == ["unrelated"]
    assert sr["low_match_warning"] is True
    assert (adapted["tcp.dstport"] == 0.0).all()
    assert (adapted["tcp.flags"] == 0.0).all()
    assert (adapted["mqtt.len"] == 0.0).all()
    assert (adapted["http.request.method"] == "0").all()


def test_sanitizes_inf_nan_and_non_numeric_cells(adapter_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, "bad_value", np.inf],
            "tcp.flags": [2, -np.inf, np.nan],
            "mqtt.msgtype": [0, 1, 3],
            "mqtt.len": [0, 12, 24],
            "http.request.method": ["GET", None, "POST"],
            "mqtt.protoname": ["0", "MQTT", np.nan],
        }
    )
    adapted, report = adapt_dataframe_for_inference(df, adapter_artifacts)
    sr = report["schema_report"]

    assert sr["num_sanitized_cells"] == 4
    assert np.isfinite(
        adapted[adapter_artifacts["numeric_columns"]].to_numpy(dtype=float)
    ).all()
    assert adapted.loc[1, "tcp.dstport"] == 0.0
    assert adapted.loc[2, "tcp.dstport"] == 0.0
    assert adapted.loc[1, "tcp.flags"] == 0.0
    assert adapted.loc[2, "tcp.flags"] == 0.0
    assert adapted.loc[1, "http.request.method"] == "0"
    assert adapted.loc[2, "mqtt.protoname"] == "0"


def test_empty_dataframe_raises(adapter_artifacts):
    with pytest.raises(InvalidInputError, match="no data rows"):
        adapt_dataframe_for_inference(pd.DataFrame(), adapter_artifacts)


def test_predict_dataframe_use_adapter_end_to_end(adapter_artifacts):
    model = _DummyModel(num_classes=3)
    df = pd.DataFrame(
        {
            "mqtt_messagetype": [1, 3],
            "mqtt_messagelength": [12, 24],
            "new_column": ["abc", "def"],
        }
    )
    results, report, X = predict_dataframe(
        df, model, adapter_artifacts, return_features=True, use_adapter=True
    )

    assert len(results) == 2
    assert list(results.columns) == ["row", "predicted_class", "confidence", "status"]
    assert report["num_predicted_rows"] == 2
    assert X.shape == (2, len(adapter_artifacts["feature_columns"]), 1)
    assert report["schema_report"]["num_matched"] == 2
    assert report["schema_report"]["num_missing"] == 4
    assert report["schema_report"]["extra_ignored"] == ["new_column"]
    assert report["schema_report"]["low_match_warning"] is True
