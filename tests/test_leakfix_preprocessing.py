"""Unit tests for the leakfix preprocessing changes."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    fit_categorical_transformer,
    normalize_categorical_series,
)
from src.utils.config_loader import load_config


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_normalize_categorical_series_merges_zero_variants():
    s = pd.Series(["0", "0.0", "-0.0", " 0.0 ", 0, 0.0, "MQTT"])
    out = list(normalize_categorical_series(s))
    assert out == ["0", "0", "0", "0", "0", "0", "MQTT"]


def test_categorical_transformer_treats_zero_and_zero_dot_zero_identically():
    train = pd.DataFrame(
        {
            "mqtt.topic": ["0", "0.0", "Temperature_and_Humidity", "0"],
            "high_col": ["0", "0.0", "alpha", "beta"],
        }
    )
    bundle = fit_categorical_transformer(
        train,
        low_cardinality_columns=["mqtt.topic"],
        high_cardinality_columns=["high_col"],
    )
    assert "mqtt.topic_0.0" not in bundle["onehot_feature_names"]
    assert "mqtt.topic_0" in bundle["onehot_feature_names"]
    assert "0.0" not in bundle["frequency_maps"]["high_col"]
    assert bundle["frequency_maps"]["high_col"]["0"] == pytest.approx(0.5)

    test = pd.DataFrame(
        {
            "mqtt.topic": ["0", "0.0"],
            "high_col": ["0", "0.0"],
        }
    )
    transformed = apply_categorical_transformer(test, bundle)
    np.testing.assert_array_equal(
        transformed.iloc[0].to_numpy(),
        transformed.iloc[1].to_numpy(),
    )


def test_config_excludes_http_referer_and_request_version():
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    drop_cols = set(config["dataset"]["drop_columns"])
    assert "http.referer" in drop_cols
    assert "http.request.version" in drop_cols


def test_v2_artifacts_transform_demo_csv_to_66_features():
    artifacts_v2 = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
    demo_csv = os.path.join(PROJECT_ROOT, "data", "demo_mixed_classes.csv")
    if not (os.path.isdir(artifacts_v2) and os.path.isfile(demo_csv)):
        pytest.skip("artifacts_v2 or demo CSV not present")

    with open(os.path.join(artifacts_v2, "feature_names.pkl"), "rb") as f:
        feature_names = pickle.load(f)
    with open(os.path.join(artifacts_v2, "categorical_encoder.pkl"), "rb") as f:
        cat_bundle = pickle.load(f)

    assert len(feature_names) == 66
    assert not any(c.endswith("_0.0") for c in feature_names)
    assert not any(c.startswith("http.referer_") for c in feature_names)
    assert not any(c.startswith("http.request.version_") for c in feature_names)

    demo_df = pd.read_csv(demo_csv, low_memory=False)
    encoded = apply_categorical_transformer(demo_df, cat_bundle)
    assert encoded[feature_names].shape == (len(demo_df), 66)
