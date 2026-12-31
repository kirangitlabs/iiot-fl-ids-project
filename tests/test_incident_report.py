"""Unit tests for the display-only Incident Report and attack guidance JSON."""

import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.inference.predict import (
    InvalidInputError,
    PROTECTED_DISPLAY_COLUMNS,
    UNAVAILABLE_TEXT,
    adapt_dataframe_for_inference,
    build_incident_report,
    extract_display_metadata,
    format_incident_report_markdown,
    incident_report_to_csv_df,
    load_attack_guidance,
    predict_dataframe,
    suggest_column_mappings,
)
from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    fit_categorical_transformer,
)


class _SeqModel:
    def __init__(self, num_classes: int, preds: list, conf: float = 0.85):
        self.num_classes = num_classes
        self.preds = preds
        self.conf = conf

    def predict(self, X, verbose=0):
        probs = np.full(
            (len(X), self.num_classes),
            (1.0 - self.conf) / max(1, self.num_classes - 1),
            dtype=np.float32,
        )
        for i, cls_idx in enumerate(self.preds):
            probs[i, cls_idx] = self.conf
        return probs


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
    num_cols = ["tcp.dstport", "tcp.flags", "mqtt.msgtype", "mqtt.len"]
    cat_cols = ["http.request.method", "mqtt.protoname"]
    enc = fit_categorical_transformer(raw, cat_cols, [])
    encoded = apply_categorical_transformer(raw, enc)
    scaler = MinMaxScaler().fit(encoded[num_cols])
    class_mapping = {"0": "DDoS_TCP", "1": "Normal", "2": "MITM"}
    return {
        "feature_columns": num_cols + list(enc["onehot_feature_names"]),
        "categorical_encoder": enc,
        "scaler": scaler,
        "class_mapping": class_mapping,
        "class_names": [class_mapping[str(i)] for i in range(3)],
        "num_classes": 3,
        "numeric_columns": num_cols,
        "normal_class_value": "Normal",
    }


def test_attack_guidance_json_covers_all_14_attacks():
    guidance = load_attack_guidance()
    with open("outputs/artifacts_v2/class_mapping.json", "r", encoding="utf-8") as fh:
        mapping = json.load(fh)
    expected_attacks = {v for v in mapping.values() if v != "Normal"}

    assert set(guidance.keys()) == expected_attacks
    assert len(guidance) == 14
    for attack, info in guidance.items():
        assert info["severity"] in {"Low", "Medium", "High", "Critical"}, attack
        assert isinstance(info["meaning"], str) and info["meaning"].strip(), attack
        prec = info["precautions"]
        assert isinstance(prec, list) and 3 <= len(prec) <= 5, attack
        assert all(isinstance(p, str) and p.strip() for p in prec), attack


def test_display_only_columns_never_suggested_or_mapped(mini_artifacts):
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, 443],
            "tcp.flags": [2, 16],
            "ip.src_host": ["192.0.2.10", "192.0.2.11"],
            "ip.dst_host": ["198.51.100.1", "198.51.100.2"],
            "arp.src.proto_ipv4": ["0.0.0.0", "0.0.0.0"],
            "arp.dst.proto_ipv4": ["0.0.0.0", "0.0.0.0"],
            "frame.time": ["2026-12-31 10:00:00", "2026-12-31 10:00:10"],
        }
    )
    suggestion = suggest_column_mappings(df, mini_artifacts)
    assert set(suggestion["display_only_columns"]) == PROTECTED_DISPLAY_COLUMNS
    for col in PROTECTED_DISPLAY_COLUMNS:
        assert col not in suggestion["mappings"]

    with pytest.raises(InvalidInputError, match="Display-only column"):
        adapt_dataframe_for_inference(
            df, mini_artifacts, column_mapping={"ip.src_host": "mqtt.protoname"}
        )


def test_with_ip_arp_and_full_time_and_skipped_row_alignment(mini_artifacts):
    # Row 1: DDoS_TCP (valid IP)
    # Row 2: BAD numeric -> SKIPPED
    # Row 3: DDoS_TCP (same source IP as row 1)
    # Row 4: MITM (0.0.0.0 -> falls back to ARP IP)
    # Row 5: Normal (excluded from incident report entries)
    model = _SeqModel(3, [0, 0, 2, 1], conf=0.90)
    df = pd.DataFrame(
        {
            "tcp.dstport": [80, "bad", 80, 443, 22],
            "tcp.flags": [2, np.nan, 2, 16, 2],
            "mqtt.msgtype": [0, "x", 0, 0, 0],
            "mqtt.len": [0, 12, 0, 0, 0],
            "http.request.method": ["GET", "GET", "GET", "POST", "0"],
            "mqtt.protoname": ["0", "0", "0", "0", "0"],
            "ip.src_host": ["192.0.2.10", "203.0.113.99", "192.0.2.10", "0.0.0.0", "192.0.2.50"],
            "ip.dst_host": ["198.51.100.1", "198.51.100.9", "198.51.100.2", "not-an-ip", "198.51.100.3"],
            "arp.src.proto_ipv4": ["0.0.0.0", "0.0.0.0", "0.0.0.0", "192.0.2.99", "0.0.0.0"],
            "arp.dst.proto_ipv4": ["0.0.0.0", "0.0.0.0", "0.0.0.0", "198.51.100.99", "0.0.0.0"],
            "frame.time": [
                "2026-12-31 10:00:00",
                "2026-12-31 09:00:00",  # skipped row — must NOT become first_seen!
                "2026-12-31 10:02:00",
                "2026-12-31 10:03:00",
                "2026-12-31 10:04:00",
            ],
        }
    )
    results, report = predict_dataframe(df, model, mini_artifacts, use_adapter=True)
    ir = report["incident_report"]

    assert results["row"].tolist() == [1, 3, 4, 5]
    assert ir["unreliable"] is False
    assert ir["total_predicted_rows"] == 4
    assert ir["total_predicted_attacks"] == 3

    by_name = {e["predicted_attack"]: e for e in ir["entries"]}
    assert set(by_name.keys()) == {"DDoS_TCP", "MITM"}

    ddos = by_name["DDoS_TCP"]
    assert ddos["row_count"] == 2
    assert np.isclose(ddos["share_of_attacks"], 2 / 3)
    assert np.isclose(ddos["avg_confidence"], 0.90)
    assert ddos["top_source_ips"] == "192.0.2.10 (2)"
    assert ddos["first_seen"] == "2026-12-31 10:00:00"
    assert ddos["last_seen"] == "2026-12-31 10:02:00"

    mitm = by_name["MITM"]
    assert mitm["top_source_ips"] == "192.0.2.99 (1)"
    assert mitm["top_target_ips"] == "198.51.100.99 (1)"


def test_without_ip_and_time_columns_shows_not_available(mini_artifacts):
    model = _SeqModel(3, [0, 1], conf=0.80)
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
    _, report = predict_dataframe(df, model, mini_artifacts, use_adapter=True)
    entry = report["incident_report"]["entries"][0]

    assert entry["top_source_ips"] == UNAVAILABLE_TEXT
    assert entry["top_target_ips"] == UNAVAILABLE_TEXT
    assert entry["first_seen"] == UNAVAILABLE_TEXT
    assert entry["last_seen"] == UNAVAILABLE_TEXT


def test_no_full_date_and_unreadable_times_never_invent_dates():
    df = pd.DataFrame(
        {
            "ip.src_host": ["0.0.0.0", "bad-ip"],
            "ip.dst_host": ["::", "999.999.999.999"],
            "frame.time": ["2021 11:44:10.081753000", "2021 11:45:12.000000000"],
        }
    )
    meta = extract_display_metadata(df, np.array([1, 2]))
    results = pd.DataFrame(
        {
            "row": [1, 2],
            "predicted_class": ["DDoS_TCP", "DDoS_TCP"],
            "confidence": [0.9, 0.8],
            "status": ["Attack", "Attack"],
        }
    )
    ir = build_incident_report(
        results, meta, {"match_level": "Partial, predictions unreliable"}, load_attack_guidance()
    )
    entry = ir["entries"][0]

    assert ir["unreliable"] is True
    assert entry["top_source_ips"] == UNAVAILABLE_TEXT
    assert entry["top_target_ips"] == UNAVAILABLE_TEXT
    assert "No full date" in entry["first_seen"]
    assert "No full date" in entry["last_seen"]

    # Unreadable time returns UNAVAILABLE_TEXT.
    meta_bad = extract_display_metadata(
        pd.DataFrame({"frame.time": ["not-a-time", "0"]}), np.array([1, 2])
    )
    ir_bad = build_incident_report(
        results, meta_bad, {"match_level": "Full"}, load_attack_guidance()
    )
    assert ir_bad["entries"][0]["first_seen"] == UNAVAILABLE_TEXT
    assert ir_bad["entries"][0]["last_seen"] == UNAVAILABLE_TEXT


def test_markdown_and_csv_downloads_avoid_calling_source_ip_attacker(mini_artifacts):
    model = _SeqModel(3, [0], conf=0.88)
    df = pd.DataFrame(
        {
            "tcp.dstport": [80],
            "tcp.flags": [2],
            "mqtt.msgtype": [0],
            "mqtt.len": [0],
            "http.request.method": ["GET"],
            "mqtt.protoname": ["0"],
            "ip.src_host": ["192.0.2.10"],
            "ip.dst_host": ["198.51.100.1"],
            "frame.time": ["2026-12-31 10:00:00"],
        }
    )
    _, report = predict_dataframe(df, model, mini_artifacts, use_adapter=True)
    ir = report["incident_report"]

    md = format_incident_report_markdown(ir)
    csv_df = incident_report_to_csv_df(ir)

    assert "Predicted Attacks" in md
    assert "source ip" in md.lower()
    assert "target ip" in md.lower()
    assert "attacker" not in md.lower()
    assert "predicted_attack" in csv_df.columns
    assert "top_source_ips" in csv_df.columns
    assert "top_target_ips" in csv_df.columns
    assert len(csv_df) == 1


def test_fixture_sample_csv_exists_and_uses_test_ips():
    path = os.path.join("tests", "fixtures", "test_incident_report_sample.csv")
    assert os.path.exists(path)
    df = pd.read_csv(path)
    assert "ip.src_host" in df.columns
    assert "ip.dst_host" in df.columns
    assert "frame.time" in df.columns
    assert len(df) > 0
