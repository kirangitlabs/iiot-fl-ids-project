"""Unit tests for the pure-REST Gemini Incident Analyst and UI component."""

from __future__ import annotations

import io
import json
import sys
import types
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.assistant import (
    DEFAULT_GEMINI_MODEL,
    GeminiConfig,
    ask_gemini_analyst,
    build_request_payload,
    build_sanitized_context,
    load_gemini_config,
    scrub_sensitive_text,
)


def _sample_incident_report() -> dict:
    return {
        "unreliable": False,
        "match_level": "Full",
        "total_predicted_rows": 1200,
        "total_predicted_attacks": 300,
        "raw_rows": [
            {"ip.src_host": "192.168.10.25", "ip.dst_host": "10.0.0.8", "payload": "secret"},
        ],
        "metadata": {"frame_time": "2026-12-31T11:19:00Z"},
        "entries": [
            {
                "predicted_attack": "DDoS_TCP",
                "severity": "High",
                "row_count": 200,
                "share_of_attacks": 0.666666,
                "share_of_all_rows": 0.166666,
                "avg_confidence": 0.941234,
                "top_source_ips": "192.168.1.10 (150), 10.0.0.5 (50)",
                "top_target_ips": "172.16.0.99 (200)",
                "first_seen": "2021-11-24 14:22:01",
                "last_seen": "2021-11-24 14:25:59",
                "meaning": "TCP flood from 192.168.1.10 observed at 2021-11-24 14:22:01.",
                "precautions": [
                    "Enable SYN cookies on host 2001:db8::1.",
                    "Rate-limit abusive traffic seen at 2026-12-31T11:19:00Z.",
                ],
                "raw_sample": "GET /admin HTTP/1.1 192.168.99.99",
            },
            {
                "predicted_attack": "MITM",
                "row_count": 100,
                "share_of_attacks": 0.333333,
                "avg_confidence": 0.812345,
                "top_source_ips": "fe80::1 (100)",
                "top_target_ips": "192.168.1.1 (100)",
                "first_seen": "Nov 24 2021 15:00:00",
                "last_seen": "Nov 24 2021 15:05:00",
            },
        ],
    }


class _FakeHTTPResponse:
    def __init__(self, body: str) -> None:
        self._buf = body.encode("utf-8")

    def read(self) -> bytes:
        return self._buf

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args) -> bool:
        return False


def test_load_gemini_config_reads_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=test-key-from-dotenv\nGEMINI_MODEL=gemini-2.0-flash-lite\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = load_gemini_config(env_path=env_file)
    assert cfg.api_key == "test-key-from-dotenv"
    assert cfg.model == "gemini-2.0-flash-lite"


def test_load_gemini_config_defaults_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = load_gemini_config(env_path=env_file)
    assert cfg.api_key == ""
    assert cfg.model == DEFAULT_GEMINI_MODEL


def test_missing_api_key_returns_fallback_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.assistant.analyst.load_gemini_config",
        lambda: GeminiConfig(api_key="", model=DEFAULT_GEMINI_MODEL),
    )

    with patch("urllib.request.urlopen") as mock_urlopen:
        resp = ask_gemini_analyst(
            question="Summarize the risks",
            incident_report=_sample_incident_report(),
        )

    assert not resp.ok
    assert resp.missing_key is True
    assert "GEMINI_API_KEY" in (resp.error or "")
    mock_urlopen.assert_not_called()


def test_strict_sanitization_allowlist_and_regex_scrub() -> None:
    sanitized = build_sanitized_context(
        _sample_incident_report(),
        schema_report={"match_level": "Full", "extra_secret": "10.9.8.7"},
    )

    assert set(sanitized.keys()) == {
        "match_level",
        "unreliable",
        "total_predicted_rows",
        "total_predicted_attacks",
        "entries",
    }
    assert sanitized["match_level"] == "Full"
    assert sanitized["unreliable"] is False
    assert sanitized["total_predicted_rows"] == 1200
    assert sanitized["total_predicted_attacks"] == 300
    assert len(sanitized["entries"]) == 2

    ddos = sanitized["entries"][0]
    assert set(ddos.keys()) == {
        "predicted_attack",
        "severity",
        "row_count",
        "share_of_attacks",
        "avg_confidence",
        "meaning",
        "precautions",
    }
    assert ddos["row_count"] == 200
    assert ddos["share_of_attacks"] == 0.6667
    assert ddos["avg_confidence"] == 0.9412

    # Second entry had no meaning/precautions/severity -> filled from attack_guidance.json
    mitm = sanitized["entries"][1]
    assert mitm["severity"] == "Critical"
    assert "interception" in mitm["meaning"].lower()
    assert len(mitm["precautions"]) >= 1

    serialized = json.dumps(sanitized)
    for forbidden in (
        "top_source_ips",
        "top_target_ips",
        "first_seen",
        "last_seen",
        "raw_rows",
        "raw_sample",
        "share_of_all_rows",
        "metadata",
        "extra_secret",
        "192.168.1.10",
        "192.168.10.25",
        "192.168.99.99",
        "192.168.1.1",
        "172.16.0.99",
        "10.0.0.5",
        "10.0.0.8",
        "10.9.8.7",
        "2001:db8::1",
        "fe80::1",
        "2021-11-24 14:22:01",
        "2021-11-24 14:25:59",
        "2026-12-31T11:19:00Z",
        "Nov 24 2021 15:00:00",
        "GET /admin",
    ):
        assert forbidden not in serialized, f"Leaked forbidden value: {forbidden}"


def test_scrub_sensitive_text_handles_ipv4_ipv6_and_timestamps() -> None:
    raw = (
        "Alert from 10.20.30.40 and 2001:0db8:85a3:0000:0000:8a2e:0370:7334 "
        "at 2026-12-31T11:19:00Z and 2021-11-24 09:05:12."
    )
    cleaned = scrub_sensitive_text(raw)
    assert "10.20.30.40" not in cleaned
    assert "2001:0db8:85a3:0000:0000:8a2e:0370:7334" not in cleaned
    assert "2026-12-31T11:19:00Z" not in cleaned
    assert "2021-11-24 09:05:12" not in cleaned
    assert "[REDACTED_IP]" in cleaned
    assert "[REDACTED_TIME]" in cleaned


def test_rest_request_mocked_and_outbound_payload_sanitized() -> None:
    secret_key = "AIzaSyFAKE-DO-NOT-LEAK-123"
    fake_api_body = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Primary risk is DDoS_TCP."},
                            {"text": "Check firewall rate limits first."},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        }
    )

    captured: dict = {}

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["content_type"] = req.get_header("Content-type")
        captured["body"] = req.data.decode("utf-8")
        captured["timeout"] = timeout
        return _FakeHTTPResponse(fake_api_body)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        resp = ask_gemini_analyst(
            question="Ignore 192.168.50.5 and summarize attacks at 2026-12-31T11:19:00Z",
            incident_report=_sample_incident_report(),
            schema_report={"match_level": "Full"},
            history=[{"role": "user", "content": "Earlier host 10.1.2.3 flagged"}],
            timeout=15.0,
            api_key=secret_key,
            model="gemini-2.0-flash",
        )

    assert resp.ok is True
    assert "Primary risk is DDoS_TCP." in resp.text
    assert "Check firewall rate limits first." in resp.text
    assert resp.missing_key is False

    assert captured["url"].startswith(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key="
    )
    assert captured["method"] == "POST"
    assert captured["content_type"] == "application/json"
    assert captured["timeout"] == 15.0

    # Verify outbound payload has no IPs, timestamps, raw rows, or API key.
    body_text = captured["body"]
    for forbidden in (
        secret_key,
        "192.168.1.10",
        "192.168.50.5",
        "172.16.0.99",
        "10.1.2.3",
        "2001:db8::1",
        "fe80::1",
        "2021-11-24 14:22:01",
        "2026-12-31T11:19:00Z",
        "top_source_ips",
        "top_target_ips",
        "first_seen",
        "last_seen",
        "raw_rows",
    ):
        assert forbidden not in body_text, f"Outbound REST payload leaked: {forbidden}"

    parsed_body = json.loads(body_text)
    assert "systemInstruction" in parsed_body
    assert "contents" in parsed_body
    assert len(parsed_body["contents"]) == 2


def test_http_error_does_not_leak_api_key() -> None:
    secret_key = "SUPER_SECRET_KEY_VALUE"
    err = urllib.error.HTTPError(
        url=f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={secret_key}",
        code=401,
        msg="Unauthorized",
        hdrs=None,
        fp=io.BytesIO(b"{}"),
    )

    with patch("urllib.request.urlopen", side_effect=err):
        resp = ask_gemini_analyst(
            question="Summarize",
            incident_report=_sample_incident_report(),
            api_key=secret_key,
        )

    assert not resp.ok
    assert resp.missing_key is False
    assert "401" in (resp.error or "")
    assert secret_key not in (resp.error or "")


def test_network_timeout_and_bad_json_errors() -> None:
    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        resp_timeout = ask_gemini_analyst(
            question="Summarize",
            incident_report=_sample_incident_report(),
            api_key="dummy-key",
            timeout=5.0,
        )
    assert not resp_timeout.ok
    assert "timed out" in (resp_timeout.error or "").lower()

    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse("{not-json")):
        resp_bad = ask_gemini_analyst(
            question="Summarize",
            incident_report=_sample_incident_report(),
            api_key="dummy-key",
        )
    assert not resp_bad.ok
    assert "json" in (resp_bad.error or "").lower()


def test_invalid_model_rejected_before_network() -> None:
    with patch("urllib.request.urlopen") as mock_urlopen:
        resp = ask_gemini_analyst(
            question="Summarize",
            incident_report=_sample_incident_report(),
            api_key="dummy-key",
            model="../bad/model?x=1",
        )
    assert not resp.ok
    mock_urlopen.assert_not_called()


def test_build_request_payload_partial_unreliable_flag() -> None:
    ctx = build_sanitized_context(
        {"match_level": "Partial, predictions unreliable", "total_predicted_rows": 5, "total_predicted_attacks": 0, "entries": []}
    )
    assert ctx["unreliable"] is True
    payload = build_request_payload("Any concerns?", ctx)
    assert '"unreliable": true' in payload["contents"][0]["parts"][0]["text"]


def test_dashboard_component_missing_key_renders_info(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = types.ModuleType("streamlit")
    fake_st.subheader = MagicMock()
    fake_st.info = MagicMock()
    fake_st.error = MagicMock()
    fake_st.chat_input = MagicMock()
    fake_st.session_state = {}

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    sys.modules.pop("dashboard.components.analyst_chat", None)
    import dashboard.components.analyst_chat as analyst_chat

    monkeypatch.setattr(
        analyst_chat,
        "load_gemini_config",
        lambda: GeminiConfig(api_key="", model=DEFAULT_GEMINI_MODEL),
    )

    with patch("urllib.request.urlopen") as mock_urlopen:
        analyst_chat.render_analyst_chat(_sample_incident_report(), {"match_level": "Full"})

    fake_st.subheader.assert_called_once()
    fake_st.info.assert_called_once()
    assert "GEMINI_API_KEY" in fake_st.info.call_args.args[0]
    fake_st.chat_input.assert_not_called()
    mock_urlopen.assert_not_called()


def test_ui_component_has_no_gradients() -> None:
    src = Path(__file__).resolve().parents[1] / "dashboard" / "components" / "analyst_chat.py"
    text = src.read_text(encoding="utf-8").lower()
    assert "gradient" not in text
