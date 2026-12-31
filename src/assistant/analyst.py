"""Pure-REST Gemini analyst client with strict incident-report sanitization.

Uses only Python standard library networking (``urllib.request``) and
``python-dotenv`` to load ``GEMINI_API_KEY`` and optional ``GEMINI_MODEL``,
``GEMINI_TIMEOUT_SECONDS``, and ``GEMINI_THINKING_LEVEL`` from a local
``.env`` file. No Gemini SDK is required.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - defensive fallback if dotenv missing
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_THINKING_LEVEL = "low"
VALID_THINKING_LEVELS = frozenset({"low", "medium", "high"})
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_IPV4_RE = re.compile(
    r"(?<!\d)(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?!\d)"
)

# Matches full, compressed, and link-local IPv6 addresses.
_IPV6_RE = re.compile(
    r"(?<![A-Za-z0-9:])(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}"
    r"|[0-9A-Fa-f]{1,4}:(?::[0-9A-Fa-f]{1,4}){1,6}"
    r"|:(?::[0-9A-Fa-f]{1,4}){1,7}"
    r"|::"
    r")(?:::(?:[0-9A-Fa-f]{1,4})?)?(?:%[A-Za-z0-9_.-]+)?(?![A-Za-z0-9:])"
)

# Matches ISO-8601 and common log/frame date-time strings.
_TIMESTAMP_RE = re.compile(
    r"\b(?:"
    r"\d{4}[-/]\d{2}[-/]\d{2}[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r")\b",
    re.IGNORECASE,
)

_SYSTEM_INSTRUCTION = (
    "You are a concise, careful Industrial IoT (IIoT) security analyst assistant "
    "helping a user interpret a sanitized summary of intrusion detection model predictions. "
    "Follow these rules:\n"
    "1. Use ONLY the provided sanitized aggregate context (match level, counts, shares, "
    "average confidence, and general attack guidance). Do not invent source IPs, target IPs, "
    "timestamps, hosts, or raw packet rows.\n"
    "2. Remind the user when predictions are marked unreliable (for example, partial schema match) "
    "and treat predicted classes as model outputs to verify, not confirmed compromises.\n"
    "3. Keep responses plain English, structured, and actionable without emojis.\n"
    "4. The model detects, code summarises, and the AI only explains. Nothing blocks traffic."
)


@dataclass(frozen=True)
class GeminiConfig:
    """Runtime configuration for Gemini REST requests."""

    api_key: str
    model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    thinking_level: str = DEFAULT_THINKING_LEVEL


@dataclass(frozen=True)
class AnalystResponse:
    """Structured result returned by :func:`ask_gemini_analyst`."""

    ok: bool
    text: str
    error: str | None = None
    missing_key: bool = False
    model: str = DEFAULT_GEMINI_MODEL
    context_sent: dict[str, Any] | None = None


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_timeout_seconds(
    raw_value: Any,
    default: float = DEFAULT_TIMEOUT_SECONDS,
) -> float:
    """Parse a positive finite timeout in seconds, falling back to ``default``."""
    if raw_value is None or isinstance(raw_value, bool):
        return default
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return default
        raw_value = stripped
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed <= 0:
        return default
    return parsed


def _parse_thinking_level(
    raw_value: Any,
    default: str = DEFAULT_THINKING_LEVEL,
) -> str:
    """Parse a valid Gemini thinkingLevel value, falling back to ``default``."""
    if raw_value is None:
        return default
    normalized = str(raw_value).strip().lower()
    if normalized in VALID_THINKING_LEVELS:
        return normalized
    return default


def supports_thinking_level(model: str) -> bool:
    """Return True for Gemini models that accept ``thinkingConfig.thinkingLevel``.

    Per official Gemini API docs, Gemini 3.x and Gemini 4 models use
    ``thinkingConfig.thinkingLevel`` (``low``, ``medium``, ``high``), whereas
    earlier generations (``gemini-2.0-*``, ``gemini-1.5-*``, ``gemini-2.5-*``)
    either do not support thinking or use ``thinkingBudget``.
    """
    normalized = (model or "").strip().lower()
    return normalized.startswith("gemini-3") or normalized.startswith("gemini-4")


def load_gemini_config(env_path: Path | None = None) -> GeminiConfig:
    """Load Gemini settings from ``.env`` / environment variables.

    Reads ``GEMINI_API_KEY``, ``GEMINI_MODEL``, ``GEMINI_TIMEOUT_SECONDS``,
    and ``GEMINI_THINKING_LEVEL``. Never prints or logs the API key. Existing
    process environment variables take precedence over values in ``.env``.
    """
    target_env = env_path if env_path is not None else (_default_repo_root() / ".env")
    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    timeout_seconds = _parse_timeout_seconds(
        os.getenv("GEMINI_TIMEOUT_SECONDS"),
        default=DEFAULT_TIMEOUT_SECONDS,
    )
    thinking_level = _parse_thinking_level(
        os.getenv("GEMINI_THINKING_LEVEL"),
        default=DEFAULT_THINKING_LEVEL,
    )
    return GeminiConfig(
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
        thinking_level=thinking_level,
    )


def load_attack_guidance(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load ``configs/attack_guidance.json`` safely; return ``{}`` on failure."""
    guidance_path = (
        path
        if path is not None
        else (_default_repo_root() / "configs" / "attack_guidance.json")
    )
    try:
        raw = json.loads(guidance_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def scrub_sensitive_text(value: Any) -> str:
    """Remove IPv4, IPv6, and timestamp patterns as defense-in-depth."""
    text = str(value) if value is not None else ""
    text = _TIMESTAMP_RE.sub("[REDACTED_TIME]", text)
    text = _IPV4_RE.sub("[REDACTED_IP]", text)
    text = _IPV6_RE.sub("[REDACTED_IP]", text)
    return text


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0, ndigits: int = 4) -> float:
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return default


def build_sanitized_context(
    incident_report: dict[str, Any] | None,
    schema_report: dict[str, Any] | None = None,
    guidance_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a strictly allowlisted summary safe to send to Gemini.

    Included top-level fields ONLY:
    - ``match_level``
    - ``unreliable``
    - ``total_predicted_rows``
    - ``total_predicted_attacks``
    - ``entries`` (list of allowlisted attack summary dicts)

    Included entry fields ONLY:
    - ``predicted_attack``
    - ``severity``
    - ``row_count``
    - ``share_of_attacks``
    - ``avg_confidence``
    - ``meaning``
    - ``precautions``

    Explicitly excluded:
    - ``top_source_ips``, ``top_target_ips``, ``first_seen``, ``last_seen``
    - any raw CSV rows or unexpected extra keys
    - any IPv4/IPv6 addresses or timestamps embedded in text (regex-scrubbed)
    """
    report = incident_report if isinstance(incident_report, dict) else {}
    schema = schema_report if isinstance(schema_report, dict) else {}
    guidance = guidance_map if guidance_map is not None else load_attack_guidance()

    raw_match = report.get("match_level") or schema.get("match_level") or "Unknown"
    match_level = scrub_sensitive_text(raw_match)

    if "unreliable" in report:
        unreliable = bool(report.get("unreliable"))
    else:
        unreliable = match_level.startswith("Partial")

    raw_entries = report.get("entries")
    entries_out: list[dict[str, Any]] = []
    if isinstance(raw_entries, list):
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            attack_name_raw = str(item.get("predicted_attack", "Unknown"))
            guide = guidance.get(attack_name_raw, {})
            if not isinstance(guide, dict):
                guide = {}

            severity_raw = item.get("severity") or guide.get("severity") or "Unknown"
            meaning_raw = item.get("meaning") or guide.get("meaning") or "Guidance unavailable."

            precautions_raw = item.get("precautions")
            if not isinstance(precautions_raw, list) or not precautions_raw:
                precautions_raw = guide.get("precautions", [])
            precautions = [
                scrub_sensitive_text(p)
                for p in precautions_raw
                if p is not None and str(p).strip()
            ]

            entries_out.append(
                {
                    "predicted_attack": scrub_sensitive_text(attack_name_raw),
                    "severity": scrub_sensitive_text(severity_raw),
                    "row_count": _safe_int(item.get("row_count", 0)),
                    "share_of_attacks": _safe_float(item.get("share_of_attacks", 0.0)),
                    "avg_confidence": _safe_float(item.get("avg_confidence", 0.0)),
                    "meaning": scrub_sensitive_text(meaning_raw),
                    "precautions": precautions,
                }
            )

    return {
        "match_level": match_level,
        "unreliable": unreliable,
        "total_predicted_rows": _safe_int(report.get("total_predicted_rows", 0)),
        "total_predicted_attacks": _safe_int(report.get("total_predicted_attacks", 0)),
        "entries": entries_out,
    }


def _sanitize_history(
    history: list[dict[str, Any]] | None,
    max_turns: int = 12,
) -> list[dict[str, Any]]:
    if not history:
        return []
    contents: list[dict[str, Any]] = []
    for msg in history[-max_turns:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        text = scrub_sensitive_text(msg.get("content", "")).strip()
        if not text:
            continue
        gemini_role = "model" if role in ("assistant", "model") else "user"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})
    return contents


def build_request_payload(
    question: str,
    context: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    """Construct the Gemini ``generateContent`` REST payload from sanitized data."""
    safe_question = scrub_sensitive_text(question).strip()
    context_json = json.dumps(context, indent=2, sort_keys=True)

    user_prompt = (
        "Sanitized incident summary (aggregate counts and general guidance only; "
        "no raw rows, IP addresses, or timestamps):\n"
        f"```json\n{context_json}\n```\n\n"
        f"User question: {safe_question}"
    )

    contents = _sanitize_history(history)
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    generation_config: dict[str, Any] = {
        "temperature": 0.2,
        "maxOutputTokens": 1024,
    }
    if model and supports_thinking_level(model):
        effective_level = _parse_thinking_level(
            thinking_level,
            default=DEFAULT_THINKING_LEVEL,
        )
        generation_config["thinkingConfig"] = {"thinkingLevel": effective_level}

    return {
        "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTION}]},
        "contents": contents,
        "generationConfig": generation_config,
    }


def _redact_secret(message: str, secret: str) -> str:
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _format_http_error(code: int) -> str:
    if code == 400:
        return "Gemini rejected the request (HTTP 400). Check the configured model name and try again."
    if code in (401, 403):
        return (
            f"Gemini authentication failed (HTTP {code}). "
            "Verify that GEMINI_API_KEY in .env is valid and has access to the requested model."
        )
    if code == 404:
        return "The configured Gemini model was not found (HTTP 404). Check GEMINI_MODEL in .env."
    if code == 429:
        return "Gemini rate limit or quota exceeded (HTTP 429). Wait a moment and try again."
    if 500 <= code < 600:
        return f"Gemini service returned a temporary server error (HTTP {code}). Try again later."
    return f"Gemini request failed with HTTP {code}."


def _extract_response_text(data: dict[str, Any]) -> tuple[str | None, str | None]:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = data.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            return None, (
                f"Gemini blocked this request ({feedback.get('blockReason')}). "
                "Try rephrasing your question."
            )
        return None, "Gemini returned an empty response. Try asking a different question."

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts")
    if not isinstance(parts, list):
        return None, "Gemini returned an unexpected response format."

    texts = [
        part["text"].strip()
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip()
    ]
    if not texts:
        finish_reason = first.get("finishReason")
        if finish_reason and finish_reason != "STOP":
            return None, f"Gemini did not produce text (finish reason: {finish_reason})."
        return None, "Gemini returned no text content."

    return "\n\n".join(texts), None


def ask_gemini_analyst(
    question: str,
    incident_report: dict[str, Any] | None,
    schema_report: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    timeout: float | None = None,
    api_key: str | None = None,
    model: str | None = None,
    thinking_level: str | None = None,
) -> AnalystResponse:
    """Query the Gemini REST API with a strictly sanitized incident summary.

    Returns an :class:`AnalystResponse` without raising on missing keys,
    network errors, HTTP errors, or invalid JSON.
    """
    cfg = load_gemini_config()
    effective_key = (api_key if api_key is not None else cfg.api_key).strip()
    effective_model = (model if model is not None else cfg.model).strip() or DEFAULT_GEMINI_MODEL
    effective_timeout = (
        cfg.timeout_seconds
        if timeout is None
        else _parse_timeout_seconds(timeout, default=DEFAULT_TIMEOUT_SECONDS)
    )
    effective_thinking_level = _parse_thinking_level(
        thinking_level if thinking_level is not None else cfg.thinking_level,
        default=DEFAULT_THINKING_LEVEL,
    )

    if not effective_key:
        return AnalystResponse(
            ok=False,
            text="",
            error=(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and add "
                "your key to enable the Gemini Incident Analyst."
            ),
            missing_key=True,
            model=effective_model,
            context_sent=None,
        )

    if not _SAFE_MODEL_RE.match(effective_model):
        return AnalystResponse(
            ok=False,
            text="",
            error=(
                "GEMINI_MODEL contains unsupported characters. Use a valid model ID "
                "such as gemini-3.8-flash."
            ),
            missing_key=False,
            model=effective_model,
            context_sent=None,
        )

    cleaned_question = str(question or "").strip()
    if not cleaned_question:
        return AnalystResponse(
            ok=False,
            text="",
            error="Enter a question for the analyst before sending.",
            missing_key=False,
            model=effective_model,
            context_sent=None,
        )

    sanitized_context = build_sanitized_context(incident_report, schema_report)
    payload = build_request_payload(
        cleaned_question,
        sanitized_context,
        history=history,
        model=effective_model,
        thinking_level=effective_thinking_level,
    )
    body = json.dumps(payload).encode("utf-8")

    encoded_model = urllib.parse.quote(effective_model, safe="")
    url = f"{GEMINI_API_BASE_URL}/{encoded_model}:generateContent"

    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": effective_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=effective_timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return AnalystResponse(
            ok=False,
            text="",
            error=_format_http_error(exc.code),
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )
    except (TimeoutError, socket.timeout):
        return AnalystResponse(
            ok=False,
            text="",
            error=(
                f"Gemini request timed out after {effective_timeout:.0f} seconds. "
                "Check your network connection and try again."
            ),
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )
    except urllib.error.URLError as exc:
        reason = _redact_secret(str(exc.reason), effective_key)
        return AnalystResponse(
            ok=False,
            text="",
            error=f"Could not reach the Gemini API ({reason}).",
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )
    except Exception as exc:
        safe_msg = _redact_secret(type(exc).__name__, effective_key)
        return AnalystResponse(
            ok=False,
            text="",
            error=f"Unexpected error contacting Gemini ({safe_msg}).",
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError:
        return AnalystResponse(
            ok=False,
            text="",
            error="Gemini returned invalid JSON. Try again in a moment.",
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )

    if not isinstance(parsed, dict):
        return AnalystResponse(
            ok=False,
            text="",
            error="Gemini returned an unexpected JSON structure.",
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )

    text, extract_error = _extract_response_text(parsed)
    if extract_error is not None or text is None:
        return AnalystResponse(
            ok=False,
            text="",
            error=extract_error or "Gemini returned no response text.",
            missing_key=False,
            model=effective_model,
            context_sent=sanitized_context,
        )

    return AnalystResponse(
        ok=True,
        text=_redact_secret(text, effective_key),
        error=None,
        missing_key=False,
        model=effective_model,
        context_sent=sanitized_context,
    )
