"""Streamlit chat component for the optional Gemini Incident Analyst."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import streamlit as st

from src.assistant.analyst import (
    ask_gemini_analyst,
    build_sanitized_context,
    load_gemini_config,
)

_HISTORY_KEY = "analyst_chat_history"
_CONTEXT_SIG_KEY = "analyst_chat_context_sig"
_MAX_HISTORY_MESSAGES = 20
_SUGGESTED_QUESTIONS = (
    "Summarize the main risks",
    "What should I check first?",
    "Explain confidence and reliability",
)


def _trim_history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(messages) <= _MAX_HISTORY_MESSAGES:
        return messages
    return messages[-_MAX_HISTORY_MESSAGES:]


def render_analyst_chat(
    incident_report: dict[str, Any] | None,
    schema_report: dict[str, Any] | None = None,
) -> None:
    """Render an optional Gemini chat panel for the current incident report.

    Sends only sanitized aggregate counts and attack guidance (no raw CSV rows,
    no source/target IPs, and no timestamps). If ``GEMINI_API_KEY`` is missing,
    renders an informational setup note and never calls the network.
    """
    st.subheader("Gemini Incident Analyst (Optional)")

    config = load_gemini_config()
    if not config.api_key:
        st.info(
            "Gemini Incident Analyst is disabled because GEMINI_API_KEY is not set. "
            "To enable it locally, copy `.env.example` to `.env`, set `GEMINI_API_KEY` "
            "(and optionally `GEMINI_MODEL=gemini-3.8-flash`, `GEMINI_TIMEOUT_SECONDS=60`, "
            "`GEMINI_THINKING_LEVEL=low`), then restart Streamlit. "
            "Only sanitized aggregate counts and general guidance are ever sent; raw rows, "
            "IP addresses, and timestamps are excluded."
        )
        return

    sanitized_context = build_sanitized_context(incident_report, schema_report)
    st.caption(
        f"Model: `{config.model}` | Privacy filter active: only match level, row counts, "
        "shares, average confidence, and general attack guidance are sent to Gemini "
        "(no raw rows, source/target IPs, or timestamps)."
    )

    if sanitized_context.get("unreliable"):
        st.warning(
            "The current incident report is marked unreliable due to a partial schema match. "
            "Treat analyst guidance accordingly."
        )

    with st.expander("View sanitized payload sent to Gemini", expanded=False):
        st.json(sanitized_context)

    context_sig = hashlib.sha256(
        json.dumps(sanitized_context, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    if (
        st.session_state.get(_CONTEXT_SIG_KEY) != context_sig
        or _HISTORY_KEY not in st.session_state
        or not isinstance(st.session_state[_HISTORY_KEY], list)
    ):
        st.session_state[_CONTEXT_SIG_KEY] = context_sig
        st.session_state[_HISTORY_KEY] = []

    history: list[dict[str, str]] = st.session_state[_HISTORY_KEY]

    header_cols = st.columns([4, 1])
    with header_cols[0]:
        st.caption("Ask a follow-up question about this incident summary.")
    with header_cols[1]:
        if history and st.button(
            "Clear chat", key="analyst_chat_clear", use_container_width=True
        ):
            st.session_state[_HISTORY_KEY] = []
            st.rerun()

    selected_prompt: str | None = None
    prompt_cols = st.columns(len(_SUGGESTED_QUESTIONS))
    for idx, suggestion in enumerate(_SUGGESTED_QUESTIONS):
        with prompt_cols[idx]:
            if st.button(
                suggestion,
                key=f"analyst_suggestion_{idx}",
                use_container_width=True,
            ):
                selected_prompt = suggestion

    for msg in history:
        role = msg.get("role", "assistant")
        if role not in ("user", "assistant"):
            role = "assistant"
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))

    typed_prompt = st.chat_input("Ask about the predicted attacks and recommended checks")
    user_question = (typed_prompt or selected_prompt or "").strip()

    if not user_question:
        return

    with st.chat_message("user"):
        st.markdown(user_question)

    prior_history = list(history)
    with st.chat_message("assistant"):
        with st.spinner("Querying Gemini..."):
            response = ask_gemini_analyst(
                question=user_question,
                incident_report=incident_report,
                schema_report=schema_report,
                history=prior_history,
                timeout=config.timeout_seconds,
                api_key=config.api_key,
                model=config.model,
                thinking_level=config.thinking_level,
            )

        if response.ok:
            st.markdown(response.text)
            history.append({"role": "user", "content": user_question})
            history.append({"role": "assistant", "content": response.text})
            st.session_state[_HISTORY_KEY] = _trim_history(history)
        else:
            st.error(response.error or "Unable to get a response from Gemini.")
