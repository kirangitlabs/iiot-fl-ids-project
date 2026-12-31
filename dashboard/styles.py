"""Clean, flat Streamlit styling for the SecureNet-IIoT dashboard.

Uses a cohesive neutral slate and blue solid palette (flat solid colors only)
and zero emojis. Call :func:`apply_dashboard_styles` once from
``dashboard/app.py`` after ``st.set_page_config()``.
"""

from __future__ import annotations

import html

import streamlit as st

ACCENT = "#1e3a5f"
ACCENT_DARK = "#162d4a"
ACCENT_TINT = "#eef3f8"
SURFACE = "#f6f8fa"
SURFACE_WHITE = "#ffffff"
BORDER = "#d0d7de"
BORDER_MUTED = "#d8dee4"
TEXT_PRIMARY = "#1f2328"
TEXT_MUTED = "#57606a"
INFO_BG = "#f0f5fa"
INFO_BORDER = "#1e3a5f"
WARN_BG = "#fdf8ec"
WARN_BORDER = "#9a6700"
ERR_BG = "#fdf2f2"
ERR_BORDER = "#b42318"
OK_BG = "#f0f8f3"
OK_BORDER = "#1a7f37"

_DASHBOARD_CSS = f"""
<style>
/* Base layout and typography */
html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: {TEXT_PRIMARY};
}}

.stApp {{
    background-color: {SURFACE_WHITE};
}}

.main .block-container {{
    padding-top: 1.75rem;
    padding-bottom: 2.75rem;
    padding-left: 2.25rem;
    padding-right: 2.25rem;
    max-width: 1280px;
}}

/* Heading hierarchy */
h1 {{
    color: {ACCENT};
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    margin-bottom: 0.25rem;
    padding-bottom: 0.45rem;
    border-bottom: 2px solid {ACCENT};
}}

h2 {{
    color: {TEXT_PRIMARY};
    font-size: 1.35rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin-top: 1.25rem;
    margin-bottom: 0.65rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid {BORDER_MUTED};
}}

h3 {{
    color: {ACCENT};
    font-size: 1.05rem;
    font-weight: 600;
    margin-top: 1.15rem;
    margin-bottom: 0.45rem;
}}

/* Sidebar styling */
[data-testid="stSidebar"] {{
    background-color: {SURFACE};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {TEXT_MUTED};
    margin-bottom: 0.35rem;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 0.42rem 0.65rem;
    margin-bottom: 0.2rem;
    transition: background-color 0.12s ease, border-color 0.12s ease;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {{
    background-color: {ACCENT_TINT};
    border-color: {BORDER};
}}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) {{
    background-color: {ACCENT_TINT};
    border-color: {ACCENT};
    font-weight: 600;
}}

/* Brand and metadata blocks */
.sn-sidebar-brand {{
    padding: 0.25rem 0 0.75rem 0;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid {BORDER};
}}

.sn-sidebar-brand-title {{
    font-size: 1.05rem;
    font-weight: 700;
    color: {ACCENT};
    letter-spacing: -0.01em;
    line-height: 1.25;
}}

.sn-sidebar-brand-sub {{
    font-size: 0.76rem;
    color: {TEXT_MUTED};
    margin-top: 0.2rem;
    line-height: 1.35;
}}

.sn-sidebar-card {{
    background-color: {SURFACE_WHITE};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
    padding: 0.65rem 0.75rem;
    margin-top: 1rem;
}}

.sn-sidebar-card-label {{
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {TEXT_MUTED};
    margin-bottom: 0.2rem;
}}

.sn-sidebar-card-value {{
    font-size: 0.8rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    line-height: 1.35;
}}

.sn-sidebar-card-note {{
    font-size: 0.74rem;
    color: {TEXT_MUTED};
    margin-top: 0.35rem;
    line-height: 1.35;
}}

.sn-app-subtitle {{
    color: {TEXT_MUTED};
    font-size: 0.88rem;
    margin-top: 0.15rem;
    margin-bottom: 0.9rem;
}}

.sn-model-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
    padding: 0.45rem 0.75rem;
    margin: 0.35rem 0 0.85rem 0;
    font-size: 0.82rem;
    color: {TEXT_PRIMARY};
}}

.sn-model-bar-label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {ACCENT};
}}

.sn-model-bar-detail {{
    color: {TEXT_MUTED};
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-top: 3px solid {ACCENT};
    border-radius: 6px;
    padding: 0.75rem 0.9rem;
}}

[data-testid="stMetricLabel"] {{
    color: {TEXT_MUTED};
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}}

[data-testid="stMetricValue"] {{
    color: {TEXT_PRIMARY};
    font-size: 1.45rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}}

/* Alert and banner spacing */
[data-testid="stAlert"] {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 0.7rem 0.95rem;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
}}

[data-testid="stNotificationContentInfo"],
div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]) {{
    background-color: {INFO_BG};
    border-left: 4px solid {INFO_BORDER};
}}

div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) {{
    background-color: {WARN_BG};
    border-left: 4px solid {WARN_BORDER};
}}

div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) {{
    background-color: {ERR_BG};
    border-left: 4px solid {ERR_BORDER};
}}

div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) {{
    background-color: {OK_BG};
    border-left: 4px solid {OK_BORDER};
}}

/* Buttons */
.stButton > button,
.stDownloadButton > button {{
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 0.42rem 0.9rem;
    border: 1px solid {BORDER};
    background-color: {SURFACE_WHITE};
    color: {TEXT_PRIMARY};
    transition: background-color 0.12s ease, border-color 0.12s ease;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    background-color: {ACCENT_TINT};
    border-color: {ACCENT};
    color: {ACCENT};
}}

.stButton > button[kind="primary"] {{
    background-color: {ACCENT};
    border-color: {ACCENT};
    color: {SURFACE_WHITE};
}}

.stButton > button[kind="primary"]:hover {{
    background-color: {ACCENT_DARK};
    border-color: {ACCENT_DARK};
    color: {SURFACE_WHITE};
}}

.stButton > button:disabled {{
    background-color: {SURFACE};
    border-color: {BORDER_MUTED};
    color: {TEXT_MUTED};
}}

/* Expanders */
[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    background-color: {SURFACE_WHITE};
    margin-top: 0.5rem;
    margin-bottom: 0.65rem;
}}

[data-testid="stExpander"] summary {{
    font-weight: 600;
    font-size: 0.9rem;
    color: {TEXT_PRIMARY};
}}

[data-testid="stExpander"] summary:hover {{
    color: {ACCENT};
}}

/* File uploader */
[data-testid="stFileUploader"] section {{
    background-color: {SURFACE};
    border: 1px dashed {BORDER};
    border-radius: 6px;
    padding: 0.85rem 1rem;
}}

/* Code blocks and static tables */
[data-testid="stCodeBlock"] pre {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

[data-testid="stTable"] table {{
    border-collapse: collapse;
    border: 1px solid {BORDER};
    font-size: 0.86rem;
}}

[data-testid="stTable"] th {{
    background-color: {SURFACE};
    color: {TEXT_PRIMARY};
    font-weight: 600;
    border-bottom: 2px solid {BORDER};
    padding: 0.5rem 0.65rem;
}}

[data-testid="stTable"] td {{
    border-bottom: 1px solid {BORDER_MUTED};
    padding: 0.45rem 0.65rem;
    font-variant-numeric: tabular-nums;
}}

/* Dividers and captions */
hr {{
    border: none;
    border-top: 1px solid {BORDER_MUTED};
    margin: 1.25rem 0;
}}

[data-testid="stCaptionContainer"] {{
    color: {TEXT_MUTED};
    font-size: 0.83rem;
    line-height: 1.45;
}}

/* Chat message framing */
[data-testid="stChatMessage"] {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.55rem;
}}
</style>
"""


def apply_dashboard_styles() -> None:
    """Inject the flat neutral slate/blue CSS theme once per page run."""
    st.markdown(_DASHBOARD_CSS, unsafe_allow_html=True)


def render_app_subtitle(text: str) -> None:
    """Render a muted subtitle directly beneath the main application title."""
    st.markdown(
        f'<div class="sn-app-subtitle">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_header(title: str, subtitle: str) -> None:
    """Render a clean brand header block at the top of the sidebar."""
    st.sidebar.markdown(
        f'<div class="sn-sidebar-brand">'
        f'<div class="sn-sidebar-brand-title">{html.escape(title)}</div>'
        f'<div class="sn-sidebar-brand-sub">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_footer(model_label: str) -> None:
    """Render a compact metadata card at the bottom of the sidebar."""
    st.sidebar.markdown(
        f'<div class="sn-sidebar-card">'
        f'<div class="sn-sidebar-card-label">Default Detector</div>'
        f'<div class="sn-sidebar-card-value">{html.escape(model_label)}</div>'
        f'<div class="sn-sidebar-card-note">'
        f"Read-only passive monitoring mode. No training or traffic blocking occurs."
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_model_bar(label: str, detail: str | None = None) -> None:
    """Render a flat inline bar identifying the active model for a view."""
    detail_html = (
        f' <span class="sn-model-bar-detail">| {html.escape(detail)}</span>'
        if detail
        else ""
    )
    st.markdown(
        f'<div class="sn-model-bar">'
        f'<span class="sn-model-bar-label">Model</span>'
        f"<span>{html.escape(label)}</span>"
        f"{detail_html}"
        f"</div>",
        unsafe_allow_html=True,
    )
