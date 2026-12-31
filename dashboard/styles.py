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
    margin-top: 0.9rem;
    margin-bottom: 0.55rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid {BORDER_MUTED};
}}

h3 {{
    color: {ACCENT};
    font-size: 1.05rem;
    font-weight: 600;
    margin-top: 0.85rem;
    margin-bottom: 0.4rem;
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
    margin: 1rem 0;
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

/* Reusable section card */
.sn-section-card {{
    background-color: {SURFACE_WHITE};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0 0.85rem 0;
}}

.sn-section-card-header {{
    margin-bottom: 0.45rem;
}}

.sn-section-card-title {{
    color: {TEXT_PRIMARY};
    font-size: 0.96rem;
    font-weight: 600;
    line-height: 1.3;
}}

.sn-section-card-subtitle {{
    color: {TEXT_MUTED};
    font-size: 0.8rem;
    margin-top: 0.15rem;
    line-height: 1.35;
}}

.sn-section-card-body {{
    color: {TEXT_PRIMARY};
    font-size: 0.86rem;
    line-height: 1.45;
}}

/* Numbered step indicator */
.sn-step-indicator {{
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {BORDER};
    border-radius: 6px;
    padding: 0.6rem 0.85rem;
    margin: 0.75rem 0 0.6rem 0;
}}

.sn-step-indicator--active {{
    background-color: {ACCENT_TINT};
    border-color: {BORDER};
    border-left-color: {ACCENT};
}}

.sn-step-indicator--done {{
    background-color: {OK_BG};
    border-color: {BORDER};
    border-left-color: {OK_BORDER};
}}

.sn-step-number {{
    flex: 0 0 auto;
    width: 1.55rem;
    height: 1.55rem;
    border-radius: 50%;
    background-color: {SURFACE_WHITE};
    border: 1px solid {BORDER};
    color: {TEXT_MUTED};
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    line-height: 1;
    margin-top: 0.05rem;
    font-variant-numeric: tabular-nums;
}}

.sn-step-indicator--active .sn-step-number {{
    background-color: {ACCENT};
    border-color: {ACCENT};
    color: {SURFACE_WHITE};
}}

.sn-step-indicator--done .sn-step-number {{
    background-color: {OK_BORDER};
    border-color: {OK_BORDER};
    color: {SURFACE_WHITE};
}}

.sn-step-content {{
    min-width: 0;
}}

.sn-step-title {{
    color: {TEXT_PRIMARY};
    font-size: 0.94rem;
    font-weight: 600;
    line-height: 1.3;
}}

.sn-step-description {{
    color: {TEXT_MUTED};
    font-size: 0.81rem;
    margin-top: 0.15rem;
    line-height: 1.4;
}}

/* Empty state placeholder */
.sn-empty-state {{
    background-color: {SURFACE};
    border: 1px dashed {BORDER};
    border-radius: 6px;
    padding: 1.5rem 1.25rem;
    text-align: center;
    margin: 0.75rem 0 1rem 0;
}}

.sn-empty-state-title {{
    color: {TEXT_PRIMARY};
    font-size: 0.96rem;
    font-weight: 600;
    line-height: 1.35;
}}

.sn-empty-state-message {{
    color: {TEXT_MUTED};
    font-size: 0.84rem;
    margin-top: 0.3rem;
    line-height: 1.45;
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


def render_section_card(
    title: str,
    body: str,
    subtitle: str | None = None,
) -> None:
    """Render a flat bordered card for grouping a short block of related text.

    Use for self-contained callouts, summaries, or metadata sections where
    content fits in text form rather than wrapping sibling Streamlit widgets.
    """
    subtitle_html = (
        f'<div class="sn-section-card-subtitle">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f'<div class="sn-section-card">'
        f'<div class="sn-section-card-header">'
        f'<div class="sn-section-card-title">{html.escape(title)}</div>'
        f"{subtitle_html}"
        f"</div>"
        f'<div class="sn-section-card-body">{html.escape(body)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_step_indicator(
    step: int,
    title: str,
    description: str | None = None,
    status: str = "active",
) -> None:
    """Render a numbered step header for multi-step workflows.

    Use to label sequential stages (such as Live Prediction's Review mappings,
    Compatibility checks, Summary, and Incident Report). ``status`` accepts
    ``"active"``, ``"done"``, or ``"pending"``.
    """
    modifier = {
        "active": " sn-step-indicator--active",
        "done": " sn-step-indicator--done",
        "pending": "",
    }.get(status, "")
    description_html = (
        f'<div class="sn-step-description">{html.escape(description)}</div>'
        if description
        else ""
    )
    st.markdown(
        f'<div class="sn-step-indicator{modifier}">'
        f'<div class="sn-step-number">{int(step)}</div>'
        f'<div class="sn-step-content">'
        f'<div class="sn-step-title">{html.escape(title)}</div>'
        f"{description_html}"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str | None = None) -> None:
    """Render a flat dashed placeholder panel when a tab or section has no data.

    Use before user input is provided (for example, prompting the user to
    upload a CSV file) or when an optional artifact is unavailable.
    """
    message_html = (
        f'<div class="sn-empty-state-message">{html.escape(message)}</div>'
        if message
        else ""
    )
    st.markdown(
        f'<div class="sn-empty-state">'
        f'<div class="sn-empty-state-title">{html.escape(title)}</div>'
        f"{message_html}"
        f"</div>",
        unsafe_allow_html=True,
    )
