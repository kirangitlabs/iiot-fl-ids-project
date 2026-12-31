"""Individual tab view renderers for the SecureNet-IIoT dashboard.

Placed under ``dashboard/views/`` (not ``dashboard/pages/``) so Streamlit does
not register duplicate multipage sidebar entries alongside the radio menu in
``dashboard/app.py``.
"""

from dashboard.views.comparison import render_comparison_tab
from dashboard.views.explainability import render_explainability_tab
from dashboard.views.explorer import render_explorer_tab
from dashboard.views.live_prediction import (
    _render_live_prediction_explanation,
    render_live_prediction_tab,
)
from dashboard.views.overview import render_overview_tab

__all__ = [
    "render_overview_tab",
    "render_explorer_tab",
    "render_comparison_tab",
    "render_live_prediction_tab",
    "_render_live_prediction_explanation",
    "render_explainability_tab",
]
