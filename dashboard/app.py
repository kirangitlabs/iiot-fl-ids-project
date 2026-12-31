"""Streamlit dashboard for the IIoT Federated IDS project.

Implements SDS Section 18's four-tab specification, plus a fifth,
user-facing tab: **Live Prediction**, which runs an uploaded network-traffic
CSV through the persisted preprocessing artifacts and the persisted federated
global model. That tab is read-only in exactly the same sense as the other
four — it loads fitted encoders, it never fits them, and it never trains.

**Read-only enforcement (SDS Section 18, absolute rule).** This module never
calls ``train_centralized_model``, ``run_federated_simulation``,
``partition_iid``, ``run_preprocessing_pipeline`` or
``generate_shap_explanations``. It reads exclusively from ``outputs/`` and
``data/processed/``, and calls only the two read-only utilities Section 11
permits: ``prepare_model_ready_data`` and ``explain_single_prediction``.

**Per-tab isolation.** Every tab loads its own artifacts inside its own
``try``/``except`` and reports a missing artifact with ``st.error``. Deleting
one artifact degrades exactly one tab; the other four still render
(SDS Section 21 Milestone 10 tests precisely this).

**Background sampling is never performed here.** Tab 4's
``shap.GradientExplainer`` is always constructed from the persisted
``outputs/artifacts/shap_background.npy`` written by
``experiments/run_explainability.py`` (SDS Sections 14.10, 18 and 22).

Usage:
    streamlit run dashboard/app.py
"""

import os
import sys

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from dashboard.shared import (
    DEFAULT_V2_MODEL_LABEL,
    DEFAULT_V2_MODEL_PATH,
    MAX_UPLOAD_BYTES,
    _build_explainer,
    _load_artifacts,
    _load_background,
    _load_config,
    _load_dataset_preview,
    _load_inference_bundle,
    _load_model,
    _load_processed_frame,
    _load_single_sample,
    _load_single_sample_cached,
    _load_split_sizes,
    _parse_uploaded_csv,
    _predict_uploaded_file,
    _prepare_test_row,
    _processed_frame_signature,
    _read_json_artifact,
    _read_pickle_artifact,
    _reverse_class_mapping,
    _scaler_is_available,
    _score_single_sample,
)
from dashboard.styles import (
    apply_dashboard_styles,
    render_app_subtitle,
    render_sidebar_footer,
    render_sidebar_header,
)
from dashboard.views.comparison import render_comparison_tab
from dashboard.views.explainability import render_explainability_tab
from dashboard.views.explorer import render_explorer_tab
from dashboard.views.live_prediction import (
    _render_live_prediction_explanation,
    render_live_prediction_tab,
)
from dashboard.views.overview import render_overview_tab


def main() -> None:
    """Render the dashboard's five tabs."""

    # MUST be the first Streamlit command
    st.set_page_config(
        page_title="IIoT Federated IDS Dashboard",
        layout="wide",
    )

    apply_dashboard_styles()

    # Load configuration AFTER set_page_config()
    config = dict(_load_config())
    # Point dashboard strictly to the leak-fixed 66-feature v2 outputs.
    config["paths"] = {
        **config["paths"],
        "processed_data_dir": os.path.join("data", "processed_v2"),
        "processed_data_file": "edge_iiotset_processed_66f.parquet",
        "artifacts_dir": os.path.join("outputs", "artifacts_v2"),
        "results_dir": os.path.join("outputs", "results_v2"),
        "shap_plots_dir": os.path.join("outputs", "results_v2", "shap_plots"),
    }

    st.title(config["dashboard"]["title"])
    render_app_subtitle(
        "Simulated federated learning intrusion detection on Edge-IIoTset (66-feature v2 pipeline)"
    )

    render_sidebar_header(
        "SecureNet-IIoT",
        "Federated IDS Monitor",
    )

    section = st.sidebar.radio(
        "Navigation",
        [
            "Project Overview",
            "Dataset & Model Explorer",
            "FL vs. Centralized",
            "Live Prediction",
            "Explainability",
        ],
        key="active_section",
    )

    render_sidebar_footer(DEFAULT_V2_MODEL_LABEL)

    if section == "Project Overview":
        render_overview_tab(config)
    elif section == "Dataset & Model Explorer":
        render_explorer_tab(config)
    elif section == "FL vs. Centralized":
        render_comparison_tab(config)
    elif section == "Explainability":
        render_explainability_tab(config)
    elif section == "Live Prediction":
        render_live_prediction_tab(config)


if __name__ == "__main__":
    main()
