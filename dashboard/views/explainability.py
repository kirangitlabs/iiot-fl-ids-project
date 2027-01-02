"""Explainability view (sidebar section 5): SHAP explanation for the selected sample."""

import os

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.charts import (
    build_global_shap_summary_figure,
    load_global_shap_summary,
)
from dashboard.shared import (
    DEFAULT_V2_MODEL_LABEL,
    DEFAULT_V2_MODEL_PATH,
    _build_explainer,
    _load_artifacts,
    _load_model,
    _load_single_sample,
    _score_single_sample,
)
from dashboard.styles import (
    render_empty_state,
    render_model_bar,
    render_section_card,
)
from src.explainability.shap_utils import explain_single_prediction
from src.utils.model_io import CheckpointLoadError


def render_explainability_tab(config: dict) -> None:
    """Render the Explainability view (sidebar section 5): SHAP explanation for the selected sample.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Explainability")
    st.caption(
        "Local single-sample SHAP attribution and precomputed global SHAP feature importance."
    )

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        models_dir = config["paths"]["models_dir"]
        shap_plots_dir = config["paths"]["shap_plots_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        model_path = DEFAULT_V2_MODEL_PATH
        background_path = os.path.join(artifacts_dir, "shap_background.npy")

        # Always built from the persisted background array — the dashboard
        # never re-samples a background set (SDS §14.10 / §18 / §22).
        explainer = _build_explainer(model_path, background_path)
        model = _load_model(model_path)

        test_indices, feature_columns, _, class_mapping = _load_artifacts(
            artifacts_dir
        )
        num_test_samples = int(len(np.asarray(test_indices)))

        # The selector on Tab 2 writes a position within the full test split.
        # It is resolved through test_indices.pkl by _load_single_sample, so
        # position 1000 is the 1000th held-out row — never clamped to the last
        # row of a truncated 500-sample tensor.
        sample_index = int(st.session_state.get("sample_index", 0))
        if sample_index < 0 or sample_index >= num_test_samples:
            raise IndexError(
                f"Test row position {sample_index} is outside the test split "
                f"(0..{num_test_samples - 1})."
            )

        # The exact same prepared tensor Tab 2 scored: same helper, same
        # arguments, cached on the position.
        X_sample, true_class_name, raw_row = _load_single_sample(
            processed_path, artifacts_dir, sample_index
        )

        # Shared scoring helper: same convention as the Explorer tab.
        predicted_index, predicted_class_name, probabilities = (
            _score_single_sample(model, X_sample, class_mapping)
        )

        processed_row_index = int(raw_row.index[0])
        render_model_bar(
            DEFAULT_V2_MODEL_LABEL,
            f"Local explanation for test split position #{sample_index} "
            f"(processed row index {processed_row_index:,})",
        )
        render_section_card(
            "Local Single-Sample Explanation",
            f"Explaining test split position #{sample_index} "
            f"(processed row index {processed_row_index:,}) — the sample "
            "selected on the Dataset & Model Explorer tab.",
            subtitle=f"Model (local explanation): {DEFAULT_V2_MODEL_LABEL}",
        )

        with st.container(border=True):
            st.caption("Selected sample summary")
            detail_row = st.columns(4)
            detail_row[0].metric("Test split position", f"{sample_index:,}")
            detail_row[1].metric("Predicted class", predicted_class_name)
            detail_row[2].metric("True class", true_class_name)
            detail_row[3].metric(
                "Confidence", f"{float(probabilities[predicted_index]):.4f}"
            )

        shap_values = explain_single_prediction(model, explainer, X_sample)

        # Mean absolute contribution across classes for this one sample.
        contributions = np.mean(
            [np.abs(np.asarray(sv)[0]) for sv in shap_values], axis=0
        )
        top_n = min(20, len(contributions))
        order = np.argsort(contributions)[::-1][:top_n]

        with st.container(border=True):
            st.subheader(f"Top {top_n} contributing features for this prediction")
            st.caption(
                f"Mean absolute SHAP value across all classes for test split "
                f"position #{sample_index} ({DEFAULT_V2_MODEL_LABEL})."
            )
            st.bar_chart(
                pd.DataFrame(
                    {"mean |SHAP value|": contributions[order]},
                    index=[feature_columns[i] for i in order],
                ),
                horizontal=True,
            )

        st.divider()
        summary_csv_path = os.path.join(shap_plots_dir, "shap_summary_values.csv")
        with st.container(border=True):
            st.subheader(
                "Global SHAP summary (generated from the Centralized CNN-GRU model)"
            )
            st.caption(
                "These precomputed global SHAP values were computed offline from the "
                "Centralized CNN-GRU model, whereas the single-sample explanation "
                f"above uses {DEFAULT_V2_MODEL_LABEL}."
            )
            try:
                global_shap_df = load_global_shap_summary(shap_plots_dir)
                st.plotly_chart(
                    build_global_shap_summary_figure(global_shap_df),
                    use_container_width=True,
                )
            except FileNotFoundError:
                render_empty_state(
                    "Global SHAP summary unavailable",
                    f"CSV not found at '{summary_csv_path}'. "
                    "Run experiments/compute_global_shap_values_v2.py to generate it.",
                )
            except ValueError as exc:
                render_empty_state(
                    "Global SHAP summary could not be loaded",
                    str(exc),
                )

    except CheckpointLoadError as exc:
        st.error(f"Model checkpoint could not be loaded: {exc}")
    except FileNotFoundError as exc:
        # A missing model is a different remedy from missing SHAP artifacts;
        # the loader's model messages name the training script to run.
        if "model" in str(exc).lower():
            st.error(str(exc))
        else:
            st.error(
                "SHAP artifacts not found. "
                "Run experiments/run_explainability.py first."
            )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Explainability tab could not render: {exc}")
