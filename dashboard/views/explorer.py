"""Tab 2: Dataset preview and per-sample model prediction."""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import (
    DEFAULT_V2_MODEL_LABEL,
    DEFAULT_V2_MODEL_PATH,
    _load_artifacts,
    _load_dataset_preview,
    _load_model,
    _load_single_sample,
    _processed_frame_signature,
    _reverse_class_mapping,
    _scaler_is_available,
    _score_single_sample,
)
from dashboard.styles import (
    ACCENT,
    BORDER_MUTED,
    SURFACE_WHITE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    render_model_bar,
    render_section_card,
    render_step_indicator,
)


def _build_probability_chart(
    probability_frame: pd.DataFrame,
    predicted_class_name: str,
) -> go.Figure:
    """Build a flat horizontal Plotly bar chart for class probabilities."""
    ordered = probability_frame.sort_values("probability", ascending=True)
    classes = ordered.index.tolist()
    values = ordered["probability"].astype(float).tolist()
    colors = [
        ACCENT if cls_name == predicted_class_name else "#b6c2cf"
        for cls_name in classes
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{val:.4f}" for val in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    max_val = max(values) if values else 1.0
    fig.update_layout(
        height=max(300, len(classes) * 28 + 60),
        margin=dict(l=12, r=56, t=16, b=36),
        plot_bgcolor=SURFACE_WHITE,
        paper_bgcolor=SURFACE_WHITE,
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
            color=TEXT_PRIMARY,
            size=12,
        ),
        xaxis=dict(
            title=dict(text="Probability", font=dict(color=TEXT_MUTED, size=12)),
            range=[0, min(1.18, max(0.15, max_val * 1.18))],
            gridcolor=BORDER_MUTED,
            zerolinecolor=BORDER_MUTED,
            tickfont=dict(color=TEXT_MUTED, size=11),
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(color=TEXT_PRIMARY, size=11),
        ),
        showlegend=False,
    )
    return fig


def render_explorer_tab(config: dict) -> None:
    """Render Tab 2: dataset preview and per-sample federated prediction.

    Purpose:
        Show the processed dataset's preview, shape, feature list and class
        count, then let the user select one held-out test row, prepare it
        through ``prepare_model_ready_data`` exactly as inference does, and run
        it through the saved federated global model. No retraining occurs.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Dataset & Model Explorer")
    st.caption(
        "Inspect the processed Edge-IIoTset dataset and run read-only "
        "inference on a single held-out test row."
    )

    try:
        models_dir = config["paths"]["models_dir"]
        artifacts_dir = config["paths"]["artifacts_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        test_indices, feature_columns, _, class_mapping = _load_artifacts(
            artifacts_dir
        )
        preview, num_total_rows, num_total_columns = _load_dataset_preview(
            processed_path,
            _processed_frame_signature(processed_path),
            num_rows=50,
            stratified=True,
        )

        render_step_indicator(
            1,
            "Dataset overview",
            "Dimensions, feature count, and preview of the processed dataset.",
            status="done",
        )

        shape_row = st.columns(4)
        shape_row[0].metric("Rows", f"{num_total_rows:,}")
        shape_row[1].metric("Columns", num_total_columns)
        shape_row[2].metric("Features", len(feature_columns))
        shape_row[3].metric("Classes", len(class_mapping))

        st.subheader("Dataset preview")
        n_preview_classes = (
            int(preview["label"].nunique()) if "label" in preview.columns else 0
        )
        st.caption(
            f"Showing {len(preview)} stratified sample rows across "
            f"{n_preview_classes} classes (processed dataset shape: "
            f"{num_total_rows:,} x {num_total_columns}). "
            "Sampled across all classes because the leading rows in the file "
            "are mostly Normal."
        )
        if "label" in preview.columns:
            display_cols = ["label"] + [
                c for c in preview.columns if c != "label"
            ]
            preview_display = preview[display_cols]
        else:
            preview_display = preview
        st.dataframe(preview_display, use_container_width=True)

        with st.expander(f"Feature list ({len(feature_columns)} features)"):
            st.dataframe(
                pd.DataFrame(
                    {"feature": feature_columns},
                    index=range(1, len(feature_columns) + 1),
                ),
                use_container_width=True,
            )

        if not _scaler_is_available(artifacts_dir):
            # Reported, not applied: the processed dataset on disk is already
            # scaled with this artifact, so transforming again would corrupt
            # the sample before it reaches the model.
            st.warning(
                "scaler.pkl not found in outputs/artifacts/. The processed "
                "dataset is already scaled, so predictions below are "
                "unaffected."
            )

        st.divider()
        num_test_samples = int(len(np.asarray(test_indices)))
        render_step_indicator(
            2,
            "Sample selector",
            f"Choose a held-out test row ({num_test_samples:,} available rows).",
            status="active",
        )

        selector_col, info_col = st.columns([1, 2])
        with selector_col:
            # Shared across tabs via session_state so Tab 4 explains the sample
            # selected here (SDS §18, Tab 4).
            selected_position = st.number_input(
                "Test split row position",
                min_value=0,
                max_value=num_test_samples - 1,
                value=int(st.session_state.get("sample_index", 0)),
                step=1,
            )
            selected_position = int(selected_position)
            st.session_state["sample_index"] = selected_position

        with info_col:
            render_section_card(
                "Shared sample selection",
                (
                    f"Currently inspecting held-out test row #{selected_position:,} "
                    f"of {num_test_samples:,}. This selection is linked with the "
                    "Explainability tab so SHAP values describe the same sample."
                ),
                subtitle="Held-out test split (read-only inference)",
            )

        model_path = DEFAULT_V2_MODEL_PATH
        model = _load_model(model_path)

        # Prepared through the project's single tensor-preparation function,
        # so this input matches the evaluation pipeline's exactly.
        X_sample, true_class_name, raw_row = _load_single_sample(
            processed_path, artifacts_dir, selected_position
        )

        # Shared scoring helper: same convention as the Explainability tab.
        predicted_index, predicted_class_name, probabilities = (
            _score_single_sample(model, X_sample, class_mapping)
        )

        # Reverse lookup with keys cast to int (SDS §18, Tab 2).
        reverse_mapping = _reverse_class_mapping(class_mapping)

        st.divider()
        render_step_indicator(
            3,
            "Prediction & class probabilities",
            "Predicted class, ground-truth label, and full probability distribution.",
            status="done",
        )
        render_model_bar(DEFAULT_V2_MODEL_LABEL)

        confidence = float(probabilities[predicted_index])
        is_match = predicted_class_name == true_class_name
        prediction_row = st.columns(4)
        prediction_row[0].metric("Predicted class", predicted_class_name)
        prediction_row[1].metric("True class", true_class_name)
        prediction_row[2].metric("Confidence", f"{confidence:.4f}")
        prediction_row[3].metric(
            "Match", "Correct" if is_match else "Mismatch"
        )

        st.subheader("Prediction probabilities")
        probability_frame = pd.DataFrame(
            {"probability": probabilities},
            index=[
                reverse_mapping[index] for index in range(len(probabilities))
            ],
        )

        chart_col, table_col = st.columns([3, 2])
        with chart_col:
            prob_fig = _build_probability_chart(
                probability_frame, predicted_class_name
            )
            st.plotly_chart(prob_fig, use_container_width=True)
        with table_col:
            st.caption("Sorted class probabilities (exact values)")
            st.dataframe(
                probability_frame.sort_values("probability", ascending=False),
                use_container_width=True,
                height=max(300, len(probability_frame) * 28 + 60),
            )

        with st.expander("Selected row (processed feature values)"):
            st.dataframe(raw_row.T, use_container_width=True)

    except FileNotFoundError:
        st.error(
            "Trained model or test data not found. "
            "Run experiments/run_federated.py and "
            "experiments/run_preprocessing.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Dataset & Model Explorer tab could not render: {exc}")
