"""Tab 2: Dataset preview and per-sample model prediction."""

import os

import numpy as np
import pandas as pd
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
from dashboard.styles import render_model_bar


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
            processed_path, _processed_frame_signature(processed_path)
        )

        st.subheader("Dataset preview")
        st.dataframe(preview, use_container_width=True)

        shape_row = st.columns(3)
        shape_row[0].metric("Rows", f"{num_total_rows:,}")
        shape_row[1].metric("Columns", num_total_columns)
        shape_row[2].metric("Classes", len(class_mapping))
        st.caption(
            f"Processed dataset shape: "
            f"({num_total_rows:,}, {num_total_columns})"
        )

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
        st.subheader("Sample selector")
        num_test_samples = int(len(np.asarray(test_indices)))
        st.caption(
            f"Rows are drawn from the held-out test split "
            f"({num_test_samples:,} rows)."
        )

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
        st.subheader("Prediction")
        render_model_bar(DEFAULT_V2_MODEL_LABEL)
        prediction_row = st.columns(3)
        prediction_row[0].metric("Predicted class", predicted_class_name)
        prediction_row[1].metric("True class", true_class_name)
        prediction_row[2].metric(
            "Confidence",
            f"{float(probabilities[predicted_index]):.4f}",
        )

        st.subheader("Prediction probabilities")
        probability_frame = pd.DataFrame(
            {"probability": probabilities},
            index=[
                reverse_mapping[index] for index in range(len(probabilities))
            ],
        )
        st.bar_chart(probability_frame, horizontal=True)
        st.dataframe(
            probability_frame.sort_values("probability", ascending=False),
            use_container_width=True,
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
