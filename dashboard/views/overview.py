"""Tab 1: Project overview and dataset statistics."""

import os

import streamlit as st

from dashboard.charts import build_class_distribution_figure
from dashboard.shared import (
    _load_artifacts,
    _load_class_distribution,
    _load_split_sizes,
    _processed_frame_signature,
)
from dashboard.styles import render_empty_state, render_section_card

_PROJECT_DESCRIPTION = (
    "This system detects attacks in Industrial IoT traffic using a CNN-GRU model. "
    "It classifies each record as Normal or one of 14 attack types. The model is "
    "trained centrally and with simulated federated learning (FedAvg, 4 clients, "
    "20 rounds) and compared with other models. Predictions are explained with "
    "SHAP. Federated learning is simulated on one machine; differential privacy, "
    "secure aggregation and encryption are not implemented."
)


def render_overview_tab(config: dict) -> None:
    """Render Tab 1: project overview and dataset statistics.

    Purpose:
        Display the project title and description, the dataset statistics
        (name, classes, features, train/test sample counts) read from the
        persisted preprocessing artifacts, the interactive class distribution
        chart, and the model architecture diagram.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Project Overview")
    st.caption(
        "Summary of the SecureNet-IIoT system, processed Edge-IIoTset dataset statistics, and model architecture."
    )

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        results_dir = config["paths"]["results_dir"]
        models_dir = config["paths"]["models_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        render_section_card(
            title="About SecureNet-IIoT",
            subtitle="Simulated federated learning intrusion detection for Industrial IoT",
            body=_PROJECT_DESCRIPTION,
        )
        st.info(
            "The model detects, code summarises, and the AI only explains. Nothing blocks traffic."
        )

        _, feature_columns, _, class_mapping = _load_artifacts(artifacts_dir)
        num_training_samples, num_test_samples = _load_split_sizes(
            artifacts_dir
        )

        st.subheader("Project statistics")
        with st.container(border=True):
            st.caption(
                "Dataset dimensions and split sizes read from the persisted preprocessing artifacts."
            )

            top_row = st.columns(3)
            top_row[0].metric("Dataset", config["dataset"]["name"])
            # num_classes is always len(class_mapping) — never hardcoded (§6/§22).
            top_row[1].metric("Classes", len(class_mapping))
            top_row[2].metric("Features", len(feature_columns))

            bottom_row = st.columns(3)
            bottom_row[0].metric(
                "Training samples", f"{num_training_samples:,}"
            )
            bottom_row[1].metric("Test samples", f"{num_test_samples:,}")
            bottom_row[2].metric(
                "Total samples",
                f"{num_training_samples + num_test_samples:,}",
            )

            with st.expander("Class mapping"):
                st.caption(
                    "Integer label index to traffic class name used during training and inference."
                )
                st.json(class_mapping)

        st.subheader("Class distribution")
        with st.container(border=True):
            st.caption(
                "Record counts per traffic class across the processed Edge-IIoTset dataset."
            )
            try:
                class_counts = _load_class_distribution(
                    processed_path,
                    _processed_frame_signature(processed_path),
                )
                st.plotly_chart(
                    build_class_distribution_figure(class_counts),
                    use_container_width=True,
                )
            except Exception as exc:
                # Degrade only this section — the statistics above stay visible.
                st.warning(
                    f"Class distribution chart could not be loaded from "
                    f"'{processed_path}': {exc}"
                )

        st.subheader("Model architecture (66 input features)")
        with st.container(border=True):
            st.caption(
                "Lightweight CNN-GRU classifier used for both centralized and simulated federated training."
            )
            model_arch_path = os.path.join("docs", "model-architecture-66f.png")
            if os.path.exists(model_arch_path):
                st.image(
                    model_arch_path,
                    caption="CNN-GRU architecture (66 input features, 35,471 parameters)",
                )
            else:
                render_empty_state(
                    "Architecture diagram not found",
                    f"Expected diagram file at '{model_arch_path}'.",
                )

    except FileNotFoundError:
        st.error(
            "Preprocessing artifacts not found. "
            "Run experiments/build_leakfix_artifacts.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Overview tab could not render: {exc}")
