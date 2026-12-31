"""Tab 3: Interactive Federated vs. Centralized model comparison (6 v2 models)."""

from __future__ import annotations

import streamlit as st

from dashboard.charts import (
    MODEL_SPECS,
    build_accuracy_macro_f1_figure,
    build_confusion_matrix_figure,
    build_false_alarm_rate_figure,
    build_per_class_f1_grouped_bar,
    build_per_class_f1_heatmap,
    build_training_curves_figure,
    format_comparison_table,
    load_all_per_class_metrics,
    load_comparison_table,
    load_confusion_matrix,
    load_training_histories,
    models_without_training_curves,
)
from dashboard.styles import render_empty_state, render_section_card


def render_comparison_tab(config: dict) -> None:
    """Render Tab 3: interactive 6-model comparison from saved v2 artifacts.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("FL vs. Centralized (66 Features)")
    st.caption(
        "Read-only evaluation across 6 saved v2 models on the same 389,090 held-out test rows."
    )

    try:
        results_dir = config["paths"]["results_dir"]

        # 1. Formatted 6-model comparison table
        st.subheader("6-Model Comparison Table")
        comp_df = load_comparison_table(results_dir)
        st.dataframe(
            format_comparison_table(comp_df),
            use_container_width=True,
            hide_index=True,
        )
        render_section_card(
            title="Benchmark Methodology",
            subtitle="Saved v2 artifacts | outputs/results_v2/",
            body=(
                "All metrics are read directly from saved v2 artifacts under "
                "outputs/results_v2/ (389,090 held-out test rows). "
                "Random Forest is a centralized tree ensemble with balanced class weights; "
                "the remaining five models use sqrt_balanced_cap_10.0 class weights."
            ),
        )

        # 2. Overview bar charts
        st.divider()
        st.subheader("Overview Metrics")
        st.caption(
            "Compare aggregate classification quality (Accuracy and Macro F1) alongside "
            "operational false alarm rate (FPR) across all six models."
        )
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.caption("Accuracy & Macro F1")
            st.plotly_chart(
                build_accuracy_macro_f1_figure(comp_df),
                use_container_width=True,
            )
        with col2:
            st.caption("False Alarm Rate (FPR)")
            st.plotly_chart(
                build_false_alarm_rate_figure(comp_df),
                use_container_width=True,
            )

        # 3. Per-class F1 comparison (15 classes x 6 models)
        st.divider()
        st.subheader("Per-Class F1 Comparison (15 Classes × 6 Models)")
        per_class_df = load_all_per_class_metrics(results_dir)
        f1_info_col, f1_ctrl_col = st.columns([2, 1], vertical_alignment="bottom")
        with f1_info_col:
            st.caption(
                "Switch between a compact matrix view and a grouped bar comparison "
                "across all 15 traffic classes."
            )
        with f1_ctrl_col:
            f1_view = st.radio(
                "View mode",
                options=["Heatmap", "Grouped Bar"],
                horizontal=True,
                key="comparison_f1_view",
            )
        if f1_view == "Heatmap":
            st.plotly_chart(
                build_per_class_f1_heatmap(per_class_df),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                build_per_class_f1_grouped_bar(per_class_df),
                use_container_width=True,
            )

        # 4. Interactive 15x15 confusion matrix explorer
        st.divider()
        st.subheader("Confusion Matrix Explorer (15 × 15)")
        st.caption(
            "Inspect raw sample counts or row-normalized recall percentages "
            "for each saved model."
        )
        model_names = [spec.display_name for spec in MODEL_SPECS]
        cm_col1, cm_col2 = st.columns([3, 1], vertical_alignment="bottom")
        with cm_col1:
            selected_model = st.selectbox(
                "Select model",
                options=model_names,
                index=model_names.index("Federated CNN-GRU (FedAvg 4c×20r)"),
                key="comparison_cm_model",
            )
        with cm_col2:
            normalize_cm = st.checkbox(
                "Normalize rows (%)",
                value=False,
                key="comparison_cm_normalize",
            )
        cm_df, _ = load_confusion_matrix(results_dir, selected_model)
        st.plotly_chart(
            build_confusion_matrix_figure(cm_df, selected_model, normalize=normalize_cm),
            use_container_width=True,
        )

        # 5. Saved training curves (4 iterative neural models only)
        st.divider()
        st.subheader("Training Curves")
        histories = load_training_histories(results_dir)
        curve_metric_map = {
            "Validation Macro F1": "val_macro_f1",
            "Validation Accuracy": "val_accuracy",
            "Training Loss": "loss",
        }
        curve_info_col, curve_ctrl_col = st.columns([1.4, 1.6], vertical_alignment="bottom")
        with curve_info_col:
            st.caption(
                "Epoch-by-epoch (centralized) or round-by-round (federated) progression "
                "for the four iterative neural models."
            )
        with curve_ctrl_col:
            selected_metric_label = st.radio(
                "Metric",
                options=list(curve_metric_map.keys()),
                horizontal=True,
                key="comparison_curve_metric",
            )
        st.plotly_chart(
            build_training_curves_figure(
                histories,
                metric=curve_metric_map[selected_metric_label],
            ),
            use_container_width=True,
        )
        missing_models = ", ".join(models_without_training_curves())
        render_section_card(
            title="Curve Scope & Checkpoint Markers",
            subtitle="4 iterative neural models",
            body=(
                "Diamond markers indicate the selected best checkpoint (is_best=True) "
                f"for validation metrics. Note: {missing_models} are non-iterative / "
                "single-fit scikit-learn models and do not produce epoch-by-epoch "
                "training curves."
            ),
        )

    except FileNotFoundError as exc:
        render_empty_state(
            title="Comparison artifacts not found",
            message=f"Expected saved v2 artifacts under outputs/results_v2/: {exc}",
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Comparison tab could not render: {exc}")
