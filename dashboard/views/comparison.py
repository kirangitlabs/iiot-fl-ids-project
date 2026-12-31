"""Tab 3: Federated vs. Centralized model comparison artifacts."""

import os

import pandas as pd
import streamlit as st


def render_comparison_tab(config: dict) -> None:
    """Render Tab 3: federated vs centralized comparison artifacts.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("FL vs. Centralized (66 Features)")

    try:
        results_dir = config["paths"]["results_dir"]
        comp_dir = os.path.join(results_dir, "comparison")
        comp_csv_path = os.path.join(comp_dir, "comparison_table_v2.csv")

        if os.path.exists(comp_csv_path):
            st.subheader("6-Model Comparison")
            comp_df = pd.read_csv(comp_csv_path)
            for col in ("model", "Model"):
                if col in comp_df.columns:
                    comp_df[col] = (
                        comp_df[col].astype(str).str.replace(r"\s+v2\b", "", regex=True)
                    )
            for col in ("False Alarm Rate (FPR)", "FPR", "false_alarm_rate"):
                if col in comp_df.columns:
                    comp_df[col] = comp_df[col].apply(
                        lambda x: f"{float(x) * 100:.4f}%" if pd.notna(x) else x
                    )
            st.dataframe(comp_df, use_container_width=True)
            st.caption(
                "Note: Random Forest (centralized tree ensemble, `balanced` weights) and "
                "both CNN-GRU models (`sqrt_balanced_cap_10.0` weights) differ in method. "
                "Live Prediction defaults to Centralized CNN-GRU, with Federated CNN-GRU "
                "(FedAvg 4c×20r) selectable."
            )
        else:
            st.warning(f"Missing comparison table: {comp_csv_path}")

        for img_name, caption in (
            ("accuracy_and_macro_f1_v2.png", "Test Accuracy & Macro F1 — 6 Models"),
            ("false_alarm_rate_v2.png", "False Alarm Rate (Binary Normal vs Attack FPR) — 6 Models"),
            ("per_class_recall_heatmap_v2.png", "Per-Class Test Recall Heatmap — 6 Models"),
            ("federated_round_curve_v2.png", "Federated CNN-GRU Round-by-Round Validation Curve"),
        ):
            img_path = os.path.join(comp_dir, img_name)
            if os.path.exists(img_path):
                st.image(img_path, caption=caption, use_column_width=True)
            else:
                st.warning(f"Missing comparison chart: {img_path}")

    except FileNotFoundError:
        st.error(
            "Comparison results not found under outputs/results_v2/comparison/. "
            "Run experiments/plot_comparison_v2.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Comparison tab could not render: {exc}")
