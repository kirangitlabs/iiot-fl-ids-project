"""Unit tests for interactive v2 comparison data loaders and Plotly builders."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from dashboard.charts import (
    MODEL_SPECS,
    build_accuracy_macro_f1_figure,
    build_confusion_matrix_figure,
    build_false_alarm_rate_figure,
    build_per_class_f1_grouped_bar,
    build_per_class_f1_heatmap,
    build_training_curves_figure,
    format_comparison_table,
    format_false_alarm_rate,
    load_all_per_class_metrics,
    load_comparison_table,
    load_confusion_matrix,
    load_training_histories,
    models_without_training_curves,
    strip_v2_suffix,
)

RESULTS_V2_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "outputs",
    "results_v2",
)
RAW_COMP_CSV = os.path.join(RESULTS_V2_DIR, "comparison", "comparison_table_v2.csv")


def test_strip_v2_and_fpr_formatting():
    assert strip_v2_suffix("Random Forest v2") == "Random Forest"
    assert (
        strip_v2_suffix("Federated CNN-GRU v2 (FedAvg 4c×20r)")
        == "Federated CNN-GRU (FedAvg 4c×20r)"
    )
    assert format_false_alarm_rate(3.2e-05) == "0.0032%"
    assert format_false_alarm_rate(0.005748) == "0.5748%"


def test_comparison_table_matches_saved_csv_exactly():
    raw_df = pd.read_csv(RAW_COMP_CSV)
    loaded_df = load_comparison_table(RESULTS_V2_DIR)

    assert len(loaded_df) == 6
    assert not loaded_df.isna().any().any()
    assert not loaded_df["model"].str.contains(r"\bv2\b", regex=True).any()

    for col in ("accuracy", "macro_f1", "false_alarm_rate", "detection_rate", "missed_attack_rate"):
        np.testing.assert_allclose(loaded_df[col].to_numpy(), raw_df[col].to_numpy(), rtol=0, atol=0)

    formatted = format_comparison_table(loaded_df)
    rf_row = formatted.loc[formatted["Model"] == "Random Forest"].iloc[0]
    assert rf_row["False Alarm Rate (FPR)"] == "0.0032%"
    assert rf_row["Accuracy"] == "0.9805"
    assert rf_row["Macro F1"] == "0.9311"


def test_per_class_f1_parsing_all_6_models_15_classes():
    per_class_df = load_all_per_class_metrics(RESULTS_V2_DIR)

    assert len(per_class_df) == 6 * 15
    assert per_class_df["model"].nunique() == 6
    assert per_class_df["class"].nunique() == 15
    assert not per_class_df.isna().any().any()

    for col in ("precision", "recall", "f1_score"):
        assert (per_class_df[col] >= 0.0).all()
        assert (per_class_df[col] <= 1.0).all()

    # Spot-check exact values from saved random_forest_classification_report.txt
    rf_normal = per_class_df[
        (per_class_df["model"] == "Random Forest") & (per_class_df["class"] == "Normal")
    ].iloc[0]
    assert rf_normal["f1_score"] == pytest.approx(0.9984)
    assert rf_normal["support"] == 279925

    rf_xss = per_class_df[
        (per_class_df["model"] == "Random Forest") & (per_class_df["class"] == "XSS")
    ].iloc[0]
    assert rf_xss["f1_score"] == pytest.approx(0.8120)
    assert rf_xss["support"] == 3014


def test_confusion_matrices_are_15x15_and_match_accuracy():
    comp_df = load_comparison_table(RESULTS_V2_DIR)
    acc_by_model = dict(zip(comp_df["model"], comp_df["accuracy"]))

    for spec in MODEL_SPECS:
        cm_df, labels = load_confusion_matrix(RESULTS_V2_DIR, spec.display_name)
        assert cm_df.shape == (15, 15)
        assert len(labels) == 15
        values = cm_df.to_numpy()
        assert not np.isnan(values).any()
        assert int(values.sum()) == 389090
        diag_acc = values.diagonal().sum() / values.sum()
        assert diag_acc == pytest.approx(acc_by_model[spec.display_name], abs=1e-4)


def test_training_curves_only_for_4_iterative_models():
    histories = load_training_histories(RESULTS_V2_DIR)

    expected_models = {
        "CNN-1D",
        "GRU-only",
        "Centralized CNN-GRU",
        "Federated CNN-GRU (FedAvg 4c×20r)",
    }
    assert set(histories.keys()) == expected_models
    assert set(models_without_training_curves()) == {"Random Forest", "Logistic Regression"}

    for name, hist_df in histories.items():
        assert len(hist_df) == 20, f"{name} should have 20 epochs/rounds"
        assert not hist_df["val_accuracy"].isna().any()
        assert not hist_df["val_macro_f1"].isna().any()


def test_plotly_figure_builders_produce_valid_figures():
    comp_df = load_comparison_table(RESULTS_V2_DIR)
    per_class_df = load_all_per_class_metrics(RESULTS_V2_DIR)
    cm_df, _ = load_confusion_matrix(RESULTS_V2_DIR, "Centralized CNN-GRU")
    histories = load_training_histories(RESULTS_V2_DIR)

    fig_acc = build_accuracy_macro_f1_figure(comp_df)
    assert isinstance(fig_acc, go.Figure)
    assert len(fig_acc.data) == 2
    assert len(fig_acc.data[0].y) == 6

    fig_fpr = build_false_alarm_rate_figure(comp_df)
    assert isinstance(fig_fpr, go.Figure)
    assert len(fig_fpr.data) == 1
    assert fig_fpr.data[0].text[0] == "0.0032%"

    fig_hm = build_per_class_f1_heatmap(per_class_df)
    assert isinstance(fig_hm, go.Figure)
    assert np.asarray(fig_hm.data[0].z).shape == (15, 6)

    fig_bar = build_per_class_f1_grouped_bar(per_class_df)
    assert isinstance(fig_bar, go.Figure)
    assert len(fig_bar.data) == 6

    fig_cm_raw = build_confusion_matrix_figure(cm_df, "Centralized CNN-GRU", normalize=False)
    assert isinstance(fig_cm_raw, go.Figure)
    assert np.asarray(fig_cm_raw.data[0].z).shape == (15, 15)

    fig_cm_norm = build_confusion_matrix_figure(cm_df, "Centralized CNN-GRU", normalize=True)
    assert isinstance(fig_cm_norm, go.Figure)
    row_sums = np.asarray(fig_cm_norm.data[0].z).sum(axis=1)
    np.testing.assert_allclose(row_sums, 100.0, atol=1e-4)

    for metric in ("val_macro_f1", "val_accuracy", "loss"):
        fig_curve = build_training_curves_figure(histories, metric=metric)
        assert isinstance(fig_curve, go.Figure)
        assert len(fig_curve.data) >= 4
