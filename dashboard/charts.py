"""Pure data loaders and Plotly figure builders for the v2 model comparison tab.

All metrics, per-class F1 scores, confusion matrices, and training histories are
read directly from saved artifacts under ``outputs/results_v2/``. No retraining,
prediction, or synthetic curve generation is performed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go


@dataclass(frozen=True)
class ModelArtifactSpec:
    """File mapping for one evaluated v2 model under ``results_dir``."""

    key: str
    display_name: str
    short_name: str
    report_rel_path: str
    cm_rel_path: str
    history_rel_path: Optional[str] = None
    step_col: Optional[str] = None
    step_label: Optional[str] = None
    loss_col: Optional[str] = None
    acc_col: Optional[str] = None


MODEL_SPECS: Tuple[ModelArtifactSpec, ...] = (
    ModelArtifactSpec(
        key="random_forest",
        display_name="Random Forest",
        short_name="RF",
        report_rel_path="random_forest_classification_report.txt",
        cm_rel_path="random_forest_confusion_matrix.csv",
    ),
    ModelArtifactSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
        short_name="LR",
        report_rel_path=os.path.join("logistic_regression_improved", "classification_report.txt"),
        cm_rel_path=os.path.join("logistic_regression_improved", "confusion_matrix.csv"),
    ),
    ModelArtifactSpec(
        key="cnn1d",
        display_name="CNN-1D",
        short_name="CNN-1D",
        report_rel_path=os.path.join("cnn1d_sqrt", "cnn1d_classification_report.txt"),
        cm_rel_path=os.path.join("cnn1d_sqrt", "cnn1d_confusion_matrix.csv"),
        history_rel_path=os.path.join("cnn1d_sqrt", "cnn1d_history.csv"),
        step_col="epoch",
        step_label="Epoch",
        loss_col="loss",
        acc_col="accuracy",
    ),
    ModelArtifactSpec(
        key="gru_only",
        display_name="GRU-only",
        short_name="GRU-only",
        report_rel_path=os.path.join("gru_only_sqrt", "gru_only_classification_report.txt"),
        cm_rel_path=os.path.join("gru_only_sqrt", "gru_only_confusion_matrix.csv"),
        history_rel_path=os.path.join("gru_only_sqrt", "gru_only_history.csv"),
        step_col="epoch",
        step_label="Epoch",
        loss_col="loss",
        acc_col="accuracy",
    ),
    ModelArtifactSpec(
        key="centralized_cnn_gru",
        display_name="Centralized CNN-GRU",
        short_name="Cent. CNN-GRU",
        report_rel_path=os.path.join("centralized_sqrt", "centralized_classification_report.txt"),
        cm_rel_path=os.path.join("centralized_sqrt", "centralized_confusion_matrix.csv"),
        history_rel_path=os.path.join("centralized_sqrt", "centralized_history.csv"),
        step_col="epoch",
        step_label="Epoch",
        loss_col="loss",
        acc_col="accuracy",
    ),
    ModelArtifactSpec(
        key="federated_cnn_gru",
        display_name="Federated CNN-GRU (FedAvg 4c×20r)",
        short_name="Fed. CNN-GRU",
        report_rel_path=os.path.join("federated_20r_sqrt", "federated_classification_report.txt"),
        cm_rel_path=os.path.join("federated_20r_sqrt", "federated_confusion_matrix.csv"),
        history_rel_path=os.path.join("federated_20r_sqrt", "federated_history.csv"),
        step_col="round",
        step_label="Round",
        loss_col="client_loss",
        acc_col="client_accuracy",
    ),
)

_SPEC_BY_NAME: Dict[str, ModelArtifactSpec] = {s.display_name: s for s in MODEL_SPECS}

# Flat, accessible categorical palette (no gradients).
_MODEL_COLORS: Dict[str, str] = {
    "Random Forest": "#1f4e79",
    "Logistic Regression": "#7f8c8d",
    "CNN-1D": "#c0392b",
    "GRU-only": "#d35400",
    "Centralized CNN-GRU": "#2e86ab",
    "Federated CNN-GRU (FedAvg 4c×20r)": "#2a9d8f",
}

_SUMMARY_ROW_PREFIXES = ("accuracy", "macro avg", "weighted avg", "micro avg")
_REPORT_ROW_RE = re.compile(
    r"^\s*(?P<label>.+?)\s+(?P<precision>\d+\.\d+)\s+(?P<recall>\d+\.\d+)\s+"
    r"(?P<f1>\d+\.\d+)\s+(?P<support>\d+)\s*$"
)


def strip_v2_suffix(name: str) -> str:
    """Remove standalone ``v2`` token from a displayed model name."""
    return re.sub(r"\s+v2\b", "", str(name)).strip()


def format_false_alarm_rate(value: float) -> str:
    """Format a binary false alarm rate (0-1 float) as a 4-decimal percentage."""
    return f"{float(value) * 100:.4f}%"


def models_without_training_curves() -> List[str]:
    """Return display names of models with no epoch/round training history CSV."""
    return [s.display_name for s in MODEL_SPECS if s.history_rel_path is None]


def load_comparison_table(results_dir: str) -> pd.DataFrame:
    """Load ``comparison/comparison_table_v2.csv`` with numeric columns preserved.

    Model names have `` v2`` stripped for display while all metric values remain
    exact floats read from disk.
    """
    comp_csv_path = os.path.join(results_dir, "comparison", "comparison_table_v2.csv")
    df = pd.read_csv(comp_csv_path)
    df["model"] = df["model"].map(strip_v2_suffix)
    return df


def format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, display-formatted copy of the 6-model comparison table."""
    display_df = df.copy()
    rename_map = {
        "model": "Model",
        "method": "Method",
        "class_weights": "Class Weights",
        "accuracy": "Accuracy",
        "macro_f1": "Macro F1",
        "false_alarm_rate": "False Alarm Rate (FPR)",
        "detection_rate": "Detection Rate (TPR)",
        "missed_attack_rate": "Missed Attack Rate (FNR)",
    }
    if "accuracy" in display_df.columns:
        display_df["accuracy"] = display_df["accuracy"].map(lambda x: f"{float(x):.4f}")
    if "macro_f1" in display_df.columns:
        display_df["macro_f1"] = display_df["macro_f1"].map(lambda x: f"{float(x):.4f}")
    if "false_alarm_rate" in display_df.columns:
        display_df["false_alarm_rate"] = display_df["false_alarm_rate"].map(
            format_false_alarm_rate
        )
    if "detection_rate" in display_df.columns:
        display_df["detection_rate"] = display_df["detection_rate"].map(
            lambda x: f"{float(x) * 100:.4f}%"
        )
    if "missed_attack_rate" in display_df.columns:
        display_df["missed_attack_rate"] = display_df["missed_attack_rate"].map(
            lambda x: f"{float(x) * 100:.4f}%"
        )
    return display_df.rename(columns=rename_map)


def parse_classification_report(report_path: str) -> pd.DataFrame:
    """Parse per-class metrics from a saved scikit-learn classification report."""
    rows: List[dict] = []
    with open(report_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(_SUMMARY_ROW_PREFIXES):
                continue
            match = _REPORT_ROW_RE.match(line)
            if not match:
                continue
            rows.append(
                {
                    "class": match.group("label").strip(),
                    "precision": float(match.group("precision")),
                    "recall": float(match.group("recall")),
                    "f1_score": float(match.group("f1")),
                    "support": int(match.group("support")),
                }
            )
    if not rows:
        raise ValueError(f"No per-class rows parsed from classification report: {report_path}")
    return pd.DataFrame(rows)


def load_all_per_class_metrics(results_dir: str) -> pd.DataFrame:
    """Load and concatenate per-class metrics from all 6 saved v2 reports."""
    frames: List[pd.DataFrame] = []
    for spec in MODEL_SPECS:
        report_path = os.path.join(results_dir, spec.report_rel_path)
        rep_df = parse_classification_report(report_path)
        rep_df.insert(0, "short_name", spec.short_name)
        rep_df.insert(0, "model", spec.display_name)
        frames.append(rep_df)
    return pd.concat(frames, ignore_index=True)


def load_confusion_matrix(
    results_dir: str,
    model_display_name: str,
    class_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load a model's 15x15 confusion matrix CSV (saved without headers)."""
    normalized_name = strip_v2_suffix(model_display_name)
    spec = _SPEC_BY_NAME.get(normalized_name)
    if spec is None:
        raise KeyError(f"Unknown model display name: {model_display_name}")

    cm_path = os.path.join(results_dir, spec.cm_rel_path)
    cm_values = pd.read_csv(cm_path, header=None).to_numpy()
    if cm_values.ndim != 2 or cm_values.shape[0] != cm_values.shape[1]:
        raise ValueError(f"Expected square confusion matrix at {cm_path}, got {cm_values.shape}")

    if class_names is None:
        report_path = os.path.join(results_dir, spec.report_rel_path)
        class_names = parse_classification_report(report_path)["class"].tolist()

    if len(class_names) != cm_values.shape[0]:
        raise ValueError(
            f"Class label count ({len(class_names)}) does not match matrix shape {cm_values.shape}"
        )

    cm_df = pd.DataFrame(cm_values, index=class_names, columns=class_names)
    return cm_df, class_names


def load_training_histories(results_dir: str) -> Dict[str, pd.DataFrame]:
    """Load saved epoch/round history CSVs for the 4 iterative neural models."""
    histories: Dict[str, pd.DataFrame] = {}
    for spec in MODEL_SPECS:
        if spec.history_rel_path is None:
            continue
        hist_path = os.path.join(results_dir, spec.history_rel_path)
        if os.path.exists(hist_path):
            histories[spec.display_name] = pd.read_csv(hist_path)
    return histories


def _short_label(display_name: str) -> str:
    spec = _SPEC_BY_NAME.get(strip_v2_suffix(display_name))
    return spec.short_name if spec else display_name


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left"),
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=25, t=60, b=65),
        font=dict(family="sans-serif", size=12, color="#1f2933"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_accuracy_macro_f1_figure(df: pd.DataFrame) -> go.Figure:
    """Build grouped bar chart comparing Test Accuracy and Macro F1 across 6 models."""
    short_names = [_short_label(m) for m in df["model"]]
    full_names = list(df["model"])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Accuracy",
            x=short_names,
            y=df["accuracy"].astype(float),
            text=[f"{v:.4f}" for v in df["accuracy"].astype(float)],
            textposition="outside",
            marker_color="#1f4e79",
            customdata=full_names,
            hovertemplate="<b>%{customdata}</b><br>Accuracy: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Macro F1",
            x=short_names,
            y=df["macro_f1"].astype(float),
            text=[f"{v:.4f}" for v in df["macro_f1"].astype(float)],
            textposition="outside",
            marker_color="#d97706",
            customdata=full_names,
            hovertemplate="<b>%{customdata}</b><br>Macro F1: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score", range=[0, 1.12])
    fig.update_xaxes(title_text="Model")
    return _apply_clean_layout(fig, "Test Accuracy and Macro F1 (6 Models)", height=430)


def build_false_alarm_rate_figure(df: pd.DataFrame) -> go.Figure:
    """Build bar chart comparing binary False Alarm Rate (FPR %) across 6 models."""
    short_names = [_short_label(m) for m in df["model"]]
    full_names = list(df["model"])
    fpr_pct = [float(v) * 100.0 for v in df["false_alarm_rate"]]
    text_labels = [format_false_alarm_rate(v) for v in df["false_alarm_rate"]]

    fig = go.Figure(
        data=[
            go.Bar(
                name="False Alarm Rate",
                x=short_names,
                y=fpr_pct,
                text=text_labels,
                textposition="outside",
                marker_color="#b91c1c",
                customdata=full_names,
                hovertemplate="<b>%{customdata}</b><br>False Alarm Rate: %{y:.4f}%<extra></extra>",
            )
        ]
    )
    ymax = max(fpr_pct) * 1.18 if fpr_pct else 1.0
    fig.update_yaxes(title_text="False Alarm Rate (%)", range=[0, ymax])
    fig.update_xaxes(title_text="Model")
    return _apply_clean_layout(
        fig,
        "False Alarm Rate — Binary Normal vs Attack FPR (Lower is Better)",
        height=430,
    )


def build_per_class_f1_heatmap(per_class_df: pd.DataFrame) -> go.Figure:
    """Build interactive heatmap of per-class F1 across all 15 classes and 6 models."""
    model_order = [s.display_name for s in MODEL_SPECS if s.display_name in per_class_df["model"].unique()]
    short_order = [_short_label(m) for m in model_order]
    class_order = list(dict.fromkeys(per_class_df["class"].tolist()))

    f1_pivot = (
        per_class_df.pivot(index="class", columns="model", values="f1_score")
        .reindex(index=class_order, columns=model_order)
    )
    prec_pivot = (
        per_class_df.pivot(index="class", columns="model", values="precision")
        .reindex(index=class_order, columns=model_order)
    )
    rec_pivot = (
        per_class_df.pivot(index="class", columns="model", values="recall")
        .reindex(index=class_order, columns=model_order)
    )
    sup_pivot = (
        per_class_df.pivot(index="class", columns="model", values="support")
        .reindex(index=class_order, columns=model_order)
    )

    z = f1_pivot.to_numpy(dtype=float)
    text = [[f"{val:.2f}" for val in row] for row in z]
    customdata = np.empty((len(class_order), len(model_order), 4), dtype=object)
    for i in range(len(class_order)):
        for j, m_name in enumerate(model_order):
            customdata[i, j, 0] = m_name
            customdata[i, j, 1] = f"{prec_pivot.iat[i, j]:.4f}"
            customdata[i, j, 2] = f"{rec_pivot.iat[i, j]:.4f}"
            customdata[i, j, 3] = int(sup_pivot.iat[i, j])

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=short_order,
                y=class_order,
                zmin=0.0,
                zmax=1.0,
                colorscale="Blues",
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=10),
                customdata=customdata,
                colorbar=dict(title="F1 Score"),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Class: %{y}<br>"
                    "F1: %{z:.4f}<br>"
                    "Precision: %{customdata[1]}<br>"
                    "Recall: %{customdata[2]}<br>"
                    "Support: %{customdata[3]:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title_text="Traffic Class")
    fig.update_xaxes(title_text="Model")
    return _apply_clean_layout(fig, "Per-Class Test F1 Score — 15 Classes × 6 Models", height=580)


def build_per_class_f1_grouped_bar(per_class_df: pd.DataFrame) -> go.Figure:
    """Build interactive grouped bar chart of per-class F1 across all 15 classes."""
    model_order = [s.display_name for s in MODEL_SPECS if s.display_name in per_class_df["model"].unique()]
    class_order = list(dict.fromkeys(per_class_df["class"].tolist()))

    fig = go.Figure()
    for m_name in model_order:
        sub = (
            per_class_df[per_class_df["model"] == m_name]
            .set_index("class")
            .reindex(class_order)
        )
        fig.add_trace(
            go.Bar(
                name=_short_label(m_name),
                x=class_order,
                y=sub["f1_score"].astype(float),
                marker_color=_MODEL_COLORS.get(m_name, "#4b5563"),
                hovertemplate=(
                    f"<b>{m_name}</b><br>"
                    "Class: %{x}<br>"
                    "F1: %{y:.4f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="F1 Score", range=[0, 1.05])
    fig.update_xaxes(title_text="Traffic Class", tickangle=-30)
    return _apply_clean_layout(fig, "Per-Class Test F1 Score — Grouped Bar View", height=520)


def build_confusion_matrix_figure(
    cm_df: pd.DataFrame,
    model_name: str,
    normalize: bool = False,
) -> go.Figure:
    """Build interactive 15x15 Plotly confusion matrix heatmap."""
    counts = cm_df.to_numpy(dtype=float)
    labels = list(cm_df.columns)

    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        z = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0) * 100.0
        text = [[f"{v:.1f}%" if v >= 0.5 else "" for v in row] for row in z]
        colorbar_title = "Row %"
        zmin, zmax = 0.0, 100.0
        hovertemplate = (
            "True: <b>%{y}</b><br>"
            "Predicted: <b>%{x}</b><br>"
            "Row Share: %{z:.2f}%<br>"
            "Count: %{customdata:,}<extra></extra>"
        )
        title = f"Confusion Matrix (Row-Normalized %) — {strip_v2_suffix(model_name)}"
    else:
        z = np.log1p(counts)
        text = [[f"{int(v):,}" if v > 0 else "" for v in row] for row in counts]
        colorbar_title = "log1p(Count)"
        zmin, zmax = 0.0, float(z.max()) if z.size else 1.0
        hovertemplate = (
            "True: <b>%{y}</b><br>"
            "Predicted: <b>%{x}</b><br>"
            "Count: %{customdata:,}<extra></extra>"
        )
        title = f"Confusion Matrix (Raw Counts, log color scale) — {strip_v2_suffix(model_name)}"

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=labels,
                y=labels,
                zmin=zmin,
                zmax=zmax,
                colorscale="Blues",
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=9),
                customdata=counts.astype(int),
                colorbar=dict(title=colorbar_title),
                hovertemplate=hovertemplate,
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title_text="True Class")
    fig.update_xaxes(title_text="Predicted Class", tickangle=-35)
    return _apply_clean_layout(fig, title, height=640)


def build_training_curves_figure(
    histories: Dict[str, pd.DataFrame],
    metric: str = "val_macro_f1",
) -> go.Figure:
    """Build interactive training curves for models with saved epoch/round CSVs.

    Args:
        histories: Mapping of model display name -> loaded history DataFrame.
        metric: One of ``"val_macro_f1"``, ``"val_accuracy"``, or ``"loss"``.
    """
    metric_labels = {
        "val_macro_f1": "Validation Macro F1",
        "val_accuracy": "Validation Accuracy",
        "loss": "Training Loss",
    }
    if metric not in metric_labels:
        raise ValueError(f"Unsupported metric '{metric}'. Choose from {list(metric_labels)}.")

    fig = go.Figure()
    for spec in MODEL_SPECS:
        if spec.history_rel_path is None or spec.display_name not in histories:
            continue
        hist_df = histories[spec.display_name]
        step_col = spec.step_col or "epoch"
        y_col = spec.loss_col if metric == "loss" else metric
        if step_col not in hist_df.columns or y_col not in hist_df.columns:
            continue

        color = _MODEL_COLORS.get(spec.display_name, "#1f4e79")
        x_vals = hist_df[step_col]
        y_vals = hist_df[y_col].astype(float)

        fig.add_trace(
            go.Scatter(
                name=spec.short_name,
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=6, color=color),
                customdata=[spec.display_name] * len(hist_df),
                hovertemplate=(
                    "<b>%{customdata}</b><br>"
                    f"{spec.step_label or 'Step'}: %{{x}}<br>"
                    f"{metric_labels[metric]}: %{{y:.4f}}<extra></extra>"
                ),
            )
        )

        if "is_best" in hist_df.columns and metric != "loss":
            best_rows = hist_df[hist_df["is_best"].astype(bool)]
            if not best_rows.empty:
                fig.add_trace(
                    go.Scatter(
                        name=f"{spec.short_name} (best)",
                        x=best_rows[step_col],
                        y=best_rows[y_col].astype(float),
                        mode="markers",
                        showlegend=False,
                        marker=dict(size=12, color=color, symbol="diamond", line=dict(width=1.5, color="#111827")),
                        customdata=[spec.display_name] * len(best_rows),
                        hovertemplate=(
                            "<b>%{customdata} (Best Checkpoint)</b><br>"
                            f"{spec.step_label or 'Step'}: %{{x}}<br>"
                            f"{metric_labels[metric]}: %{{y:.4f}}<extra></extra>"
                        ),
                    )
                )

    fig.update_xaxes(title_text="Epoch / Communication Round")
    fig.update_yaxes(title_text=metric_labels[metric])
    if metric != "loss":
        fig.update_yaxes(range=[0, 1.02])
    return _apply_clean_layout(
        fig,
        f"Training Curves — {metric_labels[metric]} (4 Neural Models)",
        height=440,
    )


def build_class_distribution_figure(counts: pd.Series) -> go.Figure:
    """Build horizontal log-scale bar chart of sample counts per traffic class.

    Args:
        counts: Series indexed by class label with integer sample counts.
    """
    sorted_counts = counts.sort_values(ascending=True)
    labels = [str(lbl) for lbl in sorted_counts.index]
    values = [int(v) for v in sorted_counts.values]
    total = sum(values) if values else 0
    shares = [(v / total * 100.0) if total else 0.0 for v in values]
    colors = ["#1a7f37" if lbl == "Normal" else "#1f4e79" for lbl in labels]
    text_labels = [f"{v:,} ({s:.2f}%)" for v, s in zip(values, shares)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=text_labels,
                textposition="outside",
                customdata=shares,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Samples: %{x:,}<br>"
                    "Share: %{customdata:.2f}%<extra></extra>"
                ),
            )
        ]
    )
    max_val = max(values) if values else 1
    fig.update_xaxes(
        title_text="Number of Samples (log scale)",
        type="log",
        range=[0, np.log10(max_val * 12.0)],
    )
    fig.update_yaxes(title_text="Traffic Class")
    return _apply_clean_layout(
        fig,
        f"Sample Count per Attack Category (N={total:,})",
        height=500,
    )


def load_global_shap_summary(shap_plots_dir: str) -> pd.DataFrame:
    """Load precomputed global mean |SHAP| values from ``shap_summary_values.csv``.

    Raises:
        FileNotFoundError: If ``shap_summary_values.csv`` is missing.
        ValueError: If required columns are absent or the file is empty.
    """
    csv_path = os.path.join(shap_plots_dir, "shap_summary_values.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)
    required = {"feature", "class", "mean_abs_shap"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required column(s) {sorted(missing)} in {csv_path}"
        )
    if df.empty:
        raise ValueError(f"Global SHAP summary CSV is empty: {csv_path}")
    return df


def build_global_shap_summary_figure(
    df: pd.DataFrame,
    top_n: int = 20,
) -> go.Figure:
    """Build interactive heatmap of top-N features' mean |SHAP| per class.

    Follows the same flat visual style as :func:`build_per_class_f1_heatmap`.
    """
    overall = (
        df.groupby("feature", sort=False)["mean_abs_shap"]
        .mean()
        .sort_values(ascending=False)
    )
    top_features = overall.head(max(1, int(top_n))).index.tolist()
    class_order = list(dict.fromkeys(df["class"].tolist()))

    pivot = (
        df[df["feature"].isin(top_features)]
        .pivot(index="feature", columns="class", values="mean_abs_shap")
        .reindex(index=top_features, columns=class_order)
        .fillna(0.0)
    )

    z = pivot.to_numpy(dtype=float)
    zmax = float(z.max()) if z.size else 1.0
    if zmax <= 0.0:
        zmax = 1.0

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=class_order,
                y=top_features,
                zmin=0.0,
                zmax=zmax,
                colorscale="Blues",
                colorbar=dict(title="Mean |SHAP|"),
                hovertemplate=(
                    "Feature: <b>%{y}</b><br>"
                    "Class: <b>%{x}</b><br>"
                    "Mean |SHAP|: %{z:.6f}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_yaxes(autorange="reversed", title_text="Feature")
    fig.update_xaxes(title_text="Traffic Class", tickangle=-35)
    return _apply_clean_layout(
        fig,
        f"Global SHAP Feature Importance (Top {len(top_features)} Features × {len(class_order)} Classes)",
        height=600,
    )
