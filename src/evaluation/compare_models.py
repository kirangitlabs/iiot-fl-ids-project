"""Compare the six SecureNet-IIoT results from saved run folders.

Reads ``outputs/runs/*/metrics.json`` (and predictions / history) only. Builds
one metrics table with the best value highlighted in each column, and the
fixed graph set:

  1. Grouped bar chart of all metrics, best value marked
  2. Per-class F1 heatmap (results x classes)
  3. Normalised confusion matrix per result
  4. Training curves (validation loss and validation macro-F1 per epoch/round)
  5. Gap chart: federated minus centralized CNN-GRU, per metric
  6. Training time bar chart

A missing run stays "not run" and never blocks the table or the other graphs.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.models.registry import DISPLAY_NAMES, RESULT_NAMES, TRAINING_MODE

TABLE_METRICS = [
    ("accuracy", "Accuracy", "max"),
    ("precision_macro", "Macro precision", "max"),
    ("recall_macro", "Macro recall", "max"),
    ("f1_macro", "Macro F1", "max"),
    ("f1_weighted", "Weighted F1", "max"),
    ("training_time_seconds", "Train time (s)", "min"),
]
PLOT_METRICS = [
    ("accuracy", "Accuracy"),
    ("precision_macro", "Macro precision"),
    ("recall_macro", "Macro recall"),
    ("f1_macro", "Macro F1"),
    ("f1_weighted", "Weighted F1"),
]


def discover_runs(runs_dir: str, seed: int = None) -> dict:
    """Find the latest run folder for every result name.

    Args:
        runs_dir: Directory holding run folders (``outputs/runs``).
        seed: If given, keep only runs with this seed.

    Returns:
        dict: ``{result_name: {"dir", "metrics"}}`` for runs found. Folder
            names end with a UTC timestamp, so the lexicographic maximum is
            the newest run.
    """
    found = {}
    if not os.path.isdir(runs_dir):
        return found
    for name in sorted(os.listdir(runs_dir)):
        run_dir = os.path.join(runs_dir, name)
        metrics_path = os.path.join(run_dir, "metrics.json")
        if not os.path.isfile(metrics_path):
            continue
        try:
            with open(metrics_path, "r", encoding="utf-8") as handle:
                metrics = json.load(handle)
        except (OSError, ValueError):
            continue
        model = metrics.get("model")
        if model not in RESULT_NAMES:
            continue
        if seed is not None and int(metrics.get("seed", -1)) != int(seed):
            continue
        previous = found.get(model)
        if previous is None or name > os.path.basename(previous["dir"]):
            found[model] = {"dir": run_dir, "metrics": metrics}
    return found


def build_comparison_table(runs: dict) -> tuple:
    """Build the metrics table and best-value map.

    Returns:
        tuple[pd.DataFrame, dict]: Table (rows in fixed result order, numeric
            or ``NaN`` for missing runs) and ``{(result, metric): value}``
            for the best value in every column.
    """
    rows = []
    for result_name in RESULT_NAMES:
        run = runs.get(result_name)
        row = {
            "Result": DISPLAY_NAMES[result_name],
            "ResultKey": result_name,
            "Training": TRAINING_MODE[result_name],
            "Status": "run" if run else "not run",
        }
        for key, _, _ in TABLE_METRICS:
            row[key] = (
                float(run["metrics"][key])
                if run and run["metrics"].get(key) is not None
                else np.nan
            )
        rows.append(row)
    table = pd.DataFrame(rows)

    best = {}
    for key, _, direction in TABLE_METRICS:
        values = table[key].dropna()
        if values.empty:
            continue
        target = values.max() if direction == "max" else values.min()
        for _, row in table.iterrows():
            if pd.notna(row[key]) and np.isclose(row[key], target):
                best[(row["ResultKey"], key)] = float(row[key])
    return table, best


def _table_display(table: pd.DataFrame) -> pd.DataFrame:
    """Return the human-facing table with ``not run`` for missing cells."""
    display = pd.DataFrame(
        {
            "Result": table["Result"],
            "Training": table["Training"],
        }
    )
    for key, label, _ in TABLE_METRICS:
        if key == "training_time_seconds":
            display[label] = [
                "not run" if pd.isna(v) else f"{v:.2f}"
                for v in table[key]
            ]
        else:
            display[label] = [
                "not run" if pd.isna(v) else f"{v:.4f}"
                for v in table[key]
            ]
    return display


def write_comparison_tables(table: pd.DataFrame, best: dict, output_dir: str):
    """Write CSV, Markdown and highlighted HTML versions of the table."""
    os.makedirs(output_dir, exist_ok=True)
    display = _table_display(table)

    display.to_csv(
        os.path.join(output_dir, "comparison_table.csv"), index=False
    )

    # Markdown with **bold** on best values.
    markdown_rows = []
    headers = list(display.columns)
    markdown_rows.append("| " + " | ".join(headers) + " |")
    markdown_rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row_index, row in table.iterrows():
        cells = [row["Result"], row["Training"]]
        for key, label, direction in TABLE_METRICS:
            value = row[key]
            if pd.isna(value):
                cells.append("not run")
            else:
                text = display.loc[row_index, label]
                if (row["ResultKey"], key) in best:
                    text = f"**{text}**"
                cells.append(text)
        markdown_rows.append("| " + " | ".join(cells) + " |")
    with open(
        os.path.join(output_dir, "comparison_table.md"), "w", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(markdown_rows) + "\n")

    # Highlighted HTML (best value per column in teal bold).
    html = [
        "<table><thead><tr><th>Result</th><th>Training</th>"
        + "".join(f"<th>{label}</th>" for _, label, _ in TABLE_METRICS)
        + "</tr></thead><tbody>"
    ]
    for row_index, row in table.iterrows():
        cells = [f"<td><b>{row['Result']}</b></td>", f"<td>{row['Training']}</td>"]
        for key, label, direction in TABLE_METRICS:
            value = row[key]
            if pd.isna(value):
                cells.append('<td style="color:#667">not run</td>')
            else:
                text = display.loc[row_index, label]
                if (row["ResultKey"], key) in best:
                    cells.append(
                        '<td style="background:#dcf0f2;font-weight:700">'
                        f"{text}</td>"
                    )
                else:
                    cells.append(f"<td>{text}</td>")
        html.append("<tr>" + "".join(cells) + "</tr>")
    html.append("</tbody></table>")
    with open(
        os.path.join(output_dir, "comparison_table.html"), "w", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(html))


def plot_grouped_metrics(table: pd.DataFrame, best: dict, output_path: str):
    """Graph 1: grouped bars for the five score metrics, best marked."""
    present = table.dropna(subset=["f1_macro"])
    if present.empty:
        return
    x = np.arange(len(PLOT_METRICS))
    width = 0.8 / len(present)
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, (_, row) in enumerate(present.iterrows()):
        values = [row[key] for key, _ in PLOT_METRICS]
        offsets = x - 0.4 + width * (index + 0.5)
        bars = ax.bar(offsets, values, width=width, label=row["Result"])
        for bar, (key, _) in zip(bars, PLOT_METRICS):
            if (row["ResultKey"], key) in best:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.6)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.004,
                    "*",
                    ha="center",
                    va="bottom",
                    fontsize=13,
                    fontweight="bold",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in PLOT_METRICS])
    ax.set_ylabel("Score")
    ax.set_title("Model comparison — best value in each metric marked *")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1_heatmap(runs: dict, output_path: str):
    """Graph 2: per-class F1 heatmap, results x classes."""
    rows = []
    labels = []
    class_names = None
    for result_name in RESULT_NAMES:
        run = runs.get(result_name)
        if not run:
            continue
        per_class = run["metrics"].get("per_class_f1") or {}
        if not per_class:
            continue
        if class_names is None:
            class_names = list(run["metrics"].get("class_names") or per_class.keys())
        labels.append(DISPLAY_NAMES[result_name])
        rows.append([float(per_class.get(name, np.nan)) for name in class_names])
    if not rows:
        return
    matrix = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.65), max(4, len(rows) * 0.6)))
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            if not np.isnan(value):
                ax.text(
                    c, r, f"{value:.2f}", ha="center", va="center",
                    fontsize=7,
                    color="white" if value > 0.6 else "black",
                )
    ax.set_title("Per-class F1 by result")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(runs: dict, output_dir: str):
    """Graph 3: one normalised confusion matrix PNG per run."""
    for result_name, run in runs.items():
        predictions_path = os.path.join(run["dir"], "predictions.csv")
        if not os.path.isfile(predictions_path):
            continue
        predictions = pd.read_csv(predictions_path, usecols=["y_true", "y_pred"])
        class_names = run["metrics"].get("class_names") or [
            str(i) for i in range(int(predictions["y_true"].max()) + 1)
        ]
        labels = list(range(len(class_names)))
        matrix = confusion_matrix(
            predictions["y_true"], predictions["y_pred"], labels=labels
        )
        row_sums = matrix.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            normalised = np.divide(
                matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                where=row_sums != 0,
            )
        size = max(6.0, len(class_names) * 0.7)
        fig, ax = plt.subplots(figsize=(size, size))
        image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(labels)
        ax.set_yticks(labels)
        ax.set_xticklabels(class_names, rotation=90, fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(
            f"Confusion Matrix — {DISPLAY_NAMES[result_name]} (row-normalised)"
        )
        for r in labels:
            for c in labels:
                if matrix[r, c] > 0:
                    ax.text(
                        c, r, f"{normalised[r, c]:.2f}",
                        ha="center", va="center", fontsize=6,
                        color="white" if normalised[r, c] > 0.5 else "black",
                    )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"confusion_matrix_{result_name}.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)


def plot_training_curves(runs: dict, output_path: str):
    """Graph 4: validation loss and validation macro-F1 per epoch/round."""
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(14, 5.5))
    plotted = False
    for result_name in RESULT_NAMES:
        run = runs.get(result_name)
        if not run:
            continue
        history_path = os.path.join(run["dir"], "history.csv")
        if not os.path.isfile(history_path):
            continue
        history = pd.read_csv(history_path)
        if history.empty or "epoch" not in history.columns:
            continue
        label = DISPLAY_NAMES[result_name]
        if "val_loss" in history.columns and history["val_loss"].notna().any():
            loss_ax.plot(
                history["epoch"], history["val_loss"], marker="o",
                markersize=3, label=label,
            )
        if (
            "val_f1_macro" in history.columns
            and history["val_f1_macro"].notna().any()
        ):
            f1_ax.plot(
                history["epoch"], history["val_f1_macro"], marker="s",
                markersize=3, label=label,
            )
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    loss_ax.set_xlabel("Epoch / federated round")
    loss_ax.set_ylabel("Validation loss")
    loss_ax.set_title("Validation loss")
    loss_ax.grid(alpha=0.3)
    loss_ax.legend(fontsize=8)
    f1_ax.set_xlabel("Epoch / federated round")
    f1_ax.set_ylabel("Validation macro-F1")
    f1_ax.set_title("Validation macro-F1")
    f1_ax.grid(alpha=0.3)
    f1_ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gap_chart(runs: dict, output_path: str):
    """Graph 5: federated minus centralized CNN-GRU, per metric."""
    federated = runs.get("cnn_gru_federated")
    centralized = runs.get("cnn_gru")
    if not federated or not centralized:
        return
    deltas = [
        float(federated["metrics"][key]) - float(centralized["metrics"][key])
        for key, _ in PLOT_METRICS
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#0b7a85" if value >= 0 else "#a35a00" for value in deltas]
    bars = ax.bar([label for _, label in PLOT_METRICS], deltas, color=colors)
    for bar, value in zip(bars, deltas):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.002 if value >= 0 else -0.002),
            f"{value:+.4f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Federated − Centralized CNN-GRU")
    ax.set_title("Cost of privacy: federated minus centralized CNN-GRU")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_time(table: pd.DataFrame, output_path: str):
    """Graph 6: training time per result."""
    present = table.dropna(subset=["training_time_seconds"])
    if present.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(
        present["Result"],
        present["training_time_seconds"],
        color="#0b7a85",
    )
    for bar, value in zip(bars, present["training_time_seconds"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel("Training time (seconds)")
    ax.set_title("Training time by result")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_comparison(
    runs_dir: str,
    output_dir: str,
    seed: int = 42,
) -> dict:
    """Build the table and every graph from the saved runs.

    Returns:
        dict: ``{"table": DataFrame, "runs_found": [...],
            "missing": [...], "files": [...]}``
    """
    os.makedirs(output_dir, exist_ok=True)
    runs = discover_runs(runs_dir, seed=seed)
    table, best = build_comparison_table(runs)
    write_comparison_tables(table, best, output_dir)

    files = [
        "comparison_table.csv",
        "comparison_table.md",
        "comparison_table.html",
    ]
    figures = {
        "grouped_metrics_bar.png": lambda path: plot_grouped_metrics(
            table, best, path
        ),
        "per_class_f1_heatmap.png": lambda path: plot_per_class_f1_heatmap(
            runs, path
        ),
        "training_curves.png": lambda path: plot_training_curves(runs, path),
        "gap_federated_vs_centralized.png": lambda path: plot_gap_chart(
            runs, path
        ),
        "training_time_bar.png": lambda path: plot_training_time(table, path),
    }
    for filename, plot_fn in figures.items():
        plot_fn(os.path.join(output_dir, filename))
        if os.path.isfile(os.path.join(output_dir, filename)):
            files.append(filename)

    plot_confusion_matrices(runs, output_dir)
    for result_name in runs:
        filename = f"confusion_matrix_{result_name}.png"
        if os.path.isfile(os.path.join(output_dir, filename)):
            files.append(filename)

    return {
        "table": table,
        "runs_found": [name for name in RESULT_NAMES if name in runs],
        "missing": [name for name in RESULT_NAMES if name not in runs],
        "files": files,
    }
