"""Generate comparison charts across all 7 evaluated models.

Reads numbers exclusively from the saved result files under ``outputs/results/``
(no hardcoded metrics) and writes three figures to ``outputs/results/comparison/``:
  - ``accuracy_comparison.png``
  - ``macro_f1_comparison.png``
  - ``per_class_recall_heatmap.png``

Usage:
    python experiments/plot_comparison.py
"""

import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = os.path.join("outputs", "results")
OUT_DIR = os.path.join(RESULTS_DIR, "comparison")


def _parse_classification_report_recall(path: str) -> dict:
    """Parse per-class recall from a scikit-learn classification_report.txt."""
    recalls = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(("precision", "accuracy", "macro avg", "weighted avg")):
                continue
            parts = re.split(r"\s+", line)
            if len(parts) >= 5:
                cls_name = parts[0]
                recalls[cls_name] = float(parts[2])
    return recalls


def _load_comparison_table(path: str) -> dict:
    rows = {}
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[row["Model"]] = {
                "accuracy": float(row["Accuracy"]),
                "f1_macro": float(row["F1_Macro"]),
            }
    return rows


def _plot_bar(names: list, values: list, title: str, ylabel: str, output_path: str, color: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(names))
    bars = ax.bar(x, values, color=color, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_recall_heatmap(models: list, class_names: list, matrix: np.ndarray, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 8.5))
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=9.5)
    ax.set_title("Per-Class Recall Comparison Across All 7 Models (389,090 test rows)", fontsize=13, fontweight="bold", pad=12)

    for i in range(len(class_names)):
        for j in range(len(models)):
            val = matrix[i, j]
            text_color = "white" if val >= 0.55 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Recall", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    comp = _load_comparison_table(os.path.join(RESULTS_DIR, "comparison_table.csv"))
    with open(os.path.join(RESULTS_DIR, "baselines", "metrics.json"), "r", encoding="utf-8") as fh:
        ml = json.load(fh)["metrics"]
    with open(os.path.join(RESULTS_DIR, "baselines", "dl", "cnn1d_metrics.json"), "r", encoding="utf-8") as fh:
        cnn1d = json.load(fh)
    with open(os.path.join(RESULTS_DIR, "baselines", "dl", "gru_only_metrics.json"), "r", encoding="utf-8") as fh:
        gru_only = json.load(fh)
    with open(os.path.join(RESULTS_DIR, "federated_4c_10r", "metrics.json"), "r", encoding="utf-8") as fh:
        fed4 = json.load(fh)

    models = [
        ("Random Forest", ml["random_forest"]["accuracy"], ml["random_forest"]["f1_macro"],
         os.path.join(RESULTS_DIR, "baselines", "random_forest_classification_report.txt")),
        ("Centralized CNN-GRU", comp["Centralized"]["accuracy"], comp["Centralized"]["f1_macro"],
         os.path.join(RESULTS_DIR, "centralized_classification_report.txt")),
        ("Logistic Regression", ml["logistic_regression"]["accuracy"], ml["logistic_regression"]["f1_macro"],
         os.path.join(RESULTS_DIR, "baselines", "logistic_regression_classification_report.txt")),
        ("FedAvg 2c×5r CNN-GRU", comp["Federated"]["accuracy"], comp["Federated"]["f1_macro"],
         os.path.join(RESULTS_DIR, "federated_classification_report.txt")),
        ("FedAvg 4c×10r CNN-GRU", fed4["accuracy"], fed4["f1_macro"],
         os.path.join(RESULTS_DIR, "federated_4c_10r", "classification_report.txt")),
        ("GRU-only", gru_only["accuracy"], gru_only["f1_macro"],
         os.path.join(RESULTS_DIR, "baselines", "dl", "gru_only_classification_report.txt")),
        ("CNN-1D", cnn1d["accuracy"], cnn1d["f1_macro"],
         os.path.join(RESULTS_DIR, "baselines", "dl", "cnn1d_classification_report.txt")),
    ]

    names = [m[0] for m in models]
    accuracies = [m[1] for m in models]
    macro_f1s = [m[2] for m in models]

    _plot_bar(
        names,
        accuracies,
        "Test Accuracy Comparison — All 7 Models (389,090 test rows)",
        "Accuracy",
        os.path.join(OUT_DIR, "accuracy_comparison.png"),
        "#2b6cb0",
    )
    _plot_bar(
        names,
        macro_f1s,
        "Macro F1 Comparison — All 7 Models (389,090 test rows)",
        "Macro F1",
        os.path.join(OUT_DIR, "macro_f1_comparison.png"),
        "#2f855a",
    )

    recalls_per_model = [_parse_classification_report_recall(m[3]) for m in models]
    class_names = sorted(recalls_per_model[0].keys())
    matrix = np.zeros((len(class_names), len(models)), dtype=float)
    for j, rdict in enumerate(recalls_per_model):
        for i, cls_name in enumerate(class_names):
            matrix[i, j] = rdict[cls_name]

    _plot_recall_heatmap(
        names,
        class_names,
        matrix,
        os.path.join(OUT_DIR, "per_class_recall_heatmap.png"),
    )

    print("Saved 3 charts to:", OUT_DIR)
    for fn in ("accuracy_comparison.png", "macro_f1_comparison.png", "per_class_recall_heatmap.png"):
        print(" -", os.path.join(OUT_DIR, fn))


if __name__ == "__main__":
    main()
