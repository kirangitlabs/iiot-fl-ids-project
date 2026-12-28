"""Build the 6-model v2 comparison table (CSV & Markdown) and graphs from saved metrics only.

No retraining or prediction is performed. All numbers are read directly from
saved JSON/CSV files under ``outputs/results_v2/``.

Outputs written to ``outputs/results_v2/comparison/``:
  - ``comparison_table_v2.csv``
  - ``comparison_table_v2.md``
  - ``accuracy_and_macro_f1_v2.png``
  - ``false_alarm_rate_v2.png``
  - ``per_class_recall_heatmap_v2.png``
  - ``federated_round_curve_v2.png``
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2")
OUT_DIR = os.path.join(V2_DIR, "comparison")


def _load_json(rel_path: str) -> dict:
    with open(os.path.join(V2_DIR, rel_path), "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    ml = _load_json("metrics.json")["models"]["random_forest"]
    lr_full = _load_json("logistic_regression_improved/metrics.json")
    lr = lr_full["test_metrics"]
    cnn1d = _load_json("cnn1d_sqrt/cnn1d_metrics.json")
    gru = _load_json("gru_only_sqrt/gru_only_metrics.json")
    cent = _load_json("centralized_sqrt/centralized_metrics.json")
    fed = _load_json("federated_20r_sqrt/federated_metrics.json")

    rows = [
        {
            "model": "Random Forest v2",
            "method": "Tree ensemble (centralized)",
            "class_weights": "balanced",
            "accuracy": ml["accuracy"],
            "macro_f1": ml["macro_f1"],
            "false_alarm_rate": ml["binary"]["false_alarm_rate"],
            "detection_rate": ml["binary"]["attack_detection_rate"],
            "missed_attack_rate": ml["binary"]["missed_attack_rate"],
            "per_class_recall": ml["per_class_recall"],
        },
        {
            "model": "Logistic Regression v2",
            "method": "Linear (centralized)",
            "class_weights": "sqrt_balanced_cap_10.0",
            "accuracy": lr["accuracy"],
            "macro_f1": lr["macro_f1"],
            "false_alarm_rate": lr["false_alarm_rate"],
            "detection_rate": lr["attack_detection_rate"],
            "missed_attack_rate": lr["missed_attack_rate"],
            "per_class_recall": lr["per_class_recall"],
        },
        {
            "model": "CNN-1D v2",
            "method": "Deep learning (centralized)",
            "class_weights": cnn1d["class_weight_scheme"],
            "accuracy": cnn1d["accuracy"],
            "macro_f1": cnn1d["macro_f1"],
            "false_alarm_rate": cnn1d["binary"]["false_alarm_rate"],
            "detection_rate": cnn1d["binary"]["attack_detection_rate"],
            "missed_attack_rate": cnn1d["binary"]["missed_attack_rate"],
            "per_class_recall": cnn1d["per_class_recall"],
        },
        {
            "model": "GRU-only v2",
            "method": "Deep learning (centralized)",
            "class_weights": gru["class_weight_scheme"],
            "accuracy": gru["accuracy"],
            "macro_f1": gru["macro_f1"],
            "false_alarm_rate": gru["binary"]["false_alarm_rate"],
            "detection_rate": gru["binary"]["attack_detection_rate"],
            "missed_attack_rate": gru["binary"]["missed_attack_rate"],
            "per_class_recall": gru["per_class_recall"],
        },
        {
            "model": "Centralized CNN-GRU v2",
            "method": "Hybrid DL (centralized)",
            "class_weights": cent["class_weight_scheme"],
            "accuracy": cent["accuracy"],
            "macro_f1": cent["macro_f1"],
            "false_alarm_rate": cent["binary"]["false_alarm_rate"],
            "detection_rate": cent["binary"]["attack_detection_rate"],
            "missed_attack_rate": cent["binary"]["missed_attack_rate"],
            "per_class_recall": cent["per_class_recall"],
        },
        {
            "model": "Federated CNN-GRU v2 (FedAvg 4c×20r)",
            "method": "Hybrid DL (simulated FedAvg)",
            "class_weights": fed["class_weight_scheme"],
            "accuracy": fed["accuracy"],
            "macro_f1": fed["macro_f1"],
            "false_alarm_rate": fed["binary"]["false_alarm_rate"],
            "detection_rate": fed["binary"]["attack_detection_rate"],
            "missed_attack_rate": fed["binary"]["missed_attack_rate"],
            "per_class_recall": fed["per_class_recall"],
        },
    ]

    table_df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "method": r["method"],
                "class_weights": r["class_weights"],
                "accuracy": round(float(r["accuracy"]), 4),
                "macro_f1": round(float(r["macro_f1"]), 4),
                "false_alarm_rate": round(float(r["false_alarm_rate"]), 6),
                "detection_rate": round(float(r["detection_rate"]), 6),
                "missed_attack_rate": round(float(r["missed_attack_rate"]), 6),
            }
            for r in rows
        ]
    )
    table_df.to_csv(os.path.join(OUT_DIR, "comparison_table_v2.csv"), index=False)

    md_lines = [
        "# 6-Model v2 Comparison (66 Leak-Fixed Features)",
        "",
        "All metrics are read directly from saved files under `outputs/results_v2/` (no retraining).",
        "Evaluated on the same 389,090 held-out test rows.",
        "",
        "| Model | Method | Class Weights | Accuracy | Macro F1 | False Alarm Rate (FPR) | Detection Rate (TPR) | Missed Attack Rate (FNR) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table_df.iterrows():
        md_lines.append(
            f"| {row['model']} | {row['method']} | `{row['class_weights']}` | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['false_alarm_rate']:.6f} | {row['detection_rate']:.6f} | "
            f"{row['missed_attack_rate']:.6f} |"
        )
    md_lines.extend(
        [
            "",
            "**Methodological notes:**",
            "- **Random Forest v2** is a centralized tree ensemble trained with scikit-learn `balanced` class weights.",
            "- **Centralized CNN-GRU v2** is trained centrally with full-batch visibility per epoch using `sqrt_balanced_cap_10.0` class weights (best epoch selected by validation macro F1).",
            "- **Federated CNN-GRU v2** uses simulated sequential FedAvg (`mu=0.0`, 4 IID clients, 20 rounds, 1 local epoch, fresh model/optimizer per client per round) with `sqrt_balanced_cap_10.0` class weights (best round selected by validation macro F1).",
            "- **Logistic Regression v2**, **CNN-1D v2**, and **GRU-only v2** all use `sqrt_balanced_cap_10.0` class weights.",
        ]
    )
    with open(os.path.join(OUT_DIR, "comparison_table_v2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    short_names = [
        "RF v2",
        "LR v2",
        "CNN-1D v2",
        "GRU-only v2",
        "Cent. CNN-GRU v2",
        "Fed. CNN-GRU v2",
    ]
    accs = [r["accuracy"] for r in rows]
    f1s = [r["macro_f1"] for r in rows]
    fars = [r["false_alarm_rate"] for r in rows]

    # 1. Accuracy and Macro F1 side-by-side bars
    x = np.arange(len(short_names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy", color="#1f77b4")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("6-Model v2 Comparison: Test Accuracy & Macro F1 (66 Features)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "accuracy_and_macro_f1_v2.png"), dpi=150)
    plt.close(fig)

    # 2. False Alarm Rate (FPR) bar chart
    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.bar(short_names, fars, color="#d62728", alpha=0.88)
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylabel("False Alarm Rate (Binary Normal vs Attack FPR)")
    ax.set_title("6-Model v2 Comparison: False Alarm Rate (Lower is Better)")
    ax.set_ylim(0, max(fars) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "false_alarm_rate_v2.png"), dpi=150)
    plt.close(fig)

    # 3. Per-class recall heatmap
    classes = list(rows[0]["per_class_recall"].keys())
    matrix = np.array([[r["per_class_recall"][c] for r in rows] for c in classes], dtype=float)
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(short_names)))
    ax.set_xticklabels(short_names, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_title("Per-Class Test Recall Heatmap — 6 Models (66 Leak-Fixed Features)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Recall")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val >= 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "per_class_recall_heatmap_v2.png"), dpi=150)
    plt.close(fig)

    # 4. Federated round-by-round curve
    fed_hist = pd.read_csv(os.path.join(V2_DIR, "federated_20r_sqrt", "federated_history.csv"))
    fig, ax1 = plt.subplots(figsize=(9.5, 5))
    ax1.plot(fed_hist["round"], fed_hist["val_accuracy"], marker="o", label="Val Accuracy", color="#1f77b4")
    ax1.plot(fed_hist["round"], fed_hist["val_macro_f1"], marker="s", label="Val Macro F1", color="#ff7f0e")
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Validation Score")
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks(fed_hist["round"])
    ax1.grid(True, linestyle="--", alpha=0.4)
    best_row = fed_hist.loc[fed_hist["val_macro_f1"].idxmax()]
    ax1.axvline(best_row["round"], color="green", linestyle=":", alpha=0.8, label=f"Best Round ({int(best_row['round'])})")
    ax1.set_title("Federated CNN-GRU v2 (FedAvg 4c×20r, sqrt cap=10): Round-by-Round Validation")
    ax1.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "federated_round_curve_v2.png"), dpi=150)
    plt.close(fig)

    print(f"Saved comparison table and 4 graphs to {OUT_DIR}")


if __name__ == "__main__":
    main()
