"""Compute binary (Normal vs Attack) and per-class FPR for the six shown models.

Uses saved Keras weights only — no training or retraining is performed.
Models without saved weights or a numeric confusion matrix are recorded as
"not available".

Outputs are written to ``outputs/results/fpr/``:
  - ``fpr_summary.json``
  - ``binary_fpr_table.csv``
  - ``per_class_fpr.csv``
  - ``README.md``
"""

import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import load_model

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.utils.model_io import load_saved_model
from src.utils.splits import resolve_feature_columns


def _load_pickle(artifacts_dir: str, filename: str):
    path = os.path.join(artifacts_dir, filename)
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _read_report_accuracy(report_path: str) -> float:
    with open(report_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    match = re.search(r"^\s*accuracy\s+([0-9.]+)", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not parse accuracy from {report_path}")
    return float(match.group(1))


def _read_json_accuracy(json_path: str) -> float:
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return float(data["accuracy"])


def _compute_metrics_from_cm(cm: np.ndarray, class_names: list[str]) -> dict:
    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = correct / total if total else 0.0

    normal_idx = class_names.index("Normal")
    tn = int(cm[normal_idx, normal_idx])
    fp = int(cm[normal_idx, :].sum() - tn)
    fn = int(cm[:, normal_idx].sum() - tn)
    tp = int(total - tn - fp - fn)

    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0.0
    attack_detection_rate = tp / (tp + fn) if (tp + fn) else 0.0
    missed_attack_rate = fn / (tp + fn) if (tp + fn) else 0.0

    per_class_fpr = {}
    for i, name in enumerate(class_names):
        tp_c = int(cm[i, i])
        fn_c = int(cm[i, :].sum() - tp_c)
        fp_c = int(cm[:, i].sum() - tp_c)
        tn_c = int(total - tp_c - fn_c - fp_c)
        per_class_fpr[name] = fp_c / (fp_c + tn_c) if (fp_c + tn_c) else 0.0

    macro_fpr = float(np.mean(list(per_class_fpr.values())))

    return {
        "num_test_rows": total,
        "computed_accuracy": accuracy,
        "binary": {
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "false_alarm_rate": false_alarm_rate,
            "attack_detection_rate": attack_detection_rate,
            "missed_attack_rate": missed_attack_rate,
        },
        "macro_fpr": macro_fpr,
        "per_class_fpr": per_class_fpr,
    }


def main() -> None:
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    artifacts_dir = os.path.join(PROJECT_ROOT, config["paths"]["artifacts_dir"])
    processed_path = os.path.join(
        PROJECT_ROOT,
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "results", "fpr")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading test split...")
    df = read_processed(processed_path)
    label_column = config.get("dataset", {}).get("derived_label_column", "label")
    feature_names = _load_pickle(artifacts_dir, "feature_names.pkl")
    test_idx = _load_pickle(artifacts_dir, "test_indices.pkl")
    label_encoder = _load_pickle(artifacts_dir, "label_encoder.pkl")
    scaler = _load_pickle(artifacts_dir, "scaler.pkl")
    class_names = [str(c) for c in label_encoder.classes_]

    X_test_df = df.iloc[test_idx][feature_names]
    y_test = label_encoder.transform(df.iloc[test_idx][label_column].to_numpy())
    X_test_scaled = X_test_df.to_numpy(dtype=np.float32)
    X_test = np.expand_dims(X_test_scaled, axis=-1)
    print(f"Loaded {len(y_test):,} test rows, shape={X_test.shape}, classes={len(class_names)}")

    models = [
        {
            "name": "Centralized CNN-GRU",
            "model_path": os.path.join(PROJECT_ROOT, "outputs", "models", "centralized_best_model.h5"),
            "expected_accuracy": _read_report_accuracy(
                os.path.join(PROJECT_ROOT, "outputs", "results", "centralized_classification_report.txt")
            ),
            "source": "outputs/models/centralized_best_model.h5",
        },
        {
            "name": "Federated CNN-GRU (FedAvg 2c×5r)",
            "model_path": os.path.join(PROJECT_ROOT, "outputs", "models", "federated_global_model_keras215_v2.h5"),
            "expected_accuracy": _read_report_accuracy(
                os.path.join(PROJECT_ROOT, "outputs", "results", "federated_classification_report.txt")
            ),
            "source": "outputs/models/federated_global_model_keras215_v2.h5",
        },
        {
            "name": "Random Forest",
            "model_path": None,
            "expected_accuracy": 0.9887,
            "source": "not available",
        },
        {
            "name": "Logistic Regression",
            "model_path": None,
            "expected_accuracy": 0.9333,
            "source": "not available",
        },
        {
            "name": "CNN-1D",
            "model_path": os.path.join(
                PROJECT_ROOT, "outputs", "runs", "dl_baselines_20261227T040500Z", "models", "cnn1d_best_model.h5"
            ),
            "expected_accuracy": _read_json_accuracy(
                os.path.join(PROJECT_ROOT, "outputs", "results", "baselines", "dl", "cnn1d_metrics.json")
            ),
            "source": "outputs/runs/dl_baselines_20261227T040500Z/models/cnn1d_best_model.h5",
        },
        {
            "name": "GRU-only",
            "model_path": os.path.join(
                PROJECT_ROOT, "outputs", "runs", "dl_baselines_20261227T040500Z", "models", "gru_only_best_model.h5"
            ),
            "expected_accuracy": _read_json_accuracy(
                os.path.join(PROJECT_ROOT, "outputs", "results", "baselines", "dl", "gru_only_metrics.json")
            ),
            "source": "outputs/runs/dl_baselines_20261227T040500Z/models/gru_only_best_model.h5",
        },
    ]

    summary = {}
    binary_rows = []
    per_class_rows = {}

    for spec in models:
        name = spec["name"]
        path = spec["model_path"]
        if path is None or not os.path.exists(path):
            print(f"[{name}] not available (no saved weights or numeric confusion matrix)")
            summary[name] = {
                "status": "not available",
                "source": "not available",
                "expected_accuracy": spec["expected_accuracy"],
            }
            binary_rows.append(
                {
                    "model": name,
                    "status": "not available",
                    "saved_accuracy": f"{spec['expected_accuracy']:.4f}",
                    "computed_accuracy": "not available",
                    "accuracy_match": "not available",
                    "false_alarm_rate_fpr": "not available",
                    "attack_detection_rate_tpr": "not available",
                    "missed_attack_rate_fnr": "not available",
                    "macro_fpr": "not available",
                }
            )
            per_class_rows[name] = {c: "not available" for c in class_names}
            continue

        print(f"[{name}] loading {spec['source']} and predicting...")
        model = load_saved_model(path, config)
        probs = model.predict(X_test, batch_size=2048, verbose=0)
        y_pred = np.argmax(probs, axis=1)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        metrics = _compute_metrics_from_cm(cm, class_names)
        acc_diff = abs(metrics["computed_accuracy"] - spec["expected_accuracy"])
        acc_match = acc_diff <= 1e-3

        print(
            f"[{name}] acc={metrics['computed_accuracy']:.4f} "
            f"(expected={spec['expected_accuracy']:.4f}, match={acc_match}) | "
            f"FAR={metrics['binary']['false_alarm_rate']:.4f} | "
            f"TPR={metrics['binary']['attack_detection_rate']:.4f} | "
            f"FNR={metrics['binary']['missed_attack_rate']:.4f} | "
            f"macro_FPR={metrics['macro_fpr']:.4f}"
        )

        summary[name] = {
            "status": "computed",
            "source": spec["source"],
            "expected_accuracy": spec["expected_accuracy"],
            "accuracy_diff": acc_diff,
            "accuracy_match": acc_match,
            **metrics,
        }
        binary_rows.append(
            {
                "model": name,
                "status": "computed",
                "saved_accuracy": f"{spec['expected_accuracy']:.4f}",
                "computed_accuracy": f"{metrics['computed_accuracy']:.4f}",
                "accuracy_match": str(acc_match),
                "false_alarm_rate_fpr": f"{metrics['binary']['false_alarm_rate']:.6f}",
                "attack_detection_rate_tpr": f"{metrics['binary']['attack_detection_rate']:.6f}",
                "missed_attack_rate_fnr": f"{metrics['binary']['missed_attack_rate']:.6f}",
                "macro_fpr": f"{metrics['macro_fpr']:.6f}",
            }
        )
        per_class_rows[name] = {c: f"{v:.6f}" for c, v in metrics["per_class_fpr"].items()}

    with open(os.path.join(out_dir, "fpr_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    pd.DataFrame(binary_rows).to_csv(os.path.join(out_dir, "binary_fpr_table.csv"), index=False)

    per_class_df = pd.DataFrame(per_class_rows, index=class_names)
    per_class_df.index.name = "class_name"
    per_class_df.to_csv(os.path.join(out_dir, "per_class_fpr.csv"))

    readme_lines = [
        "# False Positive Rate (FPR) Results",
        "",
        "Computed on the same 389,090 test rows using saved Keras model weights only (no training or retraining).",
        "Random Forest and Logistic Regression have no saved weights or numeric confusion matrices, so they are listed as `not available`.",
        "",
        "Files:",
        "- `fpr_summary.json`: full binary counts (TN/FP/FN/TP), rates, accuracy check, and per-class FPR.",
        "- `binary_fpr_table.csv`: Normal vs. Attack summary table.",
        "- `per_class_fpr.csv`: per-class FPR for all 15 classes.",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(readme_lines) + "\n")

    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
