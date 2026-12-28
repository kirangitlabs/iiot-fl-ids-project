"""Compare three class-weight options for Logistic Regression v2 on branch leakfix.

Options:
  1. balanced       : scikit-learn balanced class weights
  2. sqrt_cap10     : shared compute_capped_sqrt_class_weights(..., cap=10.0)
  3. none           : unweighted (class_weight=None)

Uses data/processed_v2/edge_iiotset_processed_66f.parquet (already MinMax-scaled
in [0, 1] on training data only) and outputs/artifacts_v2/.
Selects the winner strictly by validation macro F1, then evaluates ONLY the
chosen option on the test split once. Saves outputs to
outputs/results_v2/logistic_regression_improved/.
"""

import json
import os
import pickle
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.splits import compute_capped_sqrt_class_weights

PARQUET_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
)
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "logistic_regression_improved")
SEED = 42


def _load_pickle(filename: str):
    with open(os.path.join(ARTIFACTS_DIR, filename), "rb") as f:
        return pickle.load(f)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading 66-feature v2 dataset and artifacts...")
    df = pd.read_parquet(PARQUET_PATH)
    feature_names = list(_load_pickle("feature_names.pkl"))
    train_idx = np.asarray(_load_pickle("train_final_indices.pkl"))
    val_idx = np.asarray(_load_pickle("validation_indices.pkl"))
    test_idx = np.asarray(_load_pickle("test_indices.pkl"))
    label_encoder = _load_pickle("label_encoder.pkl")
    class_names = [str(c) for c in label_encoder.classes_]
    num_classes = len(class_names)
    normal_idx = class_names.index("Normal")

    assert len(feature_names) == 66

    X_train = df.iloc[train_idx][feature_names].to_numpy(dtype=np.float32)
    y_train = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())
    X_val = df.iloc[val_idx][feature_names].to_numpy(dtype=np.float32)
    y_val = label_encoder.transform(df.iloc[val_idx]["label"].to_numpy())
    X_test = df.iloc[test_idx][feature_names].to_numpy(dtype=np.float32)
    y_test = label_encoder.transform(df.iloc[test_idx]["label"].to_numpy())

    # Features are already MinMax-scaled in [0, 1]; verify range.
    tr_min, tr_max = float(X_train.min()), float(X_train.max())
    print(
        f"Confirmed shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape} | "
        f"X_train range=[{tr_min:.4f}, {tr_max:.4f}] (already scaled)"
    )

    sqrt_cw = compute_capped_sqrt_class_weights(y_train, num_classes=num_classes, cap=10.0)
    options = [
        ("balanced", "balanced"),
        ("sqrt_cap10", sqrt_cw),
        ("none", None),
    ]

    val_results = []
    models = {}
    for name, cw in options:
        print(f"\n=== Training LogisticRegression ({name}) ===")
        converged = True
        conv_warnings = []
        model = LogisticRegression(
            class_weight=cw,
            random_state=SEED,
            max_iter=3000,
            n_jobs=-1,
        )
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                converged = False
                conv_warnings.append(str(w.message))

        val_pred = model.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_macro_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        cm_val = confusion_matrix(y_val, val_pred, labels=list(range(num_classes)))
        tn_v = int(cm_val[normal_idx, normal_idx])
        fp_v = int(cm_val[normal_idx, :].sum() - tn_v)
        val_far = fp_v / (fp_v + tn_v) if (fp_v + tn_v) else 0.0

        n_iter = [int(x) for x in np.atleast_1d(model.n_iter_)]
        print(
            f"[{name}] time={train_time:.1f}s | n_iter={n_iter} | converged={converged} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f} | val_FAR={val_far:.6f}"
        )
        val_results.append(
            {
                "option": name,
                "train_time_sec": round(train_time, 2),
                "n_iter": n_iter,
                "converged": converged,
                "convergence_warnings": conv_warnings,
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "val_false_alarm_rate": round(val_far, 6),
            }
        )
        models[name] = model

    # Choose strictly by validation macro F1
    best_entry = max(val_results, key=lambda r: r["val_macro_f1"])
    best_name = best_entry["option"]
    best_model = models[best_name]
    print(
        f"\nSelected BEST option by val_macro_f1: {best_name} "
        f"(val_macro_f1={best_entry['val_macro_f1']:.4f}, val_acc={best_entry['val_accuracy']:.4f})"
    )

    model_path = os.path.join(OUT_DIR, f"logistic_regression_{best_name}_v2.joblib")
    joblib.dump(best_model, model_path)

    # Evaluate ONLY the chosen option on test data ONCE
    test_pred = best_model.predict(X_test)
    test_acc = float(accuracy_score(y_test, test_pred))
    test_macro_f1 = float(f1_score(y_test, test_pred, average="macro", zero_division=0))
    test_weighted_f1 = float(f1_score(y_test, test_pred, average="weighted", zero_division=0))
    cm_test = confusion_matrix(y_test, test_pred, labels=list(range(num_classes)))
    tn = int(cm_test[normal_idx, normal_idx])
    fp = int(cm_test[normal_idx, :].sum() - tn)
    fn = int(cm_test[:, normal_idx].sum() - tn)
    tp = int(cm_test.sum() - tn - fp - fn)
    test_far = fp / (fp + tn) if (fp + tn) else 0.0
    test_tpr = tp / (tp + fn) if (tp + fn) else 0.0
    test_fnr = fn / (tp + fn) if (tp + fn) else 0.0

    report_txt = classification_report(
        y_test, test_pred, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, test_pred, target_names=class_names, digits=4, output_dict=True, zero_division=0
    )

    np.savetxt(os.path.join(OUT_DIR, "confusion_matrix.csv"), cm_test, fmt="%d", delimiter=",")
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)

    summary = {
        "num_features": 66,
        "already_scaled": True,
        "validation_comparison": val_results,
        "chosen_option": best_name,
        "model_path": model_path,
        "test_metrics": {
            "accuracy": round(test_acc, 6),
            "macro_f1": round(test_macro_f1, 6),
            "weighted_f1": round(test_weighted_f1, 6),
            "false_alarm_rate": round(test_far, 6),
            "attack_detection_rate": round(test_tpr, 6),
            "missed_attack_rate": round(test_fnr, 6),
            "per_class_recall": {c: round(float(report_dict[c]["recall"]), 4) for c in class_names},
        },
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDONE | chosen={best_name} | test acc={test_acc:.4f} | "
        f"test macro_f1={test_macro_f1:.4f} | test FAR={test_far:.6f} | "
        f"TPR={test_tpr:.6f} | FNR={test_fnr:.6f}"
    )


if __name__ == "__main__":
    main()
