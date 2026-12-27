"""Train Random Forest and Logistic Regression on the 66-feature v2 dataset.

Uses ``data/processed_v2/edge_iiotset_processed_66f.parquet`` and
``outputs/artifacts_v2/``. Saves models, numeric confusion matrices,
classification reports, and metrics under ``outputs/results_v2/`` without
touching any existing results.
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
from sklearn.ensemble import RandomForestClassifier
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

PARQUET_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
)
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2")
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
    test_idx = np.asarray(_load_pickle("test_indices.pkl"))
    label_encoder = _load_pickle("label_encoder.pkl")
    class_names = [str(c) for c in label_encoder.classes_]

    assert len(feature_names) == 66, f"Expected 66 features, got {len(feature_names)}"

    X_train = df.iloc[train_idx][feature_names].to_numpy(dtype=np.float32)
    y_train = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())
    X_test = df.iloc[test_idx][feature_names].to_numpy(dtype=np.float32)
    y_test = label_encoder.transform(df.iloc[test_idx]["label"].to_numpy())

    assert X_train.shape[1] == 66 and X_test.shape[1] == 66
    print(
        f"Confirmed shapes: X_train={X_train.shape}, X_test={X_test.shape}, "
        f"num_features={X_train.shape[1]}, num_classes={len(class_names)}"
    )

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            random_state=SEED,
            max_iter=3000,
            n_jobs=-1,
        ),
    }

    normal_idx = class_names.index("Normal")
    summary = {
        "dataset": "data/processed_v2/edge_iiotset_processed_66f.parquet",
        "artifacts": "outputs/artifacts_v2",
        "num_features": int(X_train.shape[1]),
        "num_train_rows": int(X_train.shape[0]),
        "num_test_rows": int(X_test.shape[0]),
        "seed": SEED,
        "models": {},
    }

    for name, model in models.items():
        print(f"\n=== Training {name} ===")
        converged = True
        conv_warnings = []
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
        train_time_sec = time.perf_counter() - t0

        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                converged = False
                conv_warnings.append(str(w.message))

        if name == "logistic_regression":
            n_iter = [int(x) for x in np.atleast_1d(model.n_iter_)]
            print(f"Logistic Regression n_iter_={n_iter}, converged={converged}")
            if conv_warnings:
                print(f"ConvergenceWarning: {conv_warnings[0]}")

        model_path = os.path.join(OUT_DIR, f"{name}_v2.joblib")
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path} ({train_time_sec:.2f}s)")

        y_pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))

        tn = int(cm[normal_idx, normal_idx])
        fp = int(cm[normal_idx, :].sum() - tn)
        fn = int(cm[:, normal_idx].sum() - tn)
        tp = int(cm.sum() - tn - fp - fn)
        far = fp / (fp + tn) if (fp + tn) else 0.0
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fnr = fn / (tp + fn) if (tp + fn) else 0.0

        report_dict = classification_report(
            y_test, y_pred, target_names=class_names, digits=4, output_dict=True, zero_division=0
        )
        report_txt = classification_report(
            y_test, y_pred, target_names=class_names, digits=4, zero_division=0
        )

        np.savetxt(
            os.path.join(OUT_DIR, f"{name}_confusion_matrix.csv"),
            cm,
            fmt="%d",
            delimiter=",",
        )
        with open(os.path.join(OUT_DIR, f"{name}_classification_report.txt"), "w", encoding="utf-8") as f:
            f.write(report_txt)

        summary["models"][name] = {
            "num_features_used": int(X_train.shape[1]),
            "model_path": model_path,
            "train_time_sec": round(train_time_sec, 2),
            "converged": converged,
            "convergence_warnings": conv_warnings,
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "binary": {
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "false_alarm_rate": far,
                "attack_detection_rate": tpr,
                "missed_attack_rate": fnr,
            },
            "per_class_recall": {c: round(float(report_dict[c]["recall"]), 4) for c in class_names},
        }
        if name == "logistic_regression":
            summary["models"][name]["n_iter"] = [int(x) for x in np.atleast_1d(model.n_iter_)]

        print(
            f"[{name}] acc={acc:.4f} | macro_f1={macro_f1:.4f} | "
            f"FAR={far:.6f} | TPR={tpr:.6f} | FNR={fnr:.6f} | time={train_time_sec:.2f}s"
        )
        print("Per-class recall:")
        for c in class_names:
            print(f"  {c:22s}: {report_dict[c]['recall']:.4f}")

        # Save after each model finishes
        with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"\nALL DONE. Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
