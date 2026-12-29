"""Train centralized CNN-GRU on the leak-fixed 66-feature v2 dataset.

Uses ``data/processed_v2/edge_iiotset_processed_66f.parquet`` and
``outputs/artifacts_v2/``. Saves weights, history, numeric confusion matrix,
classification report, and metrics under ``outputs/results_v2/`` without
touching any existing results.
"""

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models.architectures import build_model
from src.utils.config_loader import load_config
from src.utils.seed import set_global_seed
from src.utils.splits import compute_balanced_class_weights

PARQUET_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
)
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2")


def _load_pickle(filename: str):
    with open(os.path.join(ARTIFACTS_DIR, filename), "rb") as f:
        return pickle.load(f)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    seed = int(config.get("project", {}).get("seed", 42))
    set_global_seed(seed)

    print("Loading 66-feature v2 dataset and artifacts...")
    df = pd.read_parquet(PARQUET_PATH)
    feature_names = list(_load_pickle("feature_names.pkl"))
    train_idx = np.asarray(_load_pickle("train_final_indices.pkl"))
    val_idx = np.asarray(_load_pickle("validation_indices.pkl"))
    test_idx = np.asarray(_load_pickle("test_indices.pkl"))
    label_encoder = _load_pickle("label_encoder.pkl")
    class_names = [str(c) for c in label_encoder.classes_]
    num_classes = len(class_names)

    assert len(feature_names) == 66, f"Expected 66 features, got {len(feature_names)}"

    X_train = np.expand_dims(df.iloc[train_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_train_int = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())
    y_train = to_categorical(y_train_int, num_classes=num_classes)

    X_val = np.expand_dims(df.iloc[val_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_val_int = label_encoder.transform(df.iloc[val_idx]["label"].to_numpy())
    y_val = to_categorical(y_val_int, num_classes=num_classes)

    X_test = np.expand_dims(df.iloc[test_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_test_int = label_encoder.transform(df.iloc[test_idx]["label"].to_numpy())

    class_weights = compute_balanced_class_weights(y_train_int, num_classes)
    batch_size = int(config["training"]["batch_size"])
    max_epochs = 20
    patience = 3

    print(
        f"Confirmed shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}, "
        f"classes={num_classes}, batch_size={batch_size}, max_epochs={max_epochs}, patience={patience}, seed={seed}"
    )

    model = build_model(
        "cnn_gru",
        input_shape=(X_train.shape[1], 1),
        num_classes=num_classes,
        model_config=config["model"],
        training_config=config["training"],
    )

    model_path = os.path.join(OUT_DIR, "centralized_cnn_gru_v2.h5")
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=max_epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    train_time_sec = time.perf_counter() - t0

    hist_df = pd.DataFrame(history.history)
    hist_df.index.name = "epoch"
    hist_df.to_csv(os.path.join(OUT_DIR, "centralized_history_v2.csv"))

    probs = model.predict(X_test, batch_size=2048, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_test_int, y_pred))
    macro_f1 = float(f1_score(y_test_int, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test_int, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test_int, y_pred, labels=list(range(num_classes)))

    normal_idx = class_names.index("Normal")
    tn = int(cm[normal_idx, normal_idx])
    fp = int(cm[normal_idx, :].sum() - tn)
    fn = int(cm[:, normal_idx].sum() - tn)
    tp = int(cm.sum() - tn - fp - fn)
    far = fp / (fp + tn) if (fp + tn) else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0

    report_dict = classification_report(
        y_test_int, y_pred, target_names=class_names, digits=4, output_dict=True, zero_division=0
    )
    report_txt = classification_report(
        y_test_int, y_pred, target_names=class_names, digits=4, zero_division=0
    )

    np.savetxt(
        os.path.join(OUT_DIR, "centralized_confusion_matrix.csv"),
        cm,
        fmt="%d",
        delimiter=",",
    )
    with open(os.path.join(OUT_DIR, "centralized_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)

    metrics = {
        "model": "centralized_cnn_gru_v2",
        "num_features": int(X_train.shape[1]),
        "num_train_rows": int(X_train.shape[0]),
        "num_val_rows": int(X_val.shape[0]),
        "num_test_rows": int(X_test.shape[0]),
        "seed": seed,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "epochs_completed": int(len(hist_df)),
        "train_time_sec": round(train_time_sec, 2),
        "model_path": model_path,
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
    with open(os.path.join(OUT_DIR, "centralized_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\nDONE in {train_time_sec:.2f}s | epochs={len(hist_df)} | "
        f"acc={acc:.4f} | macro_f1={macro_f1:.4f} | FAR={far:.6f} | TPR={tpr:.6f} | FNR={fnr:.6f}"
    )
    print("Per-class recall:")
    for c in class_names:
        print(f"  {c:22s}: {report_dict[c]['recall']:.4f}")


if __name__ == "__main__":
    main()
