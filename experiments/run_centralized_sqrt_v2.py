"""Retrain centralized CNN-GRU v2 on the 66-feature dataset with capped sqrt class weights.

Settings:
  - Shared ``compute_capped_sqrt_class_weights(..., cap=10.0)``
  - Same data (``data/processed_v2/edge_iiotset_processed_66f.parquet``),
    artifacts (``outputs/artifacts_v2/``), model (``cnn_gru``), seed, and
    batch size as ``run_centralized_v2.py``
  - 20 epochs, NO early stopping so all 20 epochs match federated
  - Evaluates validation macro F1 after every epoch, saves best weights by
    validation macro F1, then evaluates on test data ONCE.
  - Saves under ``outputs/results_v2/centralized_sqrt/`` without touching
    any existing results.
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
from tensorflow.keras.utils import to_categorical

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models.architectures import build_model
from src.utils.config_loader import load_config
from src.utils.seed import set_global_seed
from src.utils.splits import compute_capped_sqrt_class_weights

PARQUET_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
)
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "centralized_sqrt")

EPOCHS = 20
CLASS_WEIGHT_CAP = 10.0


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
    batch_size = int(config["training"]["batch_size"])

    assert len(feature_names) == 66, f"Expected 66 features, got {len(feature_names)}"

    X_train = np.expand_dims(df.iloc[train_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_train_int = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())
    y_train = to_categorical(y_train_int, num_classes=num_classes)

    X_val = np.expand_dims(df.iloc[val_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_val_int = label_encoder.transform(df.iloc[val_idx]["label"].to_numpy())

    X_test = np.expand_dims(df.iloc[test_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_test_int = label_encoder.transform(df.iloc[test_idx]["label"].to_numpy())

    class_weights = compute_capped_sqrt_class_weights(
        y_train_int, num_classes=num_classes, cap=CLASS_WEIGHT_CAP
    )

    print(
        f"Centralized CNN-GRU sqrt(cap={CLASS_WEIGHT_CAP}) v2: "
        f"X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}, "
        f"classes={num_classes}, batch_size={batch_size}, epochs={EPOCHS}, seed={seed}, "
        f"cw_min={min(class_weights.values()):.4f}, cw_max={max(class_weights.values()):.4f}"
    )

    model = build_model(
        "cnn_gru",
        input_shape=(X_train.shape[1], 1),
        num_classes=num_classes,
        model_config=config["model"],
        training_config=config["training"],
    )

    best_model_path = os.path.join(OUT_DIR, "centralized_cnn_gru_sqrt_best_v2.h5")
    best_epoch = 0
    best_val_macro_f1 = -1.0
    best_val_acc = 0.0
    best_weights = None
    history_rows = []
    t_total = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        hist = model.fit(
            X_train,
            y_train,
            epochs=1,
            batch_size=batch_size,
            class_weight=class_weights,
            verbose=0,
        )
        train_loss = float(hist.history["loss"][-1])
        train_acc = float(hist.history["accuracy"][-1])

        val_probs = model.predict(X_val, batch_size=2048, verbose=0)
        val_pred = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(y_val_int, val_pred))
        val_macro_f1 = float(f1_score(y_val_int, val_pred, average="macro", zero_division=0))

        ep_time = time.perf_counter() - t_ep
        is_best = val_macro_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_macro_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_weights = [w.copy() for w in model.get_weights()]
            model.save(best_model_path)

        print(
            f"Epoch {epoch:2d}/{EPOCHS} | time={ep_time:.1f}s | "
            f"loss={train_loss:.4f} | acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f}"
            f"{' | BEST' if is_best else ''}"
        )
        history_rows.append(
            {
                "epoch": epoch,
                "loss": train_loss,
                "accuracy": train_acc,
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "epoch_time_sec": round(ep_time, 2),
                "is_best": is_best,
            }
        )
        pd.DataFrame(history_rows).to_csv(os.path.join(OUT_DIR, "centralized_history.csv"), index=False)

    total_time = time.perf_counter() - t_total

    # Restore best epoch by validation macro F1 and evaluate on test data ONCE.
    model.set_weights(best_weights)
    print(
        f"\nEvaluating BEST epoch ({best_epoch}, val_acc={best_val_acc:.4f}, "
        f"val_macro_f1={best_val_macro_f1:.4f}) on test data ONCE..."
    )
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

    np.savetxt(os.path.join(OUT_DIR, "centralized_confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(OUT_DIR, "centralized_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)

    metrics = {
        "model": "centralized_cnn_gru_sqrt_cap10_v2",
        "num_features": int(X_train.shape[1]),
        "num_train_rows": int(X_train.shape[0]),
        "num_val_rows": int(X_val.shape[0]),
        "num_test_rows": int(X_test.shape[0]),
        "class_weight_scheme": f"sqrt_balanced_cap_{CLASS_WEIGHT_CAP}",
        "cw_min": round(float(min(class_weights.values())), 4),
        "cw_max": round(float(max(class_weights.values())), 4),
        "seed": seed,
        "batch_size": batch_size,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 6),
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "total_time_sec": round(total_time, 2),
        "model_path": best_model_path,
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
        f"\nDONE in {total_time:.2f}s | best_epoch={best_epoch} | "
        f"test acc={acc:.4f} | macro_f1={macro_f1:.4f} | "
        f"FAR={far:.6f} | TPR={tpr:.6f} | FNR={fnr:.6f}"
    )
    print("Per-class recall:")
    for c in class_names:
        print(f"  {c:22s}: {report_dict[c]['recall']:.4f}")


if __name__ == "__main__":
    main()
