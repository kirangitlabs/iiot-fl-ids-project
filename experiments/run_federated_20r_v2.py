"""Run sequential FedAvg (mu=0.0) on the leak-fixed 66-feature v2 dataset (20 rounds).

4 IID clients, 20 rounds, 1 local epoch per round, clients trained one at a
time (exact weighted FedAvg aggregation) with a freshly compiled model and
optimizer for each client in every round. Saves global model weights after
every round under ``outputs/results_v2/federated_20r/`` and does not touch any
existing results.
"""

import gc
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
import tensorflow as tf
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
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "federated_20r")
ROUNDS_DIR = os.path.join(OUT_DIR, "rounds")

NUM_CLIENTS = 4
NUM_ROUNDS = 20
LOCAL_EPOCHS = 1
PROXIMAL_MU = 0.0


def _load_pickle(filename: str):
    with open(os.path.join(ARTIFACTS_DIR, filename), "rb") as f:
        return pickle.load(f)


def _fedavg(weight_lists: list[list[np.ndarray]], counts: list[int]) -> list[np.ndarray]:
    total = float(sum(counts))
    avg = []
    for layer_weights in zip(*weight_lists):
        acc = np.zeros_like(layer_weights[0], dtype=np.float64)
        for w, n in zip(layer_weights, counts):
            acc += (n / total) * w
        avg.append(acc.astype(layer_weights[0].dtype))
    return avg


def main() -> None:
    os.makedirs(ROUNDS_DIR, exist_ok=True)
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

    X_train_all = np.expand_dims(df.iloc[train_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_train_all = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())

    X_val = np.expand_dims(df.iloc[val_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_val_int = label_encoder.transform(df.iloc[val_idx]["label"].to_numpy())
    y_val = to_categorical(y_val_int, num_classes=num_classes)

    X_test = np.expand_dims(df.iloc[test_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_test_int = label_encoder.transform(df.iloc[test_idx]["label"].to_numpy())

    class_weights = compute_balanced_class_weights(y_train_all, num_classes)

    # Deterministic IID partition into NUM_CLIENTS shards
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_train_all))
    client_shards = np.array_split(perm, NUM_CLIENTS)
    client_counts = [int(len(s)) for s in client_shards]

    print(
        f"FedAvg 20r v2: clients={NUM_CLIENTS} (IID, sequential, fresh model/optimizer per client), "
        f"rounds={NUM_ROUNDS}, local_epochs={LOCAL_EPOCHS}, proximal_mu={PROXIMAL_MU}, "
        f"features={X_train_all.shape[1]}, batch_size={batch_size}, seed={seed}"
    )
    print(f"Client shard sizes: {client_counts}")

    global_model = build_model(
        "cnn_gru",
        input_shape=(X_train_all.shape[1], 1),
        num_classes=num_classes,
        model_config=config["model"],
        training_config=config["training"],
    )
    global_weights = global_model.get_weights()

    history_rows = []
    t_total = time.perf_counter()

    for rnd in range(1, NUM_ROUNDS + 1):
        t_rnd = time.perf_counter()
        client_weights = []
        client_losses = []
        client_accs = []

        for cid, shard in enumerate(client_shards):
            # Freshly compiled model and optimizer for each client in every round
            client_model = build_model(
                "cnn_gru",
                input_shape=(X_train_all.shape[1], 1),
                num_classes=num_classes,
                model_config=config["model"],
                training_config=config["training"],
            )
            client_model.set_weights(global_weights)
            X_c = X_train_all[shard]
            y_c = to_categorical(y_train_all[shard], num_classes=num_classes)
            hist = client_model.fit(
                X_c,
                y_c,
                epochs=LOCAL_EPOCHS,
                batch_size=batch_size,
                class_weight=class_weights,
                verbose=0,
            )
            client_weights.append(client_model.get_weights())
            client_losses.append(float(hist.history["loss"][-1]))
            client_accs.append(float(hist.history["accuracy"][-1]))
            del client_model
            tf.keras.backend.clear_session()
            gc.collect()

        global_weights = _fedavg(client_weights, client_counts)
        global_model = build_model(
            "cnn_gru",
            input_shape=(X_train_all.shape[1], 1),
            num_classes=num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )
        global_model.set_weights(global_weights)

        # Save weights after every round
        round_model_path = os.path.join(ROUNDS_DIR, f"round_{rnd:02d}.h5")
        global_model.save(round_model_path)

        val_loss, val_acc = global_model.evaluate(X_val, y_val, batch_size=2048, verbose=0)
        rnd_time = time.perf_counter() - t_rnd
        mean_client_loss = float(np.average(client_losses, weights=client_counts))
        mean_client_acc = float(np.average(client_accs, weights=client_counts))

        print(
            f"Round {rnd:2d}/{NUM_ROUNDS} | time={rnd_time:.1f}s | "
            f"client_loss={mean_client_loss:.4f} | client_acc={mean_client_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | saved={round_model_path}"
        )
        history_rows.append(
            {
                "round": rnd,
                "client_loss": mean_client_loss,
                "client_accuracy": mean_client_acc,
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "round_time_sec": round(rnd_time, 2),
            }
        )
        pd.DataFrame(history_rows).to_csv(os.path.join(OUT_DIR, "federated_history.csv"), index=False)

    total_time = time.perf_counter() - t_total
    final_model_path = os.path.join(OUT_DIR, "federated_cnn_gru_v2.h5")
    global_model.save(final_model_path)

    probs = global_model.predict(X_test, batch_size=2048, verbose=0)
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

    np.savetxt(os.path.join(OUT_DIR, "federated_confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(OUT_DIR, "federated_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_txt)

    metrics = {
        "model": "federated_cnn_gru_fedavg_4c_20r_1e_v2",
        "num_features": int(X_train_all.shape[1]),
        "num_clients": NUM_CLIENTS,
        "partition": "IID",
        "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "proximal_mu": PROXIMAL_MU,
        "fresh_model_and_optimizer_per_client": True,
        "seed": seed,
        "batch_size": batch_size,
        "total_time_sec": round(total_time, 2),
        "model_path": final_model_path,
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
    with open(os.path.join(OUT_DIR, "federated_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\nDONE in {total_time:.2f}s | acc={acc:.4f} | macro_f1={macro_f1:.4f} | "
        f"FAR={far:.6f} | TPR={tpr:.6f} | FNR={fnr:.6f}"
    )
    print("Per-class recall:")
    for c in class_names:
        print(f"  {c:22s}: {report_dict[c]['recall']:.4f}")


if __name__ == "__main__":
    main()
