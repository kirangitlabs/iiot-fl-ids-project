"""Step 3 federated ablation study on a 10% stratified subset + full validation set.

Matches the training-step budget of 10 full-data FedAvg rounds:
  - 10% stratified subset: 124,508 train rows (~31,127 per client, ~243 batches/epoch)
  - 4 IID clients, sequential, freshly compiled model & optimizer per client per round
  - 10 rounds x 10 local epochs/round => exact 10x step match to full data (97,280 client steps)
  - Evaluated strictly on the full validation set (311,272 rows) — NO test data touched.

Runs one change at a time in order:
  1. baseline         : balanced class weights, lr=1e-3, no server momentum
  2. sqrt_cw_cap10    : sqrt(balanced class weights) capped at 10.0
  3. lr_3e3           : lr=3e-3
  4. server_momentum  : server momentum (beta=0.9) on global weight delta
"""

import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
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
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "step3_ablation")

NUM_CLIENTS = 4
NUM_ROUNDS = 10
LOCAL_EPOCHS = 10
SUBSET_FRACTION = 0.10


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


def _run_config(
    name: str,
    X_train_all: np.ndarray,
    y_train_all: np.ndarray,
    X_val: np.ndarray,
    y_val_int: np.ndarray,
    client_shards: list[np.ndarray],
    client_counts: list[int],
    config: dict,
    num_classes: int,
    batch_size: int,
    seed: int,
    class_weights: dict,
    learning_rate: float,
    server_momentum_beta: float = 0.0,
) -> dict:
    print(f"\n==================== [{name}] ====================")
    print(
        f"lr={learning_rate} | server_momentum_beta={server_momentum_beta} | "
        f"cw_min={min(class_weights.values()):.4f} | cw_max={max(class_weights.values()):.4f}"
    )
    set_global_seed(seed)

    train_cfg = dict(config["training"])
    train_cfg["learning_rate"] = learning_rate

    global_model = build_model(
        "cnn_gru",
        input_shape=(X_train_all.shape[1], 1),
        num_classes=num_classes,
        model_config=config["model"],
        training_config=train_cfg,
    )
    global_weights = global_model.get_weights()
    velocity = [np.zeros_like(w, dtype=np.float64) for w in global_weights]

    history_rows = []
    best_macro_f1 = -1.0
    best_val_acc = 0.0
    best_round = 0
    t_total = time.perf_counter()

    for rnd in range(1, NUM_ROUNDS + 1):
        t_rnd = time.perf_counter()
        client_weights = []
        client_losses = []
        client_accs = []

        for shard in client_shards:
            client_model = build_model(
                "cnn_gru",
                input_shape=(X_train_all.shape[1], 1),
                num_classes=num_classes,
                model_config=config["model"],
                training_config=train_cfg,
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

        avg_weights = _fedavg(client_weights, client_counts)
        if server_momentum_beta > 0.0:
            new_weights = []
            for i, (gw, aw) in enumerate(zip(global_weights, avg_weights)):
                delta = aw.astype(np.float64) - gw.astype(np.float64)
                velocity[i] = server_momentum_beta * velocity[i] + delta
                new_weights.append((gw.astype(np.float64) + velocity[i]).astype(gw.dtype))
            global_weights = new_weights
        else:
            global_weights = avg_weights

        global_model = build_model(
            "cnn_gru",
            input_shape=(X_train_all.shape[1], 1),
            num_classes=num_classes,
            model_config=config["model"],
            training_config=train_cfg,
        )
        global_model.set_weights(global_weights)

        val_probs = global_model.predict(X_val, batch_size=2048, verbose=0)
        val_pred = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(y_val_int, val_pred))
        val_macro_f1 = float(f1_score(y_val_int, val_pred, average="macro", zero_division=0))

        rnd_time = time.perf_counter() - t_rnd
        mean_client_loss = float(np.average(client_losses, weights=client_counts))
        mean_client_acc = float(np.average(client_accs, weights=client_counts))

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_val_acc = val_acc
            best_round = rnd

        print(
            f"[{name}] Round {rnd:2d}/{NUM_ROUNDS} | time={rnd_time:.1f}s | "
            f"client_loss={mean_client_loss:.4f} | client_acc={mean_client_acc:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f}"
        )
        history_rows.append(
            {
                "config": name,
                "round": rnd,
                "client_loss": mean_client_loss,
                "client_accuracy": mean_client_acc,
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "round_time_sec": round(rnd_time, 2),
            }
        )

    total_time = time.perf_counter() - t_total
    pd.DataFrame(history_rows).to_csv(os.path.join(OUT_DIR, f"{name}_history.csv"), index=False)

    res = {
        "config": name,
        "learning_rate": learning_rate,
        "server_momentum_beta": server_momentum_beta,
        "cw_min": round(float(min(class_weights.values())), 4),
        "cw_max": round(float(max(class_weights.values())), 4),
        "total_time_sec": round(total_time, 2),
        "final_val_accuracy": round(history_rows[-1]["val_accuracy"], 6),
        "final_val_macro_f1": round(history_rows[-1]["val_macro_f1"], 6),
        "best_round": best_round,
        "best_val_accuracy": round(best_val_acc, 6),
        "best_val_macro_f1": round(best_macro_f1, 6),
    }
    print(
        f"[{name}] DONE in {total_time:.1f}s | "
        f"final val_acc={res['final_val_accuracy']:.4f}, val_macro_f1={res['final_val_macro_f1']:.4f} | "
        f"best round={best_round} val_acc={best_val_acc:.4f}, val_macro_f1={best_macro_f1:.4f}"
    )
    del global_model
    tf.keras.backend.clear_session()
    gc.collect()
    return res


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    seed = int(config.get("project", {}).get("seed", 42))
    base_lr = float(config["training"]["learning_rate"])
    batch_size = int(config["training"]["batch_size"])

    print("Loading 66-feature v2 dataset (train + validation ONLY; NO test data)...")
    df = pd.read_parquet(PARQUET_PATH)
    feature_names = list(_load_pickle("feature_names.pkl"))
    train_idx = np.asarray(_load_pickle("train_final_indices.pkl"))
    val_idx = np.asarray(_load_pickle("validation_indices.pkl"))
    label_encoder = _load_pickle("label_encoder.pkl")
    num_classes = len(label_encoder.classes_)

    y_train_full = label_encoder.transform(df.iloc[train_idx]["label"].to_numpy())
    sss = StratifiedShuffleSplit(n_splits=1, train_size=SUBSET_FRACTION, random_state=seed)
    sub_pos, _ = next(sss.split(np.zeros(len(y_train_full)), y_train_full))
    sub_idx = train_idx[sub_pos]

    X_train_sub = np.expand_dims(df.iloc[sub_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_train_sub = label_encoder.transform(df.iloc[sub_idx]["label"].to_numpy())

    X_val = np.expand_dims(df.iloc[val_idx][feature_names].to_numpy(dtype=np.float32), axis=-1)
    y_val_int = label_encoder.transform(df.iloc[val_idx]["label"].to_numpy())

    balanced_cw = compute_balanced_class_weights(y_train_sub, num_classes)
    sqrt_cw_cap10 = {k: float(min(np.sqrt(v), 10.0)) for k, v in balanced_cw.items()}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_train_sub))
    client_shards = np.array_split(perm, NUM_CLIENTS)
    client_counts = [int(len(s)) for s in client_shards]

    print(
        f"Subset shape={X_train_sub.shape} | Full val shape={X_val.shape} | "
        f"client_counts={client_counts} | rounds={NUM_ROUNDS} | local_epochs={LOCAL_EPOCHS}"
    )

    configs = [
        ("baseline", balanced_cw, base_lr, 0.0),
        ("sqrt_cw_cap10", sqrt_cw_cap10, base_lr, 0.0),
        ("lr_3e3", balanced_cw, 3e-3, 0.0),
        ("server_momentum", balanced_cw, base_lr, 0.9),
    ]

    summary = []
    for name, cw, lr, beta in configs:
        res = _run_config(
            name=name,
            X_train_all=X_train_sub,
            y_train_all=y_train_sub,
            X_val=X_val,
            y_val_int=y_val_int,
            client_shards=client_shards,
            client_counts=client_counts,
            config=config,
            num_classes=num_classes,
            batch_size=batch_size,
            seed=seed,
            class_weights=cw,
            learning_rate=lr,
            server_momentum_beta=beta,
        )
        summary.append(res)
        with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\nALL STEP 3 ABLATIONS DONE.")


if __name__ == "__main__":
    main()
