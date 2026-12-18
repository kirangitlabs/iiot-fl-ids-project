"""Federated CNN-GRU run in the common comparison format.

Implements the SecureNet-IIoT federated row: FedAvg on CNN-GRU with the
comparison configuration (2 clients, 5 rounds, 1 local epoch), logging each
round the global validation macro-F1 and loss, bytes sent, and the per-client
local validation score. The global model is scored on the central test set
once, after the last round, and all run artifacts are written to the run
folder in the same format as every centralized run.

Existing components are reused unchanged: ``FLClient`` / ``client_fn``,
``SavingFedAvg``, ``weighted_average_fit``, ``weighted_average_eval``,
``build_cnn_gru`` and ``prepare_model_ready_data``.
"""

import copy
import json
import logging
import os
import pickle
import time
from functools import partial

import numpy as np
import pandas as pd
from flwr.common import parameters_to_ndarrays
from sklearn.metrics import f1_score

from src.federated.client_app import client_fn
from src.federated.server_app import (
    SavingFedAvg,
    weighted_average_eval,
    weighted_average_fit,
)
from src.models.cnn_gru import build_cnn_gru
from src.models.registry import wrap_keras_model
from src.partitioning.partition_data import partition_iid
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.preprocessing.freeze_split import load_frozen_split
from src.utils.dataio import read_processed
from src.utils.seed import set_global_seed

_logger = logging.getLogger(__name__)


class ComparisonFedAvg(SavingFedAvg):
    """``SavingFedAvg`` that also records the bytes of each global update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.round_records = []

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        if aggregated_parameters is not None:
            try:
                total_bytes = sum(
                    int(array.size * array.itemsize)
                    for array in parameters_to_ndarrays(aggregated_parameters)
                )
            except Exception:  # pragma: no cover - defensive accounting only
                total_bytes = 0
            self.round_records.append(
                {"round": int(server_round), "bytes_sent": int(total_bytes)}
            )
        return aggregated_parameters, aggregated_metrics


def _effective_federated_config(config: dict, seed: int) -> dict:
    """Return a config copy with the comparison federated settings applied."""
    effective = copy.deepcopy(config)
    effective["seed"] = int(seed)
    federated_overrides = config["experiment"]["federated"]
    for key in ("num_clients", "num_rounds", "local_epochs", "client_val_split"):
        if key in federated_overrides:
            effective["federated"][key] = federated_overrides[key]
    return effective


def run_federated_experiment(
    config: dict,
    seed: int,
    run_dir: str,
    logger: logging.Logger = None,
) -> dict:
    """Train the federated CNN-GRU and write a standard run folder.

    Args:
        config: Fully loaded project config.
        seed: Run seed.
        run_dir: Destination run folder.
        logger: Optional logger.

    Returns:
        dict: The metrics dictionary written to ``metrics.json``.
    """
    log = logger or _logger
    from src.evaluation.run_format import save_run_artifacts

    effective = _effective_federated_config(config, seed)
    set_global_seed(seed)

    artifacts_dir = effective["paths"]["artifacts_dir"]
    processed_path = os.path.join(
        effective["paths"]["processed_data_dir"],
        effective["paths"]["processed_data_file"],
    )

    def _load_pickle(filename):
        with open(os.path.join(artifacts_dir, filename), "rb") as handle:
            return pickle.load(handle)

    train_fit_indices, val_indices, test_indices = load_frozen_split(effective)
    feature_columns = _load_pickle("feature_names.pkl")
    label_encoder = _load_pickle("label_encoder.pkl")
    with open(
        os.path.join(artifacts_dir, "class_mapping.json"), "r", encoding="utf-8"
    ) as handle:
        class_mapping = json.load(handle)
    with open(
        os.path.join(artifacts_dir, "class_weights.json"), "r", encoding="utf-8"
    ) as handle:
        class_weight = {
            int(k): float(v)
            for k, v in json.load(handle)["weights"].items()
        }

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]
    num_features = len(feature_columns)

    df = read_processed(processed_path, columns=list(feature_columns) + ["label"])

    # Client shards come from the frozen training rows only.
    num_clients = int(effective["federated"]["num_clients"])
    num_rounds = int(effective["federated"]["num_rounds"])
    client_shards = partition_iid(
        df.loc[train_fit_indices], num_clients, seed
    )
    log.info(
        "Federated comparison — clients=%d rounds=%d local_epochs=%d shards=%s",
        num_clients,
        num_rounds,
        effective["federated"]["local_epochs"],
        [len(shard) for shard in client_shards],
    )

    # Central validation split used by the server to score each round.
    X_val, y_val = prepare_model_ready_data(
        df, val_indices, feature_columns, label_encoder, num_classes
    )
    X_test, y_test = prepare_model_ready_data(
        df, test_indices, feature_columns, label_encoder, num_classes
    )
    del df

    client_runtime_config = copy.deepcopy(effective)
    client_runtime_config["runtime"] = {
        "feature_columns": feature_columns,
        "label_encoder": label_encoder,
        "num_classes": num_classes,
    }
    bound_client_fn = partial(
        client_fn,
        client_shards=client_shards,
        test_data=None,
        config=client_runtime_config,
    )

    eval_model = build_cnn_gru(
        input_shape=(num_features, 1),
        num_classes=num_classes,
        model_config=effective["model"],
        training_config=effective["training"],
    )

    def evaluate_fn(server_round, parameters_ndarrays, eval_config):
        eval_model.set_weights(parameters_ndarrays)
        probabilities = np.asarray(
            eval_model(X_val, training=False), dtype=np.float64
        )
        y_pred = np.argmax(probabilities, axis=1)
        y_true = np.argmax(y_val, axis=1)
        loss, accuracy = eval_model.evaluate(
            X_val, y_val, batch_size=1024, verbose=0
        )
        macro_f1 = float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        )
        log.info(
            "Round %d — global validation: loss=%.6f accuracy=%.6f macro_f1=%.6f",
            server_round,
            float(loss),
            float(accuracy),
            macro_f1,
        )
        return float(loss), {
            "accuracy": float(accuracy),
            "macro_f1": macro_f1,
        }

    strategy = ComparisonFedAvg(
        min_available_clients=num_clients,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        fit_metrics_aggregation_fn=weighted_average_fit,
        evaluate_metrics_aggregation_fn=weighted_average_eval,
        evaluate_fn=evaluate_fn,
    )

    import flwr

    started = time.time()
    history = flwr.simulation.start_simulation(
        client_fn=bound_client_fn,
        num_clients=num_clients,
        config=flwr.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
    training_time_seconds = time.time() - started

    if strategy.latest_parameters is None:
        raise RuntimeError(
            "Federated simulation produced no aggregated parameters."
        )

    aggregated = parameters_to_ndarrays(strategy.latest_parameters)
    global_model = build_cnn_gru(
        input_shape=(num_features, 1),
        num_classes=num_classes,
        model_config=effective["model"],
        training_config=effective["training"],
    )
    global_model.set_weights(aggregated)
    predictor = wrap_keras_model("cnn_gru_federated", global_model, num_classes)

    probabilities = predictor.predict_proba(X_test)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.argmax(y_test, axis=1)

    bytes_by_round = {
        record["round"]: record["bytes_sent"]
        for record in strategy.round_records
    }
    central_losses = dict(history.losses_centralized)
    central_metrics = history.metrics_centralized
    central_accuracy = dict(central_metrics.get("accuracy", []))
    central_f1 = dict(central_metrics.get("macro_f1", []))
    distributed_losses = dict(history.losses_distributed)
    distributed_accuracy = dict(history.metrics_distributed.get("accuracy", []))

    history_rows = []
    for server_round in sorted(central_losses):
        history_rows.append(
            {
                "epoch": server_round,
                "loss": np.nan,
                "accuracy": np.nan,
                "val_loss": central_losses.get(server_round),
                "val_accuracy": central_accuracy.get(server_round),
                "val_f1_macro": central_f1.get(server_round),
                "client_val_loss": distributed_losses.get(server_round),
                "client_val_accuracy": distributed_accuracy.get(server_round),
                "bytes_sent": bytes_by_round.get(server_round),
            }
        )
    history_df = pd.DataFrame(history_rows)

    metrics = save_run_artifacts(
        result_name="cnn_gru_federated",
        seed=seed,
        run_dir=run_dir,
        config=effective,
        history_df=history_df,
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probabilities,
        class_names=class_names,
        training_time_seconds=float(training_time_seconds),
        save_model_fn=lambda path: global_model.save(path),
        model_file="model.h5",
        hyperparameters={
            "model": dict(effective["model"]),
            "learning_rate": effective["training"]["learning_rate"],
            "batch_size": effective["training"]["batch_size"],
        },
        extra={
            "num_features": int(num_features),
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "local_epochs": int(effective["federated"]["local_epochs"]),
            "total_bytes_sent": int(sum(bytes_by_round.values())),
            "train_rows": int(
                sum(len(shard) for shard in client_shards)
            ),
            "val_rows": int(len(val_indices)),
            "test_rows": int(len(test_indices)),
        },
    )
    return metrics
