"""Run one model of the SecureNet-IIoT comparison and write a run folder.

Usage (on Colab GPU for real training; laptop for smoke checks):
    python experiments/run_experiment.py --model mlp --seed 42
    python experiments/run_experiment.py --model cnn1d --seed 42
    python experiments/run_experiment.py --model lstm --seed 42
    python experiments/run_experiment.py --model xgboost --seed 42
    python experiments/run_experiment.py --model cnn_gru --seed 42
    python experiments/run_experiment.py --model cnn_gru_federated --seed 42

Each run reads the frozen split and class weights (run
``experiments/freeze_data.py`` once first) and writes ``config.json``,
``history.csv``, ``predictions.csv``, ``metrics.json`` and the saved model to
``outputs/runs/<model>_seed<seed>_<timestamp>/``.
"""

import argparse
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config_loader import load_config
from src.utils.seed import set_global_seed
from src.utils.logger import get_logger
from src.utils.dataio import read_processed
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.preprocessing.freeze_split import load_frozen_split, load_class_weights
from src.models.registry import (
    CENTRALIZED_TRAINABLE,
    RESULT_NAMES,
    build_adapter,
)
from src.evaluation.run_format import make_run_id, save_run_artifacts


def _load_pickle(path: str):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def run_centralized(result_name: str, seed: int, config: dict, logger):
    """Train one centralized model and write its run folder."""
    artifacts_dir = config["paths"]["artifacts_dir"]
    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )

    train_indices, val_indices, test_indices = load_frozen_split(config)
    class_weight = load_class_weights(config)
    feature_columns = _load_pickle(
        os.path.join(artifacts_dir, "feature_names.pkl")
    )
    label_encoder = _load_pickle(
        os.path.join(artifacts_dir, "label_encoder.pkl")
    )
    with open(
        os.path.join(artifacts_dir, "class_mapping.json"), "r", encoding="utf-8"
    ) as handle:
        class_mapping = json.load(handle)

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]
    num_features = len(feature_columns)
    logger.info(
        "Model=%s seed=%d | train=%d val=%d test=%d | features=%d classes=%d",
        result_name,
        seed,
        len(train_indices),
        len(val_indices),
        len(test_indices),
        num_features,
        num_classes,
    )

    # Only the feature columns and the label are needed from the processed file.
    df = read_processed(
        processed_path, columns=list(feature_columns) + ["label"]
    )
    X_train, y_train_onehot = prepare_model_ready_data(
        df, train_indices, feature_columns, label_encoder, num_classes
    )
    X_val, y_val_onehot = prepare_model_ready_data(
        df, val_indices, feature_columns, label_encoder, num_classes
    )
    X_test, y_test_onehot = prepare_model_ready_data(
        df, test_indices, feature_columns, label_encoder, num_classes
    )
    del df

    y_train = y_train_onehot.argmax(axis=1)
    y_val = y_val_onehot.argmax(axis=1)
    y_test = y_test_onehot.argmax(axis=1)

    adapter = build_adapter(result_name, num_features, num_classes, config, seed)
    logger.info("Training %s ...", result_name)
    history_df = adapter.fit(
        X_train, y_train, X_val, y_val, class_weight=class_weight
    )
    logger.info(
        "Training finished in %.2fs (%d epochs)",
        adapter.training_time_seconds,
        len(history_df),
    )

    probabilities = adapter.predict_proba(X_test)
    y_pred = probabilities.argmax(axis=1)

    run_dir = os.path.join(
        config["experiment"]["runs_dir"], make_run_id(result_name, seed)
    )
    extra = {
        "num_features": num_features,
        "train_rows": int(len(train_indices)),
        "val_rows": int(len(val_indices)),
        "test_rows": int(len(test_indices)),
    }
    hyperparameters = getattr(adapter, "hyperparameters_override", None)
    if hyperparameters is None:
        hyperparameters = adapter.hyperparameters()
    metrics = save_run_artifacts(
        result_name=result_name,
        seed=seed,
        run_dir=run_dir,
        config=config,
        history_df=history_df,
        y_true=y_test,
        y_pred=y_pred,
        probabilities=probabilities,
        class_names=class_names,
        training_time_seconds=adapter.training_time_seconds,
        save_model_fn=adapter.save,
        model_file=adapter.model_file,
        hyperparameters=hyperparameters,
        extra=extra,
    )
    logger.info(
        "Run saved to %s — accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f",
        run_dir,
        metrics["accuracy"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
    )
    return run_dir


def main() -> None:
    """Parse arguments, seed, and run the requested model."""
    parser = argparse.ArgumentParser(
        description="Run one model of the SecureNet-IIoT comparison."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=RESULT_NAMES,
        help="Which result to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run seed (default: config seed, 42).",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Config run profile (FULL_EXPERIMENT or LAPTOP_MODE).",
    )
    args = parser.parse_args()

    config = load_config("configs/config.yaml", mode=args.mode)
    seed = int(args.seed if args.seed is not None else config["seed"])
    set_global_seed(seed)

    logger = get_logger("experiment", config["paths"]["logs_dir"])
    started = time.time()
    logger.info(
        "run_experiment.py started — model=%s seed=%d", args.model, seed
    )

    try:
        if args.model == "cnn_gru_federated":
            from src.federated.comparison_run import run_federated_experiment

            run_dir = os.path.join(
                config["experiment"]["runs_dir"],
                make_run_id(args.model, seed),
            )
            run_federated_experiment(config, seed, run_dir, logger)
        elif args.model in CENTRALIZED_TRAINABLE:
            run_centralized(args.model, seed, config, logger)
        else:
            raise ValueError(f"Unknown model '{args.model}'.")
    except Exception:
        logger.error("run_experiment.py failed — full traceback:", exc_info=True)
        raise

    logger.info(
        "run_experiment.py complete — %.2f seconds", time.time() - started
    )


if __name__ == "__main__":
    main()
