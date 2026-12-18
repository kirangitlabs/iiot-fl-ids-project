"""Model registry for the SecureNet-IIoT five-model comparison.

Maps a result name to its display name, training family and adapter. TensorFlow
and XGBoost are imported lazily inside the builder / loader functions so the
comparison scripts and tests can import this module without the full stack.
"""

import os

RESULT_NAMES = [
    "cnn_gru_federated",
    "cnn_gru",
    "mlp",
    "cnn1d",
    "lstm",
    "xgboost",
]

DISPLAY_NAMES = {
    "cnn_gru_federated": "CNN-GRU federated",
    "cnn_gru": "CNN-GRU centralized",
    "mlp": "MLP",
    "cnn1d": "1D-CNN",
    "lstm": "LSTM",
    "xgboost": "XGBoost",
}

TRAINING_MODE = {
    "cnn_gru_federated": "federated",
    "cnn_gru": "centralized",
    "mlp": "centralized",
    "cnn1d": "centralized",
    "lstm": "centralized",
    "xgboost": "centralized",
}

# Whether the model reads tensors as a sequence (n, features, 1).
REQUIRES_SEQUENCE = {
    "cnn_gru_federated": True,
    "cnn_gru": True,
    "mlp": False,
    "cnn1d": True,
    "lstm": True,
    "xgboost": False,
}

CENTRALIZED_TRAINABLE = ["cnn_gru", "mlp", "cnn1d", "lstm", "xgboost"]


def build_adapter(result_name: str, num_features: int, num_classes: int,
                  config: dict, seed: int):
    """Construct and compile one trainable centralized model adapter.

    Args:
        result_name: One of ``mlp``, ``cnn1d``, ``lstm``, ``xgboost``,
            ``cnn_gru``.
        num_features: Feature count.
        num_classes: Number of classes, derived from ``len(class_mapping)``.
        config: Fully loaded project config.
        seed: Run seed.

    Returns:
        A ``ModelAdapter`` ready for ``fit``.
    """
    experiment = config["experiment"]
    max_epochs = int(experiment["max_epochs"])
    patience = int(experiment["early_stopping_patience"])
    batch_size = int(experiment["batch_size"])
    models_config = experiment["models"]

    if result_name == "xgboost":
        from src.models.xgboost_model import XGBoostAdapter

        return XGBoostAdapter(
            num_classes=num_classes,
            model_config=models_config["xgboost"],
            seed=seed,
            num_features=num_features,
        )

    from src.models.keras_adapter import KerasModelAdapter

    if result_name == "mlp":
        from src.models.mlp import build_mlp

        model = build_mlp(num_features, num_classes, models_config["mlp"])
        requires_sequence = False
        hyperparameters = dict(models_config["mlp"])
    elif result_name == "cnn1d":
        from src.models.cnn1d import build_cnn1d

        model = build_cnn1d(num_features, num_classes, models_config["cnn1d"])
        requires_sequence = True
        hyperparameters = dict(models_config["cnn1d"])
    elif result_name == "lstm":
        from src.models.lstm import build_lstm

        model = build_lstm(num_features, num_classes, models_config["lstm"])
        requires_sequence = True
        hyperparameters = dict(models_config["lstm"])
    elif result_name == "cnn_gru":
        from src.models.cnn_gru import build_cnn_gru

        model = build_cnn_gru(
            input_shape=(num_features, 1),
            num_classes=num_classes,
            model_config=config["model"],
            training_config=config["training"],
        )
        requires_sequence = True
        hyperparameters = {
            "model": dict(config["model"]),
            "learning_rate": config["training"]["learning_rate"],
        }
    else:
        raise ValueError(f"Unknown trainable model '{result_name}'.")

    adapter = KerasModelAdapter(
        name=result_name,
        model=model,
        num_classes=num_classes,
        requires_sequence=requires_sequence,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        seed=seed,
    )
    if result_name == "cnn_gru":
        adapter._training_time_seconds = 0.0

    adapter.hyperparameters_override = hyperparameters
    return adapter


def wrap_keras_model(result_name: str, model, num_classes: int):
    """Wrap an already-loaded Keras model as a read-only predictor."""
    from src.models.keras_adapter import KerasPredictor

    return KerasPredictor(model, REQUIRES_SEQUENCE[result_name])


def load_predictor(result_name: str, model_path: str, num_classes: int):
    """Load a saved model from a run folder as a read-only predictor.

    Args:
        result_name: Result name (``cnn_gru_federated``, ``cnn_gru``, ``mlp``,
            ``cnn1d``, ``lstm``, ``xgboost``).
        model_path: Path to the saved model file.
        num_classes: Number of classes from ``class_mapping.json``.

    Returns:
        Predictor with ``predict_proba(X)`` and ``predict(X)``.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    if result_name == "xgboost":
        from src.models.xgboost_model import XGBoostPredictor

        return XGBoostPredictor.load(model_path, num_classes)

    import tensorflow

    model = tensorflow.keras.models.load_model(model_path, compile=False)
    return wrap_keras_model(result_name, model, num_classes)
