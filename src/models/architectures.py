"""Shared model builder for the five compared architectures.

Phase 3 compares ANN, 1D-CNN, LSTM, CNN-LSTM and CNN-GRU centrally under
one config and one script; only the architecture differs. Every builder
here reads the same ``model`` and ``training`` config sub-dicts and the
same ``(num_features, 1)`` input shape, and every model ends with the
same head (Dropout, hidden Dense, softmax output Dense), so the encoder
is the only thing that changes:

  - ``ann``:      Flatten -> Dropout -> Dense -> Dense(out)
  - ``cnn1d``:    Conv1D -> MaxPool -> GlobalMaxPool -> Dropout -> Dense -> Dense(out)
  - ``lstm``:     LSTM -> Dropout -> Dense -> Dense(out)
  - ``cnn_lstm``: Conv1D -> MaxPool -> LSTM -> Dropout -> Dense -> Dense(out)
  - ``cnn_gru``:  the frozen production model, delegated unchanged to
    ``src.models.cnn_gru.build_cnn_gru``

At the production shape (88 features, 15 classes) with the production
config the parameter counts are: ANN 13,327; 1D-CNN 10,511; LSTM 27,151;
CNN-LSTM 43,535; CNN-GRU 35,471. ``tests/test_phase3_experiments.py``
asserts those counts.

``lstm_units`` falls back to ``gru_units`` when absent, so older
in-memory configs without the key keep working.
"""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalMaxPooling1D,
    LSTM,
    MaxPooling1D,
)
from tensorflow.keras.optimizers import Adam

from src.models.cnn_gru import build_cnn_gru

ARCHITECTURES = ("ann", "cnn1d", "lstm", "cnn_lstm", "cnn_gru")


def normalize_architecture(architecture):
    """Return the canonical architecture name or raise ValueError."""
    if architecture is None:
        return "cnn_gru"
    canonical = str(architecture).strip().lower().replace("-", "_")
    aliases = {"1dcnn": "cnn1d", "mlp": "ann"}
    canonical = aliases.get(canonical, canonical)
    if canonical not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{architecture}'. Valid architectures "
            f"are: {', '.join(ARCHITECTURES)}."
        )
    return canonical


def _compile(model, training_config):
    model.compile(
        optimizer=Adam(learning_rate=training_config["learning_rate"]),
        loss=training_config["loss"],
        metrics=["accuracy"],
    )
    return model


def _head(model_config, num_classes):
    return [
        Dropout(rate=model_config["dropout_rate"]),
        Dense(
            units=model_config["dense_units"],
            activation=model_config["dense_activation"],
        ),
        Dense(
            units=num_classes,
            activation=model_config["output_activation"],
        ),
    ]


def _conv_layers(model_config):
    return [
        Conv1D(
            filters=model_config["conv_filters"],
            kernel_size=model_config["conv_kernel_size"],
            padding=model_config["conv_padding"],
            activation=model_config["conv_activation"],
        ),
        MaxPooling1D(pool_size=model_config["pool_size"]),
    ]


def build_model(architecture, input_shape, num_classes, model_config, training_config):
    """Build and compile one of the five architectures.

    Args:
        architecture: One of :data:`ARCHITECTURES` (case-insensitive;
            ``1d-cnn``/``mlp`` aliases accepted).
        input_shape: ``(num_features, 1)``.
        num_classes: Output class count, derived by the caller as
            ``len(class_mapping)``.
        model_config: The ``config["model"]`` sub-dict.
        training_config: The ``config["training"]`` sub-dict.

    Returns:
        A compiled ``tensorflow.keras.Model``.

    Raises:
        ValueError: If ``num_classes < 2`` or the architecture is unknown.
    """
    canonical = normalize_architecture(architecture)
    if num_classes < 2:
        raise ValueError(
            f"num_classes must be >= 2 for multi-class classification, "
            f"got {num_classes}"
        )

    if canonical == "cnn_gru":
        return build_cnn_gru(
            input_shape=input_shape,
            num_classes=num_classes,
            model_config=model_config,
            training_config=training_config,
        )

    lstm_units = model_config.get(
        "lstm_units", model_config.get("gru_units", 64)
    )

    if canonical == "ann":
        # Flatten (no params) into the shared head: Dropout, hidden
        # Dense, softmax output Dense.
        layers = [Flatten(input_shape=input_shape)] + _head(
            model_config, num_classes
        )
        return _compile(Sequential(layers), training_config)

    if canonical == "cnn1d":
        layers = (
            [_Input(input_shape)]
            + _conv_layers(model_config)
            + [GlobalMaxPooling1D()]
            + _head(model_config, num_classes)
        )
        return _compile(Sequential(layers), training_config)

    if canonical == "lstm":
        layers = [
            LSTM(
                units=lstm_units,
                return_sequences=False,
                input_shape=input_shape,
            ),
        ] + _head(model_config, num_classes)
        return _compile(Sequential(layers), training_config)

    if canonical == "cnn_lstm":
        layers = (
            [_Input(input_shape)]
            + _conv_layers(model_config)
            + [
                LSTM(units=lstm_units, return_sequences=False),
            ]
            + _head(model_config, num_classes)
        )
        return _compile(Sequential(layers), training_config)

    raise ValueError(f"Unknown architecture '{architecture}'.")


def _Input(input_shape):
    from tensorflow.keras.layers import Input

    return Input(shape=input_shape)
