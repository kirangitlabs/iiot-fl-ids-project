"""1D-CNN baseline for the five-model comparison (centralized, sequence)."""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    GlobalMaxPooling1D,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.optimizers import Adam


def build_cnn1d(num_features: int, num_classes: int, model_config: dict):
    """Build and compile the convolution-only baseline.

    Args:
        num_features: Number of feature positions in the sequence.
        num_classes: Number of attack classes.
        model_config: ``config["experiment"]["models"]["cnn1d"]`` sub-dict.

    Returns:
        Compiled ``tensorflow.keras.Model``.
    """
    model = Sequential(
        [
            Input(shape=(num_features, 1)),
            Conv1D(
                filters=int(model_config["conv_filters"]),
                kernel_size=int(model_config["conv_kernel_size"]),
                padding="same",
                activation="relu",
            ),
            MaxPooling1D(pool_size=int(model_config["pool_size"])),
            Conv1D(
                filters=int(model_config["conv_filters"]),
                kernel_size=int(model_config["conv_kernel_size"]),
                padding="same",
                activation="relu",
            ),
            GlobalMaxPooling1D(),
            Dropout(rate=float(model_config["dropout_rate"])),
            Dense(
                units=int(model_config["dense_units"]),
                activation="relu",
            ),
            Dense(units=num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=float(model_config["learning_rate"])),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
