"""LSTM baseline for the five-model comparison (centralized, sequence)."""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.optimizers import Adam


def build_lstm(num_features: int, num_classes: int, model_config: dict):
    """Build and compile the recurrent-only baseline.

    Args:
        num_features: Number of feature positions in the sequence.
        num_classes: Number of attack classes.
        model_config: ``config["experiment"]["models"]["lstm"]`` sub-dict.

    Returns:
        Compiled ``tensorflow.keras.Model``.
    """
    model = Sequential(
        [
            Input(shape=(num_features, 1)),
            LSTM(units=int(model_config["lstm_units"]),
                 return_sequences=False),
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
