"""MLP baseline for the five-model comparison (centralized, flat input)."""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam


def build_mlp(num_features: int, num_classes: int, model_config: dict):
    """Build and compile the plain dense baseline.

    Args:
        num_features: Flat feature count.
        num_classes: Number of attack classes.
        model_config: ``config["experiment"]["models"]["mlp"]`` sub-dict.

    Returns:
        Compiled ``tensorflow.keras.Model``.
    """
    layers = [Input(shape=(num_features,))]
    hidden_units = list(model_config["hidden_units"])
    for index, units in enumerate(hidden_units):
        layers.append(Dense(units=int(units), activation="relu"))
        if index == 0:
            layers.append(Dropout(rate=float(model_config["dropout_rate"])))
    layers.append(Dense(num_classes, activation="softmax"))

    model = Sequential(layers)
    model.compile(
        optimizer=Adam(learning_rate=float(model_config["learning_rate"])),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
