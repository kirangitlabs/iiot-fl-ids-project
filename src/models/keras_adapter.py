"""Keras adapter: early stopping on validation macro-F1 for one training loop.

Used by MLP, 1D-CNN, LSTM and CNN-GRU so every centralized deep model trains
under the same budget: same epoch cap, same patience, same early-stopping
monitor (validation macro-F1), same balanced class weights.
"""

import time

import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import f1_score

from src.models.base import ModelAdapter


class MacroF1Callback(Callback):
    """Compute validation macro-F1 at each epoch and add it to ``logs``."""

    def __init__(self, X_val, y_val, batch_size=1024):
        super().__init__()
        self.X_val = X_val
        self.y_val = np.asarray(y_val)
        self.batch_size = batch_size

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        probabilities = []
        for start in range(0, len(self.X_val), self.batch_size):
            batch = self.X_val[start:start + self.batch_size]
            probabilities.append(
                np.asarray(self.model(batch, training=False))
            )
        probs = np.concatenate(probabilities, axis=0)
        y_pred = np.argmax(probs, axis=1)
        logs["val_f1_macro"] = float(
            f1_score(self.y_val, y_pred, average="macro", zero_division=0)
        )


class KerasModelAdapter(ModelAdapter):
    """Wrap a compiled Keras model behind the common adapter interface."""

    def __init__(
        self,
        name,
        model,
        num_classes,
        requires_sequence,
        max_epochs,
        patience,
        batch_size,
        seed,
    ):
        self.name = name
        self.model = model
        self.num_classes = int(num_classes)
        self.requires_sequence = bool(requires_sequence)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._training_time_seconds = 0.0

    def _shape(self, X):
        X = np.asarray(X, dtype=np.float32)
        if not self.requires_sequence and X.ndim == 3:
            X = X.reshape(len(X), -1)
        return X

    def fit(self, X_train, y_train, X_val, y_val, class_weight=None):
        X_train = self._shape(X_train)
        X_val = self._shape(X_val)
        y_train_onehot = to_categorical(
            np.asarray(y_train), num_classes=self.num_classes
        ).astype(np.float32)
        y_val_onehot = to_categorical(
            np.asarray(y_val), num_classes=self.num_classes
        ).astype(np.float32)

        f1_callback = MacroF1Callback(X_val, y_val, batch_size=1024)
        early_stopping = EarlyStopping(
            monitor="val_f1_macro",
            mode="max",
            patience=self.patience,
            restore_best_weights=True,
        )

        started = time.time()
        history = self.model.fit(
            X_train,
            y_train_onehot,
            validation_data=(X_val, y_val_onehot),
            epochs=self.max_epochs,
            batch_size=self.batch_size,
            class_weight=class_weight,
            callbacks=[f1_callback, early_stopping],
            verbose=2,
        )
        self._training_time_seconds = time.time() - started

        frame = pd.DataFrame(history.history)
        frame.insert(0, "epoch", range(1, len(frame) + 1))
        return frame

    def predict_proba(self, X):
        X = self._shape(X)
        chunks = []
        for start in range(0, len(X), 4096):
            chunks.append(
                np.asarray(
                    self.model(
                        X[start:start + 4096], training=False
                    )
                )
            )
        return np.concatenate(chunks, axis=0)

    def save(self, path):
        self.model.save(path)
        return path

    @property
    def model_file(self):
        return "model.h5"


class KerasPredictor:
    """Read-only predictor for a loaded Keras model (dashboard path)."""

    def __init__(self, model, requires_sequence):
        self.model = model
        self.requires_sequence = bool(requires_sequence)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        if not self.requires_sequence and X.ndim == 3:
            X = X.reshape(len(X), -1)
        return np.asarray(self.model(X, training=False))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
