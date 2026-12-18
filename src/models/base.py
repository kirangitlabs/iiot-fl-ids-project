"""Common model interface for the five-model comparison.

Every model in the SecureNet-IIoT comparison sits behind the same calls:
``fit``, ``predict``, ``predict_proba`` and ``save``. Sequence models
(1D-CNN, LSTM, CNN-GRU) receive tensors shaped ``(n, features, 1)`` as
``prepare_model_ready_data`` produces them; flat models (MLP, XGBoost)
flatten internally. Callers always pass the same tensor shape.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class ModelAdapter(ABC):
    """Uniform fit / predict / predict_proba / save interface."""

    name: str = ""

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        class_weight: dict = None,
    ) -> pd.DataFrame:
        """Train the model and return the per-epoch history DataFrame."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities, shape ``(n, num_classes)``."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return integer class predictions, shape ``(n,)``."""
        return np.argmax(self.predict_proba(X), axis=1)

    @abstractmethod
    def save(self, path: str) -> str:
        """Save the trained model to ``path`` and return the written path."""

    @property
    def training_time_seconds(self) -> float:
        """Wall-clock seconds spent inside the fit call."""
        return getattr(self, "_training_time_seconds", 0.0)

    def hyperparameters(self) -> dict:
        """Hyperparameters recorded in each run's ``config.json``."""
        return {}

    @property
    def model_file(self) -> str:
        """Filename suffix used by this model family."""
        return "model.bin"
