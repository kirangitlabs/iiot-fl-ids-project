"""XGBoost baseline for the five-model comparison (centralized, flat input).

Uses the low-level ``xgboost.train`` API so early stopping can monitor
validation macro-F1 directly, the same criterion the deep models use.
Balanced class weights are passed as per-row sample weights.
"""

import time

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import f1_score

from src.models.base import ModelAdapter


def _macro_f1_metric(predicted, dmatrix):
    """XGBoost custom evaluation metric: macro-F1 on validation rows."""
    y_true = dmatrix.get_label().astype(int)
    predicted = np.asarray(predicted, dtype=np.float32)
    if predicted.ndim == 1:
        predicted = predicted.reshape(len(y_true), -1)
    y_pred = np.argmax(predicted, axis=1)
    return "macro_f1", float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )


class XGBoostAdapter(ModelAdapter):
    """XGBoost classifier behind the common adapter interface."""

    name = "xgboost"

    def __init__(self, num_classes, model_config, seed, num_features=0):
        self.num_classes = int(num_classes)
        self.model_config = dict(model_config)
        self.seed = int(seed)
        self.num_features = int(num_features)
        self.booster = None
        self.best_iteration = None
        self._training_time_seconds = 0.0

    def fit(self, X_train, y_train, X_val, y_val, class_weight=None):
        X_train = np.asarray(X_train, dtype=np.float32)
        X_val = np.asarray(X_val, dtype=np.float32)
        if X_train.ndim == 3:
            X_train = X_train.reshape(len(X_train), -1)
        if X_val.ndim == 3:
            X_val = X_val.reshape(len(X_val), -1)
        y_train = np.asarray(y_train, dtype=int)
        y_val = np.asarray(y_val, dtype=int)

        sample_weight = None
        if class_weight:
            sample_weight = np.array(
                [float(class_weight.get(int(label), 1.0)) for label in y_train],
                dtype=np.float32,
            )

        dtrain = xgboost.DMatrix(
            X_train, label=y_train, weight=sample_weight, nthread=-1
        )
        dval = xgboost.DMatrix(X_val, label=y_val, nthread=-1)

        cfg = self.model_config
        params = {
            "objective": "multi:softprob",
            "num_class": self.num_classes,
            "eval_metric": "mlogloss",
            "tree_method": str(cfg.get("tree_method", "hist")),
            "max_depth": int(cfg["max_depth"]),
            "eta": float(cfg["learning_rate"]),
            "subsample": float(cfg["subsample"]),
            "colsample_bytree": float(cfg["colsample_bytree"]),
            "seed": self.seed,
            "nthread": int(cfg.get("n_jobs", -1)),
        }

        evals_result = {}
        started = time.time()
        self.booster = xgboost.train(
            params,
            dtrain,
            num_boost_round=int(cfg["n_estimators"]),
            evals=[(dval, "validation")],
            custom_metric=_macro_f1_metric,
            maximize=True,
            early_stopping_rounds=int(cfg["early_stopping_rounds"]),
            evals_result=evals_result,
            verbose_eval=False,
        )
        self._training_time_seconds = time.time() - started
        self.best_iteration = getattr(self.booster, "best_iteration", None)
        if self.best_iteration is None:
            self.best_iteration = int(cfg["n_estimators"]) - 1

        validation = evals_result.get("validation", {})
        val_loss = validation.get("mlogloss", [])
        val_f1 = validation.get("macro_f1", [])
        length = max(len(val_loss), len(val_f1))
        frame = pd.DataFrame(
            {
                "epoch": range(1, length + 1),
                "loss": [np.nan] * length,
                "accuracy": [np.nan] * length,
                "val_loss": list(val_loss) + [np.nan] * (length - len(val_loss)),
                "val_accuracy": [np.nan] * length,
                "val_f1_macro": list(val_f1) + [np.nan] * (length - len(val_f1)),
            }
        )
        return frame

    def predict_proba(self, X):
        if self.booster is None:
            raise RuntimeError("XGBoost model has not been fit yet.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 3:
            X = X.reshape(len(X), -1)
        dmatrix = xgboost.DMatrix(X, nthread=-1)
        iteration_range = (0, int(self.best_iteration) + 1)
        probabilities = self.booster.predict(
            dmatrix, iteration_range=iteration_range
        )
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(len(X), -1)
        if probabilities.shape[1] != self.num_classes:
            # Defensive: pad / trim to the full class count.
            fixed = np.zeros((len(X), self.num_classes), dtype=np.float64)
            width = min(self.num_classes, probabilities.shape[1])
            fixed[:, :width] = probabilities[:, :width]
            probabilities = fixed
        return probabilities

    def save(self, path):
        if self.booster is None:
            raise RuntimeError("XGBoost model has not been fit yet.")
        self.booster.set_attr(best_iteration=str(int(self.best_iteration)))
        self.booster.save_model(path)
        return path

    @property
    def model_file(self):
        return "model.json"

    def hyperparameters(self):
        return dict(self.model_config)


class XGBoostPredictor:
    """Read-only predictor for a saved XGBoost booster (dashboard path)."""

    def __init__(self, booster, num_classes):
        self.booster = booster
        self.num_classes = int(num_classes)
        best = booster.attr("best_iteration")
        self.best_iteration = int(best) if best is not None else None

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 3:
            X = X.reshape(len(X), -1)
        dmatrix = xgboost.DMatrix(X, nthread=-1)
        if self.best_iteration is not None:
            probabilities = self.booster.predict(
                dmatrix, iteration_range=(0, self.best_iteration + 1)
            )
        else:
            probabilities = self.booster.predict(dmatrix)
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(len(X), -1)
        if probabilities.shape[1] != self.num_classes:
            fixed = np.zeros((len(X), self.num_classes), dtype=np.float64)
            width = min(self.num_classes, probabilities.shape[1])
            fixed[:, :width] = probabilities[:, :width]
            probabilities = fixed
        return probabilities

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    @staticmethod
    def load(path, num_classes):
        booster = xgboost.Booster()
        booster.load_model(path)
        return XGBoostPredictor(booster, num_classes)
