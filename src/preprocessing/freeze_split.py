"""Freeze the shared split and class weights for the five-model comparison.

SecureNet-IIoT design, "Freeze the data": one stratified train / validation /
test split and one set of balanced class weights are saved once, and every
model in the comparison reads them. The test split is the existing CNN-GRU
test split (``test_indices.pkl``); the validation split is carved out of the
existing training rows (``train_indices.pkl``) with a stratified holdout, so
the original artifacts stay valid and the new validation set never touches
the test set.

Artifacts written to ``config["paths"]["artifacts_dir"]``:
  - ``val_indices.pkl``          row indices of the shared validation split
  - ``train_fit_indices.pkl``    row indices actually used for training
                                 (train_indices minus val_indices)
  - ``class_weights.json``       balanced class weights from training labels
  - ``split_summary.json``       counts, seed, validation_size and class order
"""

import json
import logging
import os
import pickle

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.utils.dataio import read_processed

_FROZEN_FILES = {
    "train_fit_indices": "train_fit_indices.pkl",
    "val_indices": "val_indices.pkl",
    "test_indices": "test_indices.pkl",
    "class_weights": "class_weights.json",
}


def _load_pickle(path: str):
    """Load one pickled artifact, with a clear error when it is missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artifact not found: '{path}'. Run experiments/run_preprocessing.py "
            f"first."
        )
    with open(path, "rb") as handle:
        return pickle.load(handle)


def freeze_split(config: dict, logger: logging.Logger = None) -> dict:
    """Derive and persist the shared validation split and class weights.

    Purpose:
        Carve a stratified validation split out of the existing training
        indices (``train_indices.pkl``), keep the existing test split
        (``test_indices.pkl``) untouched, and compute balanced class weights
        from the remaining training labels only.

    Args:
        config: Fully loaded project config. Reads ``seed``,
            ``experiment.validation_size``, ``paths`` and the artifact names.
        logger: Optional logger.

    Returns:
        dict: Summary with ``train``, ``validation``, ``test`` counts and
            ``class_weights`` (class index as string -> weight).
    """
    log = logger or logging.getLogger(__name__)

    artifacts_dir = config["paths"]["artifacts_dir"]
    os.makedirs(artifacts_dir, exist_ok=True)

    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )
    train_indices = np.asarray(
        _load_pickle(os.path.join(artifacts_dir, "train_indices.pkl"))
    )
    test_indices = np.asarray(
        _load_pickle(os.path.join(artifacts_dir, "test_indices.pkl"))
    )
    label_encoder = _load_pickle(
        os.path.join(artifacts_dir, "label_encoder.pkl")
    )
    class_mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
    with open(class_mapping_path, "r", encoding="utf-8") as handle:
        class_mapping = json.load(handle)

    labels = read_processed(processed_path, columns=["label"])["label"]

    validation_size = float(config["experiment"]["validation_size"])
    if not 0.0 < validation_size < 1.0:
        raise ValueError(
            f"experiment.validation_size must be in (0, 1), got {validation_size}."
        )

    train_fit_indices, val_indices = train_test_split(
        train_indices,
        test_size=validation_size,
        random_state=int(config["seed"]),
        stratify=labels.loc[train_indices].values,
    )
    train_fit_indices = np.sort(np.asarray(train_fit_indices))
    val_indices = np.sort(np.asarray(val_indices))

    y_train_int = label_encoder.transform(labels.loc[train_fit_indices])
    present_classes = np.unique(y_train_int)
    balanced = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=y_train_int
    )
    class_weights = {
        str(int(cls)): float(weight)
        for cls, weight in zip(present_classes, balanced)
    }

    def _pkl(obj, filename):
        path = os.path.join(artifacts_dir, filename)
        with open(path, "wb") as handle:
            pickle.dump(obj, handle)
        log.info("  Saved %s (%d rows)", path, len(obj))

    _pkl(train_fit_indices, _FROZEN_FILES["train_fit_indices"])
    _pkl(val_indices, _FROZEN_FILES["val_indices"])

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]
    class_weights_path = os.path.join(
        artifacts_dir, _FROZEN_FILES["class_weights"]
    )
    with open(class_weights_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "class_names": class_names,
                "weights": {
                    str(i): class_weights.get(str(i), 0.0)
                    for i in range(num_classes)
                },
            },
            handle,
            indent=2,
        )
    log.info("  Saved %s", class_weights_path)

    summary = {
        "seed": int(config["seed"]),
        "validation_size": validation_size,
        "train_rows": int(len(train_fit_indices)),
        "validation_rows": int(len(val_indices)),
        "test_rows": int(len(test_indices)),
        "num_classes": num_classes,
        "class_names": class_names,
        "class_weights": class_weights,
    }
    summary_path = os.path.join(artifacts_dir, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    log.info("  Saved %s", summary_path)
    return summary


def load_frozen_split(config: dict) -> tuple:
    """Load the frozen ``(train, validation, test)`` index arrays.

    Raises:
        FileNotFoundError: If ``experiments/freeze_data.py`` has not run yet.
    """
    artifacts_dir = config["paths"]["artifacts_dir"]
    required = ("train_fit_indices.pkl", "val_indices.pkl", "test_indices.pkl")
    for filename in required:
        path = os.path.join(artifacts_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Frozen split file not found: '{path}'. "
                f"Run experiments/freeze_data.py first."
            )
    return tuple(
        np.asarray(_load_pickle(os.path.join(artifacts_dir, name)))
        for name in required
    )


def load_class_weights(config: dict) -> dict:
    """Load the frozen balanced class weights as ``{int class: float}``.

    Raises:
        FileNotFoundError: If ``experiments/freeze_data.py`` has not run yet.
    """
    path = os.path.join(
        config["paths"]["artifacts_dir"], _FROZEN_FILES["class_weights"]
    )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Class weights not found: '{path}'. "
            f"Run experiments/freeze_data.py first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {int(key): float(value) for key, value in payload["weights"].items()}
