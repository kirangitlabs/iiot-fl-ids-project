"""Shared train/validation split, class weights, and feature selection.

Phase 3 experiment plumbing, shared by the centralized trainer and the
federated simulation so both train on exactly the same rows:

  - :func:`make_stratified_validation_split` carves one stratified
    validation split out of the *existing* training indices (seed 42 by
    default). The test indices are never an input here and are never
    touched by any function in this module.
  - :func:`compute_balanced_class_weights` builds the single balanced
    class-weight dict computed from the final training labels. Every
    architecture and both federated runs (FedAvg ``mu=0`` and FedProx
    ``mu>0``) use that one dict.
  - :func:`resolve_feature_columns` applies the config's
    ``dataset.drop_features`` list (default: drop nothing, all features).
  - :func:`load_or_make_train_validation_split` loads the saved
    ``train_final_indices.pkl`` / ``validation_indices.pkl`` artifacts
    when present, and otherwise derives the same deterministic split
    in memory (used by the smoke script's self-contained sample folder).
"""

import os
import pickle

import numpy
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight


def make_stratified_validation_split(
    train_indices,
    labels,
    validation_fraction,
    seed=42,
):
    """Split training indices into (final_train, validation), stratified.

    Args:
        train_indices: Existing training row indices (e.g. the contents
            of ``train_indices.pkl``). Never includes test rows.
        labels: Class label per training row, aligned with
            ``train_indices`` in order.
        validation_fraction: Fraction of the training rows held out as
            validation. Must be strictly between 0 and 1.
        seed: Random seed. Production uses 42.

    Returns:
        tuple: ``(final_train_indices, validation_indices)`` as sorted
            int64 arrays. Disjoint; their union is exactly
            ``train_indices``.

    Raises:
        ValueError: If the fraction is out of range, the inputs disagree
            in length, or a class has fewer than 2 rows (stratification
            would be impossible).
    """
    indices = numpy.asarray(train_indices, dtype=numpy.int64)
    label_values = numpy.asarray(labels)
    if len(indices) != len(label_values):
        raise ValueError(
            f"train_indices ({len(indices)}) and labels "
            f"({len(label_values)}) must have the same length."
        )
    if not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError(
            f"validation_fraction must be strictly between 0 and 1, "
            f"received {validation_fraction}."
        )
    if len(indices) < 2:
        raise ValueError("Need at least 2 training rows to split.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=float(validation_fraction),
        random_state=int(seed),
    )
    try:
        final_positions, validation_positions = next(
            splitter.split(indices, label_values)
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot make a stratified validation split: {exc}"
        ) from exc

    final_train = numpy.sort(indices[final_positions]).astype(numpy.int64)
    validation = numpy.sort(indices[validation_positions]).astype(numpy.int64)
    return final_train, validation


def compute_balanced_class_weights(y_int, num_classes=None):
    """Return the balanced class weights for integer training labels.

    One dict for every model and both federated runs. With
    ``num_classes`` given, classes absent from ``y_int`` are simply not
    present in the dict (Keras then applies its default weight of 1 to
    them); in production every class is present in the final training
    rows.

    Args:
        y_int: Integer class labels of the final training rows only.
        num_classes: Optional total class count (kept for call-site
            symmetry; weights are computed over the classes present).

    Returns:
        dict: ``{class_index_int: weight_float}`` using scikit-learn's
            ``balanced`` rule, ``n_samples / (n_classes * count_c)``.
    """
    y_values = numpy.asarray(y_int, dtype=int)
    present_classes = numpy.unique(y_values)
    if len(present_classes) == 0:
        return {}
    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_values,
    )
    return {
        int(cls): float(weight)
        for cls, weight in zip(present_classes, weights)
    }


def compute_capped_sqrt_class_weights(y_int, num_classes=None, cap=10.0):
    """Return square-root balanced class weights capped at ``cap``.

    Shared helper for both federated and centralized training to avoid the
    extreme gradient spikes produced by raw ``balanced`` weights on highly
    imbalanced datasets (e.g. ``MITM`` vs. ``Normal`` in Edge-IIoTset).

    Args:
        y_int: Integer class labels of the training rows only.
        num_classes: Optional total class count (kept for call-site symmetry).
        cap: Maximum weight allowed for any class (default ``10.0``).

    Returns:
        dict: ``{class_index_int: min(sqrt(balanced_weight), cap)}``.
    """
    balanced = compute_balanced_class_weights(y_int, num_classes=num_classes)
    cap_val = float(cap)
    return {
        int(cls): float(min(numpy.sqrt(weight), cap_val))
        for cls, weight in balanced.items()
    }


def resolve_feature_columns(feature_columns, drop_features=None):
    """Return ``feature_columns`` minus the config's drop list, in order.

    Args:
        feature_columns: Ordered production feature names.
        drop_features: Names to drop (``dataset.drop_features``).
            ``None`` or empty keeps every feature, the production
            default of all 88 features.

    Returns:
        list: The surviving feature names, original order preserved.

    Raises:
        ValueError: If a dropped name is not a known feature.
    """
    dropped = list(drop_features or [])
    unknown = [name for name in dropped if name not in feature_columns]
    if unknown:
        raise ValueError(
            f"drop_features contains unknown feature(s) {unknown}; "
            f"known features are {list(feature_columns)}."
        )
    dropped_set = set(dropped)
    return [
        name for name in feature_columns if name not in dropped_set
    ]


def _load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_or_make_train_validation_split(df, train_indices, artifacts_dir, config):
    """Resolve (final_train_indices, validation_indices) for a run.

    Prefers the saved artifacts ``train_final_indices.pkl`` and
    ``validation_indices.pkl`` inside ``artifacts_dir`` (written once by
    ``experiments/make_validation_split.py``). If neither exists, derives
    the identical deterministic split in memory from
    ``config["dataset"]["validation_fraction"]`` /
    ``validation_seed`` and the labels of ``train_indices`` in ``df``.
    Exactly one of the two files existing is an error: a half-saved
    split must fail loudly rather than silently train on the wrong rows.

    Args:
        df: Processed dataframe with a ``label`` column, indexed by the
            original row indices.
        train_indices: The existing training indices.
        artifacts_dir: Folder holding the index artifacts.
        config: Loaded config dict.

    Returns:
        tuple: ``(final_train_indices, validation_indices)`` int64 arrays.

    Raises:
        FileNotFoundError: If exactly one saved split file exists.
        ValueError: If the saved split does not partition
            ``train_indices`` exactly.
    """
    final_path = os.path.join(artifacts_dir, "train_final_indices.pkl")
    validation_path = os.path.join(artifacts_dir, "validation_indices.pkl")
    final_exists = os.path.exists(final_path)
    validation_exists = os.path.exists(validation_path)

    if final_exists != validation_exists:
        raise FileNotFoundError(
            "Exactly one of train_final_indices.pkl / "
            "validation_indices.pkl exists in "
            f"'{artifacts_dir}'. Re-run "
            "experiments/make_validation_split.py to regenerate the pair."
        )

    source = numpy.asarray(train_indices, dtype=numpy.int64)
    if final_exists:
        final_train = numpy.asarray(
            _load_pickle(final_path), dtype=numpy.int64
        )
        validation = numpy.asarray(
            _load_pickle(validation_path), dtype=numpy.int64
        )
        union = numpy.sort(
            numpy.concatenate([final_train, validation])
        )
        if not numpy.array_equal(union, numpy.sort(source)):
            raise ValueError(
                "Saved train_final_indices.pkl + validation_indices.pkl "
                "do not partition train_indices.pkl exactly. Regenerate "
                "them with experiments/make_validation_split.py."
            )
        if len(numpy.intersect1d(final_train, validation)) != 0:
            raise ValueError(
                "Saved final-train and validation indices overlap."
            )
        return final_train, validation

    dataset_config = config.get("dataset") or {}
    fraction = float(dataset_config.get("validation_fraction", 0.2))
    seed = int(dataset_config.get("validation_seed", config.get("seed", 42)))
    labels = df.loc[source, "label"].to_numpy()
    return make_stratified_validation_split(source, labels, fraction, seed)
