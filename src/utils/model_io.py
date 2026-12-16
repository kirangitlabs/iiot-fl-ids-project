"""Version-tolerant loading of the project's persisted Keras checkpoints.

Why this module exists
----------------------
The shipped checkpoints were produced under more than one Keras generation.
``centralized_best_model.h5`` and ``centralized_last_model.h5`` were written by
Keras 3.13.2, and ``federated_global_model.h5`` by Keras 3.10.0. The project's
pinned environment is TensorFlow 2.15.1 / Keras 2.15.0, which cannot
deserialize the Keras 3 *model config* embedded in those files. Keras 2.15
reports, for example::

    Unrecognized keyword arguments: ['batch_shape', 'optional']

That failure happens before any weight is read, so the trained tensors inside
the file are perfectly usable -- only the serialized layer configuration is
too new.

What the loader does
--------------------
1. Tries Keras' own loader first, without compiling. This is the preferred
   path and succeeds for ``federated_global_model_keras215_v2.h5``.
2. If native loading fails with a genuine compatibility error, and the file is
   one of this project's HDF5 checkpoints (it contains a ``model_weights``
   group), the model is rebuilt with the project's single model builder,
   ``build_cnn_gru``, using the same configuration that produced it.
3. Every saved tensor is then matched to exactly one model variable by weight
   kind (``kernel`` / ``recurrent_kernel`` / ``bias``) and exact shape. Layer
   names are used only to break a tie, because Keras renames layers between
   runs (``conv1d`` in one file is ``conv1d_1`` in another).
4. If any tensor is missing, ambiguous or the wrong shape, loading fails with
   a :class:`CheckpointLoadError`. The loader never skips a layer, never
   leaves a layer randomly initialized, and never returns a partially loaded
   model.

The fallback is intentionally narrow. It does not catch ``RuntimeError`` or
unrelated exceptions, and it does not treat every unreadable file as a
version problem: a corrupt or truncated file is reported as
:class:`CheckpointLoadError`, never as a raw ``OSError``.

Known limits of the rebuild path (all fail-closed, none silent):

* Only ``kernel`` / ``recurrent_kernel`` / ``bias`` tensors are mapped. A
  layer with any other weight (BatchNorm ``gamma``/``moving_mean``, an
  embedding table) is rejected rather than partially restored.
* Layer names are compared after Keras' numeric suffix is stripped
  (``dense_1`` -> ``dense``), so two identically shaped layers of the same
  kind cannot be told apart and are rejected with "Refusing to guess".
* Tensors are assigned in ``model.layers`` / ``layer.weights`` order, which is
  assumed to match ``model.weights`` order. This holds for the project's
  single frozen architecture; a model with a different graph shape should be
  re-validated rather than assumed compatible.

This module only *reads* checkpoints. It never trains, never re-saves and
never modifies a model file.
"""

import json
import logging
import os
import pickle
from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    import tensorflow


#: Weight tensors we know how to map. ``_weight_kind`` compares the whole leaf
#: name (``leaf == kind``), so the tuple order does not affect matching; it is
#: kept longest-first purely for readability in error messages.
_WEIGHT_KINDS = ("recurrent_kernel", "kernel", "bias")

#: The HDF5 group Keras uses for model weights in a full-model ``.h5`` file.
_WEIGHTS_GROUP = "model_weights"


class CheckpointLoadError(RuntimeError):
    """Raised when a checkpoint exists but cannot be loaded faithfully.

    This is deliberately distinct from :class:`FileNotFoundError`: a missing
    file is a missing prerequisite, whereas this error means the file was found
    but the loader could not prove that every trained tensor was restored.
    """


def load_saved_model(
    path: str,
    config: dict,
    num_features: int = None,
    num_classes: int = None,
    logger: logging.Logger = None,
):
    """Load a persisted CNN-GRU checkpoint, with a narrow Keras-3 fallback.

    Purpose:
        Give evaluation, explainability and any future read-only consumer one
        loader that works with both the Keras 3 checkpoints shipped in
        ``outputs/models/`` and checkpoints saved by the pinned Keras 2.15
        environment. The returned model is architecture- and weight-identical
        to the one that produced the reported results.

    Args:
        path: Path to the checkpoint (``.h5``). Must already exist.
        config: The fully merged project configuration from
            :func:`src.utils.config_loader.load_config`. Its ``model`` and
            ``training`` blocks are passed to ``build_cnn_gru`` unchanged.
        num_features: Expected number of model features. When omitted, it is
            read from ``feature_names.pkl`` in the configured artifacts
            directory. Supplied explicitly by the evaluation path, which
            already knows the test tensor's width.
        num_classes: Expected number of output classes. When omitted, it is
            read from ``class_mapping.json`` in the configured artifacts
            directory. Never hardcoded.
        logger: Optional logger. Falls back to this module's logger.

    Returns:
        tensorflow.keras.Model: A model with every trained tensor restored.
            The native path returns an uncompiled model; the rebuild fallback
            returns the model produced by ``build_cnn_gru``, which is compiled
            by that builder. Callers that need ``evaluate``/``fit`` compile it
            themselves, exactly as before.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        CheckpointLoadError: If native loading fails and the fallback cannot
            restore the checkpoint faithfully, or if the requested feature or
            class count disagrees with the persisted artifacts.
    """
    log = logger or logging.getLogger(__name__)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: '{path}'.")

    try:
        model = _load_native(path)
    except (TypeError, ValueError, OSError) as native_error:
        # No OSError special case: a file that cannot be opened is not a
        # compatibility problem, and _is_project_checkpoint() already proves
        # both that the file opens and that it holds a weights group. A
        # truncated checkpoint therefore lands in the honest error below
        # instead of escaping as a raw HDF5 OSError.
        if not _is_project_checkpoint(path):
            raise CheckpointLoadError(
                f"Could not load '{path}' as a Keras model, and it is not a "
                f"readable project HDF5 checkpoint (a full-model .h5 file "
                f"containing a '{_WEIGHTS_GROUP}' group). The file may be "
                f"corrupt, truncated, or in an unsupported format. "
                f"Details: {_describe_checkpoint(path)}. "
                f"Native loader error: {native_error!r}"
            ) from native_error

        log.info(
            "Native Keras loading failed for '%s' (%s); rebuilding the "
            "architecture from config and restoring tensors by name/shape.",
            path,
            type(native_error).__name__,
        )
        try:
            model = _rebuild_and_restore(
                path, config, num_features, num_classes, log
            )
        except CheckpointLoadError as fallback_error:
            raise CheckpointLoadError(
                f"Checkpoint '{path}' could not be loaded by Keras and the "
                f"compatibility loader also refused it. "
                f"Native error: {native_error!r}. "
                f"Fallback error: {fallback_error}"
            ) from native_error
    else:
        log.info("Loaded checkpoint natively: '%s'", path)
        # The native path is verified too. Otherwise a checkpoint built for a
        # different feature width or class count would load silently here and
        # return meaningless probabilities, while the same checkpoint would be
        # rejected by the (stricter) rebuild path.
        verified_features, verified_classes = num_features, num_classes
        if isinstance(config, dict):
            # Always cross-check, including when the caller supplied both
            # counts: a supplied count that contradicts the persisted
            # artifacts is still an error.
            verified_features, verified_classes = _resolve_expected_counts(
                config, verified_features, verified_classes
            )
        else:
            log.warning(
                "No config supplied when loading '%s'; skipping shape "
                "verification.",
                path,
            )
        if verified_features is None or verified_classes is None:
            log.warning(
                "Persisted artifacts do not describe the input width or class "
                "count for '%s'; skipping the missing shape check(s).",
                path,
            )
        _verify_loaded_model(model, path, verified_features, verified_classes)

    return model


def _load_native(path: str) -> "tensorflow.keras.Model":
    """Call Keras' own loader without compiling the model.

    Args:
        path: Checkpoint path.

    Returns:
        tensorflow.keras.Model: The deserialized, uncompiled model.

    Raises:
        Exception: Whatever Keras raises for an unreadable or incompatible
            file. The caller decides whether that is a version problem.
    """
    import tensorflow

    return tensorflow.keras.models.load_model(path, compile=False)


def _is_project_checkpoint(path: str) -> bool:
    """Return True when ``path`` is an HDF5 file with a model_weights group."""
    if not os.path.isfile(path) or not h5py.is_hdf5(path):
        return False
    try:
        with h5py.File(path, "r") as handle:
            return _WEIGHTS_GROUP in handle
    except OSError:
        return False


def _describe_checkpoint(path: str) -> str:
    """Build the diagnostic fragment quoted in compatibility errors."""
    try:
        size_bytes = os.path.getsize(path)
    except OSError:
        return f"path='{path}' (size unavailable)"

    description = f"path='{path}' | size={size_bytes} bytes"
    try:
        with h5py.File(path, "r") as handle:
            keras_version = _decode_attr(
                handle.attrs.get("keras_version", "unknown")
            )
            backend = _decode_attr(handle.attrs.get("backend", "unknown"))
            description += (
                f" | saved_with_keras={keras_version} | backend={backend}"
            )
    except OSError:
        description += " | HDF5 attributes unreadable"
    return description


def _decode_attr(value) -> str:
    """Render an HDF5 attribute as text rather than ``b'...'`` bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _resolve_expected_counts(
    config: dict,
    num_features: int,
    num_classes: int,
) -> tuple:
    """Resolve and cross-check the expected input width and class count.

    Args:
        config: The merged project configuration.
        num_features: Caller-supplied feature count, or ``None``.
        num_classes: Caller-supplied class count, or ``None``.

    Returns:
        tuple: ``(num_features, num_classes)``. A value is ``None`` only when
            it was neither supplied nor discoverable from the persisted
            artifacts; callers that require a concrete count must reject that
            themselves.

    Raises:
        CheckpointLoadError: If a supplied count contradicts the persisted
            artifacts, or if an existing artifact cannot be read.
    """
    artifacts_dir = config["paths"]["artifacts_dir"]
    artifact_features = None
    artifact_classes = None

    feature_path = os.path.join(artifacts_dir, "feature_names.pkl")
    if os.path.exists(feature_path):
        try:
            with open(feature_path, "rb") as handle:
                artifact_features = len(pickle.load(handle))
        except (OSError, EOFError, pickle.UnpicklingError, TypeError) as exc:
            raise CheckpointLoadError(
                f"Could not read the feature count from '{feature_path}': "
                f"{exc}"
            ) from exc

    mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
    if os.path.exists(mapping_path):
        try:
            with open(mapping_path, "r", encoding="utf-8") as handle:
                artifact_classes = len(json.load(handle))
        except (OSError, ValueError, TypeError) as exc:
            raise CheckpointLoadError(
                f"Could not read the class count from '{mapping_path}': {exc}"
            ) from exc

    if num_features is None:
        num_features = artifact_features
    elif artifact_features is not None and num_features != artifact_features:
        raise CheckpointLoadError(
            f"Requested {num_features} features, but the persisted artifacts "
            f"describe {artifact_features} ('{feature_path}'). Refusing to "
            f"build a mismatched architecture."
        )

    if num_classes is None:
        num_classes = artifact_classes
    elif artifact_classes is not None and num_classes != artifact_classes:
        raise CheckpointLoadError(
            f"Requested {num_classes} classes, but the persisted artifacts "
            f"describe {artifact_classes} ('{mapping_path}'). Refusing to "
            f"build a mismatched architecture."
        )

    if num_features is not None:
        num_features = int(num_features)
    if num_classes is not None:
        num_classes = int(num_classes)
    return num_features, num_classes


def _rebuild_and_restore(
    path: str,
    config: dict,
    num_features: int,
    num_classes: int,
    log: logging.Logger,
):
    """Rebuild the configured CNN-GRU and restore all saved tensors.

    The model is constructed by ``build_cnn_gru`` -- the project's only model
    builder -- so the rebuilt graph cannot drift from the trained one.

    Args:
        path: Checkpoint path.
        config: Merged project configuration.
        num_features: Expected input width.
        num_classes: Expected number of classes.
        log: Logger for progress messages.

    Returns:
        tensorflow.keras.Model: The rebuilt, fully loaded model.

    Raises:
        CheckpointLoadError: On any shape, mapping or completeness problem.
    """
    from src.models.cnn_gru import build_cnn_gru

    num_features, num_classes = _resolve_expected_counts(
        config, num_features, num_classes
    )
    artifacts_dir = config["paths"]["artifacts_dir"]
    if num_features is None:
        raise CheckpointLoadError(
            f"Cannot rebuild '{path}': the feature count was not supplied and "
            f"'feature_names.pkl' does not exist in '{artifacts_dir}'."
        )
    if num_classes is None:
        raise CheckpointLoadError(
            f"Cannot rebuild '{path}': the class count was not supplied and "
            f"'class_mapping.json' does not exist in '{artifacts_dir}'."
        )

    model = build_cnn_gru(
        (num_features, 1),
        num_classes,
        config["model"],
        config["training"],
    )

    expected_input = (None, num_features, 1)
    expected_output = (None, num_classes)
    if model.input_shape != expected_input:
        raise CheckpointLoadError(
            f"Rebuilt model input shape is {model.input_shape}, expected "
            f"{expected_input} for '{path}'."
        )
    if model.output_shape != expected_output:
        raise CheckpointLoadError(
            f"Rebuilt model output shape is {model.output_shape}, expected "
            f"{expected_output} for '{path}'."
        )

    _restore_weights(model, path)
    log.info(
        "Fallback load complete for '%s' -- %d params, input=%s, output=%s",
        path,
        model.count_params(),
        model.input_shape,
        model.output_shape,
    )
    return model


def _weight_kind(name: str) -> str:
    """Return ``kernel``/``recurrent_kernel``/``bias`` for a tensor name.

    Works for both HDF5 dataset paths (``.../gru_cell/kernel``) and Keras
    variable names (``gru/gru_cell/kernel:0``).

    Args:
        name: Tensor or dataset name.

    Returns:
        str: The weight kind, or an empty string when the leaf name is not a
            recognisable weight tensor.
    """
    leaf = name.rsplit("/", 1)[-1]
    if ":" in leaf:
        leaf = leaf.split(":", 1)[0]
    for kind in _WEIGHT_KINDS:
        if leaf == kind:
            return kind
    return ""


def _base_layer_name(name: str) -> str:
    """Strip Keras' numeric uniquifier from a layer name.

    ``dense_1`` and ``dense`` both become ``dense``; ``conv1d`` stays
    ``conv1d``. Used only to break ties between equally-shaped tensors.

    Args:
        name: A layer name (``dense_1``) or a path segment.

    Returns:
        str: The name without a trailing ``_<digits>`` suffix.
    """
    base = name.rstrip("0123456789")
    if base.endswith("_"):
        base = base[:-1]
    return base


def _collect_tensors(path: str) -> list:
    """Read every weight-like dataset from a full-model HDF5 checkpoint.

    Args:
        path: Checkpoint path.

    Returns:
        list[dict]: One entry per tensor, with ``path``, ``kind``, ``shape``
            and ``value``.

    Raises:
        CheckpointLoadError: If the weights group is absent or unreadable.
    """
    try:
        with h5py.File(path, "r") as handle:
            if _WEIGHTS_GROUP not in handle:
                raise CheckpointLoadError(
                    f"'{path}' has no '{_WEIGHTS_GROUP}' group; it is not a "
                    f"full-model checkpoint this loader can rebuild."
                )

            group = handle[_WEIGHTS_GROUP]
            tensors = []

            def _visit(name, obj):
                if not isinstance(obj, h5py.Dataset):
                    return
                kind = _weight_kind(name)
                if not kind:
                    return
                tensors.append(
                    {
                        "path": f"{_WEIGHTS_GROUP}/{name}",
                        "kind": kind,
                        "shape": tuple(int(dim) for dim in obj.shape),
                        "value": np.array(obj),
                    }
                )

            group.visititems(_visit)
            return tensors
    except OSError as exc:
        raise CheckpointLoadError(
            f"Could not read weights from '{path}': {exc}"
        ) from exc


def _restore_weights(model, path: str) -> None:
    """Match saved tensors to model variables and assign them all at once.

    Args:
        model: A freshly built, randomly initialized CNN-GRU.
        path: Checkpoint path.

    Raises:
        CheckpointLoadError: If any model variable has no unique match, if a
            shape disagrees, or if saved tensors remain unused.
    """
    tensors = _collect_tensors(path)
    if not tensors:
        raise CheckpointLoadError(
            f"'{path}' contains no kernel/recurrent_kernel/bias tensors in "
            f"its '{_WEIGHTS_GROUP}' group."
        )

    used = set()
    ordered_values = []

    for layer in model.layers:
        for variable in layer.weights:
            kind = _weight_kind(variable.name)
            expected_shape = tuple(int(dim) for dim in variable.shape)
            if not kind:
                raise CheckpointLoadError(
                    f"'{path}' cannot be restored: layer '{layer.name}' has "
                    f"weight '{variable.name}', which is not a recognised "
                    f"kernel/recurrent_kernel/bias tensor. Refusing to skip "
                    f"it."
                )

            candidates = [
                tensor
                for tensor in tensors
                if tensor["kind"] == kind
                and tensor["shape"] == expected_shape
                and tensor["path"] not in used
            ]

            if len(candidates) > 1:
                layer_base = _base_layer_name(layer.name)
                candidates = [
                    tensor
                    for tensor in candidates
                    if any(
                        _base_layer_name(segment) == layer_base
                        for segment in tensor["path"].split("/")
                    )
                ]

            if len(candidates) != 1:
                available = sorted(
                    f"{tensor['kind']}{tensor['shape']}"
                    for tensor in tensors
                    if tensor["kind"] == kind
                )
                raise CheckpointLoadError(
                    f"Cannot match layer '{layer.name}' weight "
                    f"'{variable.name}' ({kind}, shape {expected_shape}) to "
                    f"exactly one saved tensor in '{path}'. Matches found: "
                    f"{len(candidates)}. Available {kind} tensors: "
                    f"{available}. Refusing to guess."
                )

            chosen = candidates[0]
            used.add(chosen["path"])
            ordered_values.append(chosen["value"])

    leftover = [tensor for tensor in tensors if tensor["path"] not in used]
    if leftover:
        raise CheckpointLoadError(
            f"'{path}' contains {len(leftover)} saved tensor(s) that no model "
            f"variable consumed (for example "
            f"'{leftover[0]['path']}'). The checkpoint does not match the "
            f"configured architecture; refusing to return a partially loaded "
            f"model."
        )

    # set_weights requires model.weights order, which is exactly the order the
    # nested layer/weight loop above walks.
    try:
        model.set_weights(ordered_values)
    except ValueError as exc:
        raise CheckpointLoadError(
            f"Keras rejected the restored tensor list for '{path}': {exc}"
        ) from exc


def _verify_loaded_model(
    model,
    path: str,
    num_features: int,
    num_classes: int,
) -> None:
    """Cross-check a natively loaded model against the expected contract.

    Native loading is trusted for the weights, but a checkpoint built for a
    different feature width or class count would silently produce meaningless
    predictions. This check makes that mismatch a loud failure.

    Args:
        model: The natively loaded model.
        path: Checkpoint path, used in the error message.
        num_features: Expected input width, or ``None`` to skip that check.
        num_classes: Expected class count, or ``None`` to skip that check.

    Raises:
        CheckpointLoadError: If the input or output shape disagrees.
    """
    if num_features is not None:
        expected = (None, int(num_features), 1)
        if tuple(model.input_shape) != expected:
            raise CheckpointLoadError(
                f"'{path}' expects input {model.input_shape}, but "
                f"{expected} was requested."
            )

    if num_classes is not None:
        expected = (None, int(num_classes))
        if tuple(model.output_shape) != expected:
            raise CheckpointLoadError(
                f"'{path}' produces output {model.output_shape}, but "
                f"{expected} was requested."
            )
