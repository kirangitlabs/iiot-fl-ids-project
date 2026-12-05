"""Unit tests for src/utils/model_io.py -- Phase 1.

The production checkpoints in ``outputs/models/`` were written by two
different Keras generations:

* ``centralized_best_model.h5`` and ``centralized_last_model.h5`` -- Keras 3.13.2
* ``federated_global_model.h5`` -- Keras 3.10.0
* ``federated_global_model_keras215_v2.h5`` -- re-saved for Keras 2.15

The pinned environment is TensorFlow 2.15.1 / Keras 2.15.0, which cannot read
the Keras 3 *model config*. These tests prove that the shared loader restores
the same trained tensors through either path, and that it fails loudly instead
of returning a partially loaded model.

Coverage:
  1. Every shipped checkpoint loads.
  2. Native loading and the rebuild fallback produce identical predictions.
  3. Original and ``_keras215_v2`` federated checkpoints agree.
  4. Restored tensors are the checkpoint's tensors, not fresh initializations.
  5. Input/output shapes and the 35,471-parameter architecture are as shipped.
  6. Missing, corrupt and truncated checkpoints raise clear, path-bearing
     errors.
  7. An incompatible tensor shape is rejected rather than skipped.
  8. Unrelated native-loading errors are not disguised as compatibility bugs.
  9. The native load path is shape-verified against the persisted artifacts,
     exactly like the rebuild path.
"""

import json
import os
import pickle
import shutil

import h5py
import numpy
import pytest
import tensorflow

from src.utils.config_loader import load_config
from src.utils.model_io import CheckpointLoadError, load_saved_model


MODELS_DIR = os.path.join("outputs", "models")

CENTRALIZED = os.path.join(MODELS_DIR, "centralized_best_model.h5")
CENTRALIZED_LAST = os.path.join(MODELS_DIR, "centralized_last_model.h5")
FEDERATED = os.path.join(MODELS_DIR, "federated_global_model.h5")
FEDERATED_V2 = os.path.join(
    MODELS_DIR, "federated_global_model_keras215_v2.h5"
)

EXPECTED_PARAMS = 35471


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def config() -> dict:
    """The production config: the same one the training runs used."""
    return load_config("configs/config.yaml")


@pytest.fixture(scope="module")
def expected_counts(config: dict) -> tuple:
    """Derive the model's width and class count from the persisted artifacts.

    The project rule is that ``num_features`` and ``num_classes`` are never
    hardcoded (SDS §6 / §22); the tests follow the same rule so they cannot
    pass against stale constants after a re-run with different data.
    """
    artifacts_dir = config["paths"]["artifacts_dir"]
    feature_path = os.path.join(artifacts_dir, "feature_names.pkl")
    mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
    if not (os.path.exists(feature_path) and os.path.exists(mapping_path)):
        pytest.skip("Persisted preprocessing artifacts not available.")

    with open(feature_path, "rb") as handle:
        num_features = len(pickle.load(handle))
    with open(mapping_path, "r", encoding="utf-8") as handle:
        num_classes = len(json.load(handle))
    return num_features, num_classes


@pytest.fixture(scope="module")
def sample_input(expected_counts: tuple) -> numpy.ndarray:
    """A small, seeded batch with the model's real input dimensions."""
    num_features = expected_counts[0]
    random_state = numpy.random.RandomState(42)
    return random_state.normal(size=(8, num_features, 1)).astype("float32")


def _weight_dataset_paths(path: str, leaf: str) -> list:
    """Return every weights-group dataset whose leaf name equals ``leaf``.

    The returned paths are relative to the file root, so callers can index
    them directly as ``handle[path]``. ``visititems`` reports names relative
    to the ``model_weights`` group, so that prefix is added back here.

    Layer indices differ between checkpoint generations, so tests locate
    tensors by their role rather than by a hardcoded Keras name such as
    ``conv1d``/``conv1d_1``.
    """
    found = []
    with h5py.File(path, "r") as handle:
        def _visit(name, obj):
            if (
                isinstance(obj, h5py.Dataset)
                and name.rsplit("/", 1)[-1] == leaf
            ):
                found.append(f"model_weights/{name}")

        handle["model_weights"].visititems(_visit)
    return found


def _force_compatibility_error(monkeypatch) -> None:
    """Make the native loader fail the way Keras 2.15 fails on Keras 3 files.

    The message is copied from the real failure observed in Phase 0, so the
    fallback is exercised by the same error class and wording that triggered
    this module in the first place.
    """

    def _raise(*args, **kwargs):
        raise TypeError(
            "Unrecognized keyword arguments: ['batch_shape', 'optional']"
        )

    monkeypatch.setattr(tensorflow.keras.models, "load_model", _raise)


# ---------------------------------------------------------------------------
# 1. Every shipped checkpoint loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "checkpoint",
    [CENTRALIZED, CENTRALIZED_LAST, FEDERATED, FEDERATED_V2],
    ids=[
        "centralized_best",
        "centralized_last",
        "federated_global",
        "federated_global_keras215_v2",
    ],
)
def test_every_shipped_checkpoint_loads(
    checkpoint: str, config: dict, expected_counts: tuple
) -> None:
    """Each checkpoint loads, regardless of which Keras wrote it."""
    assert os.path.exists(checkpoint), f"missing test fixture: {checkpoint}"
    num_features, num_classes = expected_counts

    model = load_saved_model(checkpoint, config)

    assert model.input_shape == (None, num_features, 1)
    assert model.output_shape == (None, num_classes)
    assert model.count_params() == EXPECTED_PARAMS


# ---------------------------------------------------------------------------
# 2. Native loading and fallback loading agree
# ---------------------------------------------------------------------------

def test_native_and_fallback_predictions_match(
    monkeypatch, config: dict, sample_input: numpy.ndarray
) -> None:
    """The rebuilt model must be numerically identical to the native load.

    ``federated_global_model_keras215_v2.h5`` is the one checkpoint Keras 2.15
    can read natively. Loading it a second time with the native loader forced
    to fail exercises the rebuild path on exactly the same weights.
    """
    native_model = load_saved_model(FEDERATED_V2, config)

    _force_compatibility_error(monkeypatch)
    fallback_model = load_saved_model(FEDERATED_V2, config)

    native_probabilities = native_model.predict(sample_input, verbose=0)
    fallback_probabilities = fallback_model.predict(sample_input, verbose=0)

    # 1e-6 absolute tolerance: the two graphs execute identical float32
    # weights; any larger difference would mean a tensor was misplaced.
    numpy.testing.assert_allclose(
        native_probabilities, fallback_probabilities, rtol=0, atol=1e-6
    )


# ---------------------------------------------------------------------------
# 3. Original federated checkpoint and its Keras-2.15 re-save agree
# ---------------------------------------------------------------------------

def test_original_and_v2_federated_models_predict_identically(
    config: dict, sample_input: numpy.ndarray
) -> None:
    """``federated_global_model.h5`` (fallback) == ``_keras215_v2`` (native)."""
    original = load_saved_model(FEDERATED, config)
    re_saved = load_saved_model(FEDERATED_V2, config)

    numpy.testing.assert_allclose(
        original.predict(sample_input, verbose=0),
        re_saved.predict(sample_input, verbose=0),
        rtol=0,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 4. Restored tensors really come from the checkpoint
# ---------------------------------------------------------------------------

def test_fallback_restores_checkpoint_tensors_not_initializers(
    config: dict,
) -> None:
    """Spot-check two tensors against the HDF5 values they came from.

    A loader that silently skipped a layer would leave that layer's initializer
    values in place; comparing against the file proves the trained tensors were
    assigned.
    """
    model = load_saved_model(CENTRALIZED, config)

    conv_paths = [
        path
        for path in _weight_dataset_paths(CENTRALIZED, "kernel")
        if "conv1d" in path
    ]
    recurrent_paths = _weight_dataset_paths(CENTRALIZED, "recurrent_kernel")
    assert len(conv_paths) == 1
    assert len(recurrent_paths) == 1

    with h5py.File(CENTRALIZED, "r") as handle:
        conv_kernel = handle[conv_paths[0]][()]
        gru_recurrent = handle[recurrent_paths[0]][()]

    conv_layer = next(
        layer for layer in model.layers if layer.name.startswith("conv1d")
    )
    gru_layer = next(
        layer for layer in model.layers if layer.name.startswith("gru")
    )

    numpy.testing.assert_array_equal(
        conv_layer.get_weights()[0], conv_kernel
    )
    numpy.testing.assert_array_equal(
        gru_layer.get_weights()[1], gru_recurrent
    )


# ---------------------------------------------------------------------------
# 5. A small batch is scored correctly
# ---------------------------------------------------------------------------

def test_small_batch_prediction_has_valid_shape(
    config: dict, expected_counts: tuple
) -> None:
    """A (3, num_features, 1) batch yields three per-class probability rows."""
    num_features, num_classes = expected_counts
    model = load_saved_model(FEDERATED_V2, config)

    probabilities = model.predict(
        numpy.zeros((3, num_features, 1), dtype="float32"), verbose=0
    )

    assert probabilities.shape == (3, num_classes)
    numpy.testing.assert_allclose(
        probabilities.sum(axis=1), numpy.ones(3), atol=1e-5
    )


# ---------------------------------------------------------------------------
# 6. Missing and corrupt checkpoints
# ---------------------------------------------------------------------------

def test_missing_checkpoint_raises_file_not_found(
    tmp_path, config: dict
) -> None:
    """A missing path is a missing prerequisite, not a compatibility issue."""
    missing = str(tmp_path / "does_not_exist.h5")

    with pytest.raises(FileNotFoundError) as error:
        load_saved_model(missing, config)

    assert missing in str(error.value)


def test_corrupt_checkpoint_raises_clear_error(tmp_path, config: dict) -> None:
    """A non-HDF5 file is reported as corrupt, with its path in the message."""
    corrupt = tmp_path / "corrupt.h5"
    corrupt.write_bytes(b"this is not an HDF5 checkpoint")

    with pytest.raises(CheckpointLoadError) as error:
        load_saved_model(str(corrupt), config)

    message = str(error.value)
    assert str(corrupt) in message
    assert "corrupt" in message.lower()


def test_truncated_checkpoint_raises_clear_error(
    tmp_path, config: dict
) -> None:
    """A truncated HDF5 file is reported, not re-raised as a raw OSError.

    ``h5py.is_hdf5`` only inspects the 8-byte signature, so a half-written
    checkpoint still looks like HDF5. The loader must not let the resulting
    low-level ``OSError`` escape: the dashboard and the explainability script
    only special-case ``FileNotFoundError`` and would otherwise show a raw
    HDF5 message instead of an actionable one.
    """
    truncated = tmp_path / "truncated.h5"
    with open(FEDERATED_V2, "rb") as handle:
        payload = handle.read()
    truncated.write_bytes(payload[: len(payload) // 2])

    with pytest.raises(CheckpointLoadError) as error:
        load_saved_model(str(truncated), config)

    message = str(error.value)
    assert str(truncated) in message
    assert "truncated" in message.lower()


# ---------------------------------------------------------------------------
# 7. Incompatible tensor shapes are rejected
# ---------------------------------------------------------------------------

def test_incompatible_tensor_shape_is_rejected(
    tmp_path, monkeypatch, config: dict
) -> None:
    """A checkpoint whose conv kernel has the wrong shape must not load.

    The copied file's kernel is replaced in-place inside the temporary copy;
    the production checkpoint is never touched.
    """
    mutated = tmp_path / "wrong_shape.h5"
    shutil.copyfile(FEDERATED_V2, mutated)

    conv_paths = [
        path
        for path in _weight_dataset_paths(FEDERATED_V2, "kernel")
        if "conv1d" in path
    ]
    assert len(conv_paths) == 1
    dataset_path = conv_paths[0]
    with h5py.File(mutated, "a") as handle:
        del handle[dataset_path]
        handle.create_dataset(
            dataset_path, data=numpy.zeros((2, 1, 64), dtype="float32")
        )

    _force_compatibility_error(monkeypatch)

    with pytest.raises(CheckpointLoadError) as error:
        load_saved_model(str(mutated), config)

    message = str(error.value)
    assert "shape" in message.lower()
    assert "(3, 1, 64)" in message


# ---------------------------------------------------------------------------
# 8. Unrelated native errors are not disguised
# ---------------------------------------------------------------------------

def test_unrelated_native_error_is_not_disguised(
    monkeypatch, config: dict
) -> None:
    """A genuine bug must surface as itself, not as a checkpoint problem."""
    def _raise(*args, **kwargs):
        raise RuntimeError("unexpected loader bug")

    monkeypatch.setattr(tensorflow.keras.models, "load_model", _raise)

    with pytest.raises(RuntimeError, match="unexpected loader bug"):
        load_saved_model(CENTRALIZED, config)


# ---------------------------------------------------------------------------
# 9. The native path is shape-verified too
# ---------------------------------------------------------------------------

def test_native_load_verifies_against_persisted_artifacts(
    tmp_path, config: dict, expected_counts: tuple
) -> None:
    """A checkpoint wider than the artifacts must fail on the native path.

    ``federated_global_model_keras215_v2.h5`` loads natively. Pointing the
    loader at artifacts describing a different feature width must therefore
    still be rejected, which only happens if the native path resolves the
    expected counts and calls the shape check.
    """
    num_features, num_classes = expected_counts
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    with open(artifacts / "feature_names.pkl", "wb") as handle:
        pickle.dump(
            [f"feature_{index}" for index in range(num_features - 1)],
            handle,
        )
    with open(
        artifacts / "class_mapping.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                str(index): f"class_{index}"
                for index in range(num_classes)
            },
            handle,
        )

    mismatched_config = {
        **config,
        "paths": {**config["paths"], "artifacts_dir": str(artifacts)},
    }

    with pytest.raises(CheckpointLoadError, match="expects input"):
        load_saved_model(FEDERATED_V2, mismatched_config)


def test_native_path_rejects_supplied_count_contradicting_artifacts(
    config: dict, expected_counts: tuple
) -> None:
    """A caller-supplied width that contradicts the artifacts is rejected.

    The rebuild path already cross-checked supplied counts; the native path
    now does the same instead of trusting them and skipping verification.
    """
    num_features, _ = expected_counts
    with pytest.raises(CheckpointLoadError, match="Refusing"):
        load_saved_model(
            FEDERATED_V2, config, num_features=num_features + 1
        )


def test_native_path_rejects_both_counts_contradicting_artifacts(
    config: dict, expected_counts: tuple
) -> None:
    """Supplying both counts must not bypass the artifact cross-check.

    The evaluation path supplies both, so the native branch must still
    resolve and compare against ``feature_names.pkl``/``class_mapping.json``
    rather than trust the caller.
    """
    num_features, num_classes = expected_counts
    with pytest.raises(CheckpointLoadError, match="Refusing"):
        load_saved_model(
            FEDERATED_V2,
            config,
            num_features=num_features + 1,
            num_classes=num_classes + 1,
        )


def test_leftover_saved_tensor_is_rejected(
    tmp_path, monkeypatch, config: dict
) -> None:
    """A tensor no model variable consumes must fail the load, not be ignored.

    A loader that silently dropped unused tensors could mask a checkpoint
    saved from a different architecture; the rebuild path must refuse.
    """
    mutated = tmp_path / "extra_tensor.h5"
    shutil.copyfile(FEDERATED_V2, mutated)

    with h5py.File(mutated, "a") as handle:
        handle.create_dataset(
            "model_weights/unused/kernel",
            data=numpy.zeros((99, 99), dtype="float32"),
        )

    _force_compatibility_error(monkeypatch)

    with pytest.raises(
        CheckpointLoadError, match="no model variable consumed"
    ):
        load_saved_model(str(mutated), config)
