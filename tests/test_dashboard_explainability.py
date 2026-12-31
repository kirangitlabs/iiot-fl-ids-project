"""Regression tests for the dashboard's test-row selection convention.

Why these tests exist
---------------------
The Explainability tab once built a 500-row tensor and indexed it with a
position chosen from the *full* test split, clamping anything above 499. A user
who selected position 1000 was silently shown the explanation for position 499.

The dashboard now resolves every selection through ``test_indices.pkl`` with
``_prepare_test_row``. These tests pin that convention:

  - positions below the old 500-row boundary (10) and above it (1000) both
    resolve to their own processed row;
  - position 1000 does **not** collapse onto position 499;
  - the tensor is byte-identical to what ``prepare_model_ready_data`` produces
    for the same processed row, so the explanation and the prediction view
    describe the same input.

The tests use the real persisted artifacts and processed dataset, and skip
cleanly when those artifacts are absent. No test writes to ``outputs/`` or
``data/``.
"""

import os

import numpy as np
import pytest

from dashboard.app import (
    _load_processed_frame,
    _load_single_sample,
    _load_single_sample_cached,
    _prepare_test_row,
    _score_single_sample,
)
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.dataio import read_processed


PROCESSED_PATH = os.path.join(
    "data", "processed", "edge_iiotset_processed.parquet"
)
ARTIFACTS_DIR = os.path.join("outputs", "artifacts")

# The old implementation truncated the test split to this many rows.
_OLD_TRUNCATION_LIMIT = 500


def _artifacts_available() -> bool:
    return os.path.exists(PROCESSED_PATH) and all(
        os.path.exists(os.path.join(ARTIFACTS_DIR, name))
        for name in (
            "test_indices.pkl",
            "feature_names.pkl",
            "label_encoder.pkl",
            "class_mapping.json",
        )
    )


@pytest.fixture(scope="module")
def persisted():
    """Load the real artifacts and processed frame once for the module."""
    import json
    import pickle

    with open(
        os.path.join(ARTIFACTS_DIR, "test_indices.pkl"), "rb"
    ) as handle:
        test_indices = np.asarray(pickle.load(handle))
    with open(
        os.path.join(ARTIFACTS_DIR, "feature_names.pkl"), "rb"
    ) as handle:
        feature_columns = pickle.load(handle)
    with open(
        os.path.join(ARTIFACTS_DIR, "label_encoder.pkl"), "rb"
    ) as handle:
        label_encoder = pickle.load(handle)
    with open(
        os.path.join(ARTIFACTS_DIR, "class_mapping.json"),
        encoding="utf-8",
    ) as handle:
        class_mapping = json.load(handle)

    frame = read_processed(PROCESSED_PATH)

    return {
        "test_indices": test_indices,
        "feature_columns": feature_columns,
        "label_encoder": label_encoder,
        "class_mapping": class_mapping,
        "frame": frame,
    }


def test_score_single_sample_uses_the_persisted_class_mapping():
    """The shared scorer names the argmax class instead of hardcoding it.

    Both tabs call this helper, so this also pins the contract that made the
    duplicated scoring block removable.
    """
    class _StubModel:
        def predict(self, X, verbose=0):
            return np.array([[0.1, 0.7, 0.2]], dtype="float32")

    predicted_index, name, probabilities = _score_single_sample(
        _StubModel(),
        np.zeros((1, 2, 1), dtype="float32"),
        {"0": "Normal", "1": "DDoS", "2": "PortScan"},
    )

    assert predicted_index == 1
    assert name == "DDoS"
    assert probabilities.shape == (3,)


@pytest.mark.skipif(
    not _artifacts_available(),
    reason="Persisted artifacts or processed dataset not available.",
)
class TestExplainabilitySampleSelection:
    """The selected test position must be the row that is actually explained."""

    @pytest.fixture()
    def in_memory_reader(self, persisted, monkeypatch):
        """Serve the already-loaded frame instead of re-reading 1.9M rows.

        ``_prepare_test_row`` resolves ``read_processed`` from its own module,
        so patching it here exercises the production code path without paying
        the Parquet read cost once per position.
        """
        monkeypatch.setattr(
            "dashboard.shared.read_processed",
            lambda _path: persisted["frame"],
        )

    def _expected_row(self, persisted, position: int):
        """Compute the expected tensor for ``position`` from first principles."""
        processed_index = int(persisted["test_indices"][position])
        expected_X, _ = prepare_model_ready_data(
            persisted["frame"],
            np.asarray([processed_index]),
            persisted["feature_columns"],
            persisted["label_encoder"],
            len(persisted["class_mapping"]),
        )
        expected_row = persisted["frame"].loc[
            [processed_index],
            persisted["feature_columns"] + ["label"],
        ]
        return processed_index, expected_X, expected_row

    @pytest.mark.parametrize("position", [10, 1000])
    def test_selected_position_resolves_to_its_own_processed_row(
        self, persisted, in_memory_reader, position
    ):
        """Positions below and above the old 500-row cap are both honoured."""
        X_sample, true_class_name, raw_row = _prepare_test_row(
            PROCESSED_PATH, ARTIFACTS_DIR, position
        )

        processed_index, expected_X, expected_row = self._expected_row(
            persisted, position
        )

        assert raw_row.index.tolist() == [processed_index]
        assert int(raw_row.index[0]) == int(
            persisted["test_indices"][position]
        )
        assert true_class_name == str(expected_row["label"].iloc[0])
        assert X_sample.shape == (
            1,
            len(persisted["feature_columns"]),
            1,
        )
        np.testing.assert_array_equal(X_sample, expected_X)

    def test_position_1000_is_not_clamped_to_position_499(
        self, persisted, in_memory_reader
    ):
        """The exact regression: 1000 must not silently become 499."""
        X_1000, _, raw_1000 = _prepare_test_row(
            PROCESSED_PATH, ARTIFACTS_DIR, 1000
        )
        X_499, _, raw_499 = _prepare_test_row(
            PROCESSED_PATH, ARTIFACTS_DIR, _OLD_TRUNCATION_LIMIT - 1
        )

        assert int(raw_1000.index[0]) == int(persisted["test_indices"][1000])
        assert int(raw_499.index[0]) == int(
            persisted["test_indices"][_OLD_TRUNCATION_LIMIT - 1]
        )
        assert int(raw_1000.index[0]) != int(raw_499.index[0])
        assert not np.array_equal(X_1000, X_499)

    def test_cached_loader_reads_the_frame_once(self, persisted, monkeypatch):
        """Two positions share one cached frame instead of re-reading Parquet.

        ``_load_single_sample`` is a one-line delegation, so comparing it with
        ``_prepare_test_row`` would pass even if the Streamlit cache were
        removed. Counting the actual ``read_processed`` calls is what pins the
        caching contract. The already-loaded module fixture is served on a
        hit, so the test does not allocate a second 810 MB copy.
        """
        calls = []

        def _counting_read(path, columns=None):
            calls.append(path)
            return persisted["frame"]

        # Process-wide resources outlive a test; clear them so this test
        # observes the first read rather than frames prepared by an earlier
        # test.
        _load_processed_frame.clear()
        _load_single_sample_cached.clear()
        monkeypatch.setattr("dashboard.shared.read_processed", _counting_read)

        X_1000, _, raw_1000 = _load_single_sample(
            PROCESSED_PATH, ARTIFACTS_DIR, 1000
        )
        X_1001, _, raw_1001 = _load_single_sample(
            PROCESSED_PATH, ARTIFACTS_DIR, 1001
        )

        assert len(calls) == 1, f"frame read {len(calls)} times, expected once"
        assert raw_1000.index.tolist() != raw_1001.index.tolist()
        assert not np.array_equal(X_1000, X_1001)

        _load_processed_frame.clear()
        _load_single_sample_cached.clear()

    def test_out_of_range_position_raises_instead_of_clamping(
        self, persisted, in_memory_reader
    ):
        """A stale session position fails loudly rather than explaining 499."""
        num_test_samples = len(persisted["test_indices"])
        with pytest.raises(IndexError):
            _prepare_test_row(
                PROCESSED_PATH, ARTIFACTS_DIR, num_test_samples
            )
