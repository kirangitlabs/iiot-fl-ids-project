"""Generate the saved Phase 3 validation split indices (one-time step).

Reads the existing ``train_indices.pkl`` / ``test_indices.pkl`` artifacts
and ONLY the ``label`` column of the processed dataset, carves one
stratified validation split (``dataset.validation_fraction``, seed from
``dataset.validation_seed`` = 42) out of the training indices, and
writes:

    outputs/artifacts/train_final_indices.pkl
    outputs/artifacts/validation_indices.pkl

``test_indices.pkl`` is never written by this script; its SHA-256 is
printed before and after so the unchanged test split is verifiable.
Refuses to overwrite an existing split unless ``--force`` is given.

Usage (PowerShell, from the project root):
    .\\.venv\\Scripts\\python.exe experiments/make_validation_split.py
"""

import argparse
import hashlib
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.utils.splits import make_stratified_validation_split


def _sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Carve the shared stratified validation split out of the "
            "existing training indices and save the index files."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing train_final/validation index files.",
    )
    args = parser.parse_args(argv)

    config = load_config("configs/config.yaml")
    artifacts_dir = config["paths"]["artifacts_dir"]
    train_path = os.path.join(artifacts_dir, "train_indices.pkl")
    test_path = os.path.join(artifacts_dir, "test_indices.pkl")
    final_path = os.path.join(
        artifacts_dir,
        config["paths"].get(
            "train_final_indices_file", "train_final_indices.pkl"
        ),
    )
    validation_path = os.path.join(
        artifacts_dir,
        config["paths"].get(
            "validation_indices_file", "validation_indices.pkl"
        ),
    )

    if not args.force and (
        os.path.exists(final_path) or os.path.exists(validation_path)
    ):
        raise FileExistsError(
            "Validation split files already exist. Re-run with --force "
            "only if you intend to replace them."
        )

    with open(train_path, "rb") as handle:
        train_indices = pickle.load(handle)
    with open(test_path, "rb") as handle:
        test_indices = pickle.load(handle)
    test_sha_before = _sha256(test_path)

    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )
    labels_frame = read_processed(processed_path, columns=["label"])
    train_labels = labels_frame.loc[train_indices, "label"].to_numpy()

    fraction = float(config["dataset"]["validation_fraction"])
    seed = int(config["dataset"]["validation_seed"])
    final_train, validation = make_stratified_validation_split(
        train_indices, train_labels, fraction, seed
    )

    # Invariants, checked before anything is written.
    import numpy

    assert len(numpy.intersect1d(final_train, validation)) == 0
    assert len(numpy.intersect1d(final_train, test_indices)) == 0
    assert len(numpy.intersect1d(validation, test_indices)) == 0
    assert len(final_train) + len(validation) == len(train_indices)

    with open(final_path, "wb") as handle:
        pickle.dump(final_train, handle)
    with open(validation_path, "wb") as handle:
        pickle.dump(validation, handle)

    test_sha_after = _sha256(test_path)
    summary = {
        "source_train_count": int(len(train_indices)),
        "final_train_count": int(len(final_train)),
        "validation_count": int(len(validation)),
        "test_count": int(len(test_indices)),
        "validation_fraction": fraction,
        "seed": seed,
        "final_train_file": final_path,
        "validation_file": validation_path,
        "test_indices_sha256_before": test_sha_before,
        "test_indices_sha256_after": test_sha_after,
        "test_unchanged": test_sha_before == test_sha_after,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
