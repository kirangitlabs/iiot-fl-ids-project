"""One-round FedProx smoke run on a small sample of the real processed data.

Purpose
-------
Answer one question cheaply: *does the FedProx path actually run end to end on
this machine and produce artifacts?* It is **not** an experiment and its numbers
mean nothing — it trains on a few hundred rows per class for a single round.

What it does
------------
  1. Loads ``configs/config.yaml`` and seeds every RNG (SDS Section 12).
  2. Reads the processed dataset and the persisted train/test index arrays.
  3. Draws a small stratified sample of the TRAINING rows and of the TEST rows,
     writes them as a mini processed Parquet, and writes matching index arrays
     plus copies of ``feature_names.pkl`` / ``label_encoder.pkl`` /
     ``class_mapping.json`` into a self-contained sample folder.
  4. Rewrites only ``paths.*``, ``federated.num_rounds``, ``federated.
     num_clients`` and ``federated.proximal_mu`` in a deep copy of the config —
     the model architecture, batch size, loss and class weighting stay at their
     production values, so the smoke run exercises the real code path.
  5. Calls the single production orchestrator
     ``src.federated.server_app.run_federated_simulation`` with an isolated
     ``run_dir``, so nothing under ``outputs/models`` or ``outputs/results`` is
     touched.

Outputs (all under the run directory, never the canonical paths)::

    <run_dir>/sample/     mini parquet + artifacts used by this run
    <run_dir>/models/     federated_global_model.h5, summary, architecture PNG
    <run_dir>/results/    federated_history.csv, federated_training_time.txt
    <run_dir>/smoke_manifest.json

Usage:
    python experiments/run_federated_smoke.py
    python experiments/run_federated_smoke.py --mu 0.0
    python experiments/run_federated_smoke.py --rows-per-class 100 --rounds 1
"""

import argparse
import copy
import json
import os
import pickle
import shutil
import sys
import time
from datetime import datetime

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy
import pandas

from src.federated.server_app import run_federated_simulation
from src.utils.config_loader import load_config
from src.utils.dataio import read_processed, write_processed
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed


def _parse_args(argv: list = None) -> argparse.Namespace:
    """Parse smoke-run options."""
    parser = argparse.ArgumentParser(
        description=(
            "One-round federated smoke run on a small stratified sample. "
            "Writes only to an isolated run directory."
        )
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help=(
            "Override federated.proximal_mu. 0.0 is exactly FedAvg. Defaults "
            "to the config value."
        ),
    )
    parser.add_argument(
        "--rows-per-class",
        type=int,
        default=200,
        help="Training rows sampled per class (default: 200).",
    )
    parser.add_argument(
        "--test-rows-per-class",
        type=int,
        default=50,
        help="Test rows sampled per class (default: 50).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Federated rounds (default: 1 — this is a smoke run).",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=None,
        help="Number of clients (default: config value).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output folder (default: outputs/runs/fedprox_smoke_<ts>_mu<mu>).",
    )
    return parser.parse_args(argv)


def _sample_per_class(
    frame: pandas.DataFrame,
    per_class: int,
    seed: int,
) -> pandas.DataFrame:
    """Draw up to ``per_class`` rows of every class, keeping all 15 classes.

    Args:
        frame: The source split (train or test).
        per_class: Target rows per class; capped at the class's own size so a
            rare class is never dropped by oversampling.
        seed: Sampling seed.

    Returns:
        pandas.DataFrame: A stratified sample with the original index.
    """
    sampled = (
        frame.groupby("label", group_keys=False)
        .apply(
            lambda group: group.sample(
                n=min(per_class, len(group)), random_state=seed
            )
        )
    )
    return sampled


def _write_sample_dataset(
    config: dict,
    sample_dir: str,
    rows_per_class: int,
    test_rows_per_class: int,
) -> dict:
    """Write a self-contained mini dataset plus the artifacts it needs.

    The mini frame is re-indexed so the training rows occupy ``0..n_train-1``
    and the test rows ``n_train..N-1``. The persisted index arrays say exactly
    that, which is the same contract ``run_preprocessing_pipeline`` produces.

    Args:
        config: The loaded production config (read-only here).
        sample_dir: Destination folder for the mini parquet and artifacts.
        rows_per_class: Training rows to sample per class.
        test_rows_per_class: Test rows to sample per class.

    Returns:
        dict: Counts and class coverage, for the manifest and the log.
    """
    os.makedirs(sample_dir, exist_ok=True)

    processed_path = os.path.join(
        config["paths"]["processed_data_dir"],
        config["paths"]["processed_data_file"],
    )
    frame = read_processed(processed_path)

    artifacts_dir = config["paths"]["artifacts_dir"]
    with open(
        os.path.join(artifacts_dir, "train_indices.pkl"), "rb"
    ) as handle:
        train_indices = pickle.load(handle)
    with open(os.path.join(artifacts_dir, "test_indices.pkl"), "rb") as handle:
        test_indices = pickle.load(handle)

    train_sample = _sample_per_class(
        frame.loc[train_indices], rows_per_class, config["seed"]
    )
    test_sample = _sample_per_class(
        frame.loc[test_indices], test_rows_per_class, config["seed"]
    )

    mini_frame = pandas.concat(
        [train_sample, test_sample], ignore_index=True
    )

    mini_train_indices = numpy.arange(len(train_sample), dtype=numpy.int64)
    mini_test_indices = numpy.arange(
        len(train_sample), len(mini_frame), dtype=numpy.int64
    )

    write_processed(
        mini_frame, os.path.join(sample_dir, "edge_iiotset_smoke.parquet")
    )

    with open(
        os.path.join(sample_dir, "train_indices.pkl"), "wb"
    ) as handle:
        pickle.dump(mini_train_indices, handle)
    with open(os.path.join(sample_dir, "test_indices.pkl"), "wb") as handle:
        pickle.dump(mini_test_indices, handle)

    # Phase 3 shared split for the mini dataset, same helper and config
    # fraction/seed as production (validation rows are removed from the
    # mini training rows before partitioning).
    from src.utils.splits import make_stratified_validation_split

    dataset_config = config.get("dataset") or {}
    mini_final, mini_validation = make_stratified_validation_split(
        mini_train_indices,
        mini_frame.loc[mini_train_indices, "label"].to_numpy(),
        float(dataset_config.get("validation_fraction", 0.2)),
        int(dataset_config.get("validation_seed", config["seed"])),
    )
    with open(
        os.path.join(sample_dir, "train_final_indices.pkl"), "wb"
    ) as handle:
        pickle.dump(mini_final, handle)
    with open(
        os.path.join(sample_dir, "validation_indices.pkl"), "wb"
    ) as handle:
        pickle.dump(mini_validation, handle)

    # The fitted preprocessing must be the production one: re-fitting an
    # encoder on 3k rows would make this a different pipeline, not a smoke run
    # of the real one.
    for filename in (
        "feature_names.pkl",
        "label_encoder.pkl",
        "class_mapping.json",
    ):
        shutil.copy2(
            os.path.join(artifacts_dir, filename),
            os.path.join(sample_dir, filename),
        )

    return {
        "train_rows": int(len(train_sample)),
        "final_train_rows": int(len(mini_final)),
        "validation_rows": int(len(mini_validation)),
        "test_rows": int(len(test_sample)),
        "train_classes": int(train_sample["label"].nunique()),
        "test_classes": int(test_sample["label"].nunique()),
        "total_classes": int(len(frame["label"].unique())),
    }


def main(argv: list = None) -> dict:
    """Run the smoke test and return its manifest.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        dict: The manifest written to ``<run_dir>/smoke_manifest.json``.
    """
    args = _parse_args(argv)

    config = load_config("configs/config.yaml")

    if args.mu is not None:
        if args.mu < 0.0:
            raise ValueError(f"--mu must be >= 0, received {args.mu}")
        config["federated"]["proximal_mu"] = args.mu

    proximal_mu = float(config["federated"].get("proximal_mu", 0.0))
    if args.clients is not None:
        if args.clients < 1:
            raise ValueError("--clients must be >= 1")
        config["federated"]["num_clients"] = args.clients

    num_clients = int(config["federated"]["num_clients"])

    # Step 0: Set global seed — must be first executable statement (SDS §12)
    set_global_seed(config["seed"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or os.path.join(
        "outputs", "runs", f"fedprox_smoke_{timestamp}_mu{proximal_mu:g}"
    )

    logger = get_logger("federated_training", config["paths"]["logs_dir"])
    script_start = time.time()

    logger.info(
        "experiments/run_federated_smoke.py starting — SMOKE RUN, numbers are "
        "not meaningful | rows/class=%d test/class=%d rounds=%d clients=%d "
        "proximal_mu=%s run_dir=%s",
        args.rows_per_class,
        args.test_rows_per_class,
        args.rounds,
        num_clients,
        proximal_mu,
        run_dir,
    )

    sample_dir = os.path.join(run_dir, "sample")
    sample_summary = _write_sample_dataset(
        config,
        sample_dir,
        args.rows_per_class,
        args.test_rows_per_class,
    )
    logger.info(
        "Mini dataset written to '%s' — train=%d rows/%d classes, test=%d "
        "rows/%d classes (dataset has %d classes).",
        sample_dir,
        sample_summary["train_rows"],
        sample_summary["train_classes"],
        sample_summary["test_rows"],
        sample_summary["test_classes"],
        sample_summary["total_classes"],
    )

    # Only the sampling inputs change. Architecture, batch size, loss, class
    # weighting, and the shared validation split stay at production values.
    smoke_config = copy.deepcopy(config)
    smoke_config["paths"]["processed_data_dir"] = sample_dir
    smoke_config["paths"]["processed_data_file"] = (
        "edge_iiotset_smoke.parquet"
    )
    smoke_config["paths"]["artifacts_dir"] = sample_dir
    smoke_config["federated"]["num_rounds"] = int(args.rounds)
    smoke_config["federated"]["min_available_clients"] = num_clients
    smoke_config["federated"]["min_fit_clients"] = num_clients
    smoke_config["federated"]["min_evaluate_clients"] = num_clients
    # The run directory is passed explicitly; never let a stale config value
    # redirect the artifacts.
    smoke_config["federated"]["run_dir"] = ""

    run_federated_simulation(smoke_config, logger, run_dir=run_dir)

    elapsed = time.time() - script_start
    manifest = {
        "kind": "fedprox_smoke",
        "agent_note": (
            "Single-round run on a small stratified sample. Metrics are "
            "diagnostic only and must not be reported as results."
        ),
        "timestamp": timestamp,
        "run_dir": run_dir,
        "proximal_mu": proximal_mu,
        "proximal_mode": (
            "FedAvg-equivalent" if proximal_mu == 0.0 else "FedProx"
        ),
        "num_rounds": int(args.rounds),
        "num_clients": num_clients,
        "local_epochs": config["federated"]["local_epochs"],
        "batch_size": config["training"]["batch_size"],
        "seed": config["seed"],
        "dataset": sample_summary,
        "wall_clock_seconds": round(elapsed, 2),
        "artifacts": {
            "model": os.path.join(run_dir, "models", "federated_global_model.h5"),
            "history": os.path.join(run_dir, "results", "federated_history.csv"),
        },
    }

    manifest_path = os.path.join(run_dir, "smoke_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    logger.info(
        "SMOKE RUN COMPLETE — manifest at '%s'. Canonical outputs/models and "
        "outputs/results were not modified.",
        manifest_path,
    )

    return manifest


if __name__ == "__main__":
    manifest_result = main()
    print(json.dumps(manifest_result, indent=2))
