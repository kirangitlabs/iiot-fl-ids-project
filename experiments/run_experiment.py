"""One shared Phase 3 experiment script for all five architectures.

Centralized comparison (ANN, 1D-CNN, LSTM, CNN-LSTM, CNN-GRU) and the
two federated CNN-GRU runs differ only in architecture (and, for
federated, in ``--mu``). Config, the shared validation split, the
shared balanced class weights, and the run bundle are identical.

Every run writes to a NEW timestamped folder::

    outputs/runs/<mode>_<architecture>_<YYYYmmdd_HHMMSS>[_mu<mu>]/

containing ``run_manifest.json`` (config, commit hash, versions,
counts, class weights, training time), ``models/``, and ``results/``
(history, metrics.json, classification report, confusion matrix,
training time, latency inside metrics.json). Canonical
``outputs/models`` / ``outputs/results`` artifacts are never touched.

Usage (PowerShell, from the project root):
    .\\.venv\\Scripts\\python.exe experiments/run_experiment.py --mode centralized --architecture ann
    .\\.venv\\Scripts\\python.exe experiments/run_experiment.py --mode centralized --architecture cnn_gru
    .\\.venv\\Scripts\\python.exe experiments/run_experiment.py --mode federated --architecture cnn_gru --mu 0.0
    .\\.venv\\Scripts\\python.exe experiments/run_experiment.py --mode federated --architecture cnn_gru --mu 0.01
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.architectures import ARCHITECTURES
from src.utils.config_loader import load_config
from src.utils.run_artifacts import create_timestamped_run_dir
from src.utils.seed import set_global_seed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run one Phase 3 experiment (centralized or federated) for "
            "one architecture into a fresh timestamped run folder."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["centralized", "federated"],
        required=True,
        help="centralized comparison run, or federated simulation.",
    )
    parser.add_argument(
        "--architecture",
        choices=list(ARCHITECTURES),
        default="cnn_gru",
        help="Only this differs between compared runs (default: cnn_gru).",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help=(
            "Federated only: FedProx proximal coefficient. 0.0 is exactly "
            "FedAvg; 0.01 is the paper value. Defaults to the config value."
        ),
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Explicit run folder. Defaults to a fresh timestamped folder "
            "under outputs/runs/."
        ),
    )
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help=(
            "Timing-only: skip test-tensor preparation and the post-training "
            "test evaluation entirely (no metrics.json; history, model, and "
            "run_manifest.json are still written)."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)

    if args.mode == "federated":
        if args.mu is not None:
            if args.mu < 0.0:
                parser.error("--mu must be >= 0")
            config["federated"]["proximal_mu"] = args.mu
        proximal_mu = float(config["federated"].get("proximal_mu", 0.0))
        label = f"federated_{args.architecture}_mu{proximal_mu:g}"
    else:
        if args.mu is not None:
            parser.error("--mu only applies to --mode federated")
        label = f"centralized_{args.architecture}"

    # Step 0: Set global seed — must be first executable statement (SDS §12)
    set_global_seed(config["seed"])

    if args.run_dir:
        run_dir = args.run_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = create_timestamped_run_dir(
            os.path.join("outputs", "runs"), label
        )

    evaluate_test = not args.skip_test_eval
    print(
        f"mode={args.mode} architecture={args.architecture} "
        f"run_dir={run_dir} evaluate_test={evaluate_test}"
    )

    if args.mode == "centralized":
        from src.centralized.train_baseline import train_centralized_model
        from src.utils.logger import get_logger

        logger = get_logger(
            "centralized_training", config["paths"]["logs_dir"]
        )
        train_centralized_model(
            config,
            logger,
            architecture=args.architecture,
            run_dir=run_dir,
            evaluate_test=evaluate_test,
        )
    else:
        from src.federated.server_app import run_federated_simulation
        from src.utils.logger import get_logger

        logger = get_logger(
            "federated_training", config["paths"]["logs_dir"]
        )
        run_federated_simulation(
            config,
            logger,
            run_dir=run_dir,
            architecture=args.architecture,
            evaluate_test=evaluate_test,
        )

    print(f"Run complete — artifacts in '{run_dir}' (see run_manifest.json).")
    return run_dir


if __name__ == "__main__":
    main()
