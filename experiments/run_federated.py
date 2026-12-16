"""Federated training entry point for the IIoT Federated IDS project.

Orchestration script that:
  1. Loads config via the authoritative config loader.
  2. Sets the global random seed (first executable step — SDS Section 12).
  3. Constructs the "federated_training" logger (SDS Section 13's fixed
     logger-name table) and passes it down into the federated server module.
  4. Calls run_federated_simulation(config, logger, run_dir=...) to run the
     simulation and persist all federated artifacts (SDS Section 14.6).

This script introduces no simulation logic of its own — it is a thin
orchestrator. The single simulation entry point in the project is
``src.federated.server_app.run_federated_simulation``; no second one exists.

Run isolation
-------------
By default every run writes into its own timestamped folder::

    outputs/runs/federated_<YYYYmmdd_HHMMSS>_mu<proximal_mu>/models
    outputs/runs/federated_<YYYYmmdd_HHMMSS>_mu<proximal_mu>/results

so a new algorithm (for example FedProx) cannot overwrite the shipped
artifacts in ``outputs/models`` / ``outputs/results``. Pass ``--canonical`` to
write those documented production paths instead (this overwrites them), which
is what ``experiments/run_evaluation.py`` reads.

Usage:
    python experiments/run_federated.py
    python experiments/run_federated.py --mu 0.0
    python experiments/run_federated.py --run-dir outputs/runs/my_run
    python experiments/run_federated.py --canonical

Dependencies:
    src.utils.config_loader, src.utils.seed, src.utils.logger,
    src.federated.server_app.
"""

import argparse
import os
import sys
import time
from datetime import datetime

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.architectures import ARCHITECTURES
from src.utils.config_loader import load_config
from src.utils.seed import set_global_seed
from src.utils.logger import get_logger
from src.federated.server_app import run_federated_simulation


def _default_run_dir(proximal_mu: float) -> str:
    """Return a fresh timestamped run directory for this run.

    Args:
        proximal_mu: The FedProx coefficient, included in the folder name so
            FedAvg (mu=0) and FedProx runs are distinguishable at a glance.

    Returns:
        str: Path such as ``outputs/runs/federated_20261205_140102_mu0.01``.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(
        "outputs", "runs", f"federated_{timestamp}_mu{proximal_mu:g}"
    )


def main(argv: list = None) -> None:
    """Entry point: seed, load config, run the federated simulation.

    Purpose:
        Wire the production config, the global seed, and the
        ``federated_training`` logger into ``run_federated_simulation``.
        Production federated values are used exactly as configured
        (``num_clients=2``, ``num_rounds=5``, ``local_epochs=1``) unless
        ``--mu`` overrides the FedProx coefficient.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        None

    Raises:
        Propagates any exception from ``run_federated_simulation`` after
        logging the full traceback at ERROR level.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the federated simulation. Writes to a fresh timestamped run "
            "folder unless --canonical or --run-dir is given."
        )
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help=(
            "Override federated.proximal_mu for this run. 0.0 is exactly "
            "FedAvg; the config default is used when omitted."
        ),
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Isolated output folder for this run's models/ and results/. "
            "Defaults to outputs/runs/federated_<timestamp>_mu<value>."
        ),
    )
    parser.add_argument(
        "--canonical",
        action="store_true",
        help=(
            "Write the canonical paths.models_dir / paths.results_dir instead "
            "of a run folder. This OVERWRITES the shipped federated artifacts."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=list(ARCHITECTURES),
        default="cnn_gru",
        help="Architecture for clients and global model (default: cnn_gru).",
    )
    args = parser.parse_args(argv)

    config = load_config("configs/config.yaml")

    if args.mu is not None:
        if args.mu < 0.0:
            parser.error("--mu must be >= 0")
        config["federated"]["proximal_mu"] = args.mu

    proximal_mu = float(config["federated"].get("proximal_mu", 0.0))

    if args.canonical and args.run_dir:
        parser.error("--canonical and --run-dir are mutually exclusive")

    if args.canonical:
        run_dir = None
    else:
        run_dir = args.run_dir or _default_run_dir(proximal_mu)

    # Step 0: Set global seed — must be first executable statement (SDS §12)
    set_global_seed(config["seed"])

    logger = get_logger("federated_training", config["paths"]["logs_dir"])
    script_start = time.time()

    logger.info(
        "experiments/run_federated.py started — seed=%s | num_clients=%s | "
        "num_rounds=%s | local_epochs=%s | proximal_mu=%s | run_dir=%s",
        config["seed"],
        config["federated"]["num_clients"],
        config["federated"]["num_rounds"],
        config["federated"]["local_epochs"],
        proximal_mu,
        run_dir or "canonical (outputs/models + outputs/results)",
    )

    try:
        run_federated_simulation(
            config, logger, run_dir=run_dir, architecture=args.architecture
        )
    except Exception:
        logger.error(
            "run_federated.py failed — full traceback:", exc_info=True
        )
        raise

    elapsed = time.time() - script_start
    logger.info(
        "experiments/run_federated.py complete — total wall-clock: "
        "%.2f seconds",
        elapsed,
    )
    if run_dir:
        logger.info(
            "Artifacts are in '%s'. The canonical outputs/models and "
            "outputs/results were NOT touched; point experiments/"
            "run_evaluation.py at this run (or re-run with --canonical) to "
            "evaluate it.",
            run_dir,
        )


if __name__ == "__main__":
    main()
