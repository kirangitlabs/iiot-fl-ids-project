"""Build the comparison table and fixed graph set from saved run folders.

Usage:
    python experiments/compare_models.py --seed 42

Reads ``outputs/runs/*/metrics.json`` only. Writes the metrics table (CSV,
Markdown and highlighted HTML) and the fixed graphs to
``outputs/comparison/``. Missing runs are reported as "not run".
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config_loader import load_config
from src.models.registry import DISPLAY_NAMES
from src.evaluation.compare_models import run_comparison


def main() -> None:
    """Parse arguments and run the comparison."""
    parser = argparse.ArgumentParser(
        description="Compare the six SecureNet-IIoT results."
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config("configs/config.yaml")
    experiment = config["experiment"]
    seed = int(args.seed if args.seed is not None else experiment["main_seed"])
    runs_dir = args.runs_dir or experiment["runs_dir"]
    output_dir = args.output_dir or experiment["comparison_dir"]

    result = run_comparison(runs_dir, output_dir, seed=seed)

    print(f"Seed: {seed}")
    print("Runs found:", ", ".join(result["runs_found"]) or "none")
    if result["missing"]:
        print(
            "Not run:",
            ", ".join(DISPLAY_NAMES[name] for name in result["missing"]),
        )
    print()
    print(result["table"][
        ["Result", "Training", "accuracy", "f1_macro", "f1_weighted",
         "training_time_seconds"]
    ].to_string(index=False))
    print()
    print(f"Table and graphs written to: {output_dir}")


if __name__ == "__main__":
    main()
