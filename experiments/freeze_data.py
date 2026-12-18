"""Freeze the shared data split and class weights for the model comparison.

Usage:
    python experiments/freeze_data.py

Reads the existing preprocessing artifacts (train/test indices, label encoder,
class mapping) and the processed dataset, then writes ``val_indices.pkl``,
``train_fit_indices.pkl``, ``class_weights.json`` and ``split_summary.json``
to ``outputs/artifacts/``. Every model in the five-model comparison reads
these files.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config_loader import load_config
from src.utils.seed import set_global_seed
from src.utils.logger import get_logger
from src.preprocessing.freeze_split import freeze_split


def main() -> None:
    """Entry point: seed, load config, freeze the split and class weights."""
    config = load_config("configs/config.yaml")
    set_global_seed(config["seed"])

    logger = get_logger("freeze_data", config["paths"]["logs_dir"])
    started = time.time()
    logger.info("experiments/freeze_data.py started — seed=%s", config["seed"])
    try:
        summary = freeze_split(config, logger)
        logger.info(
            "Split frozen — train=%d | validation=%d | test=%d | classes=%d",
            summary["train_rows"],
            summary["validation_rows"],
            summary["test_rows"],
            summary["num_classes"],
        )
    except Exception:
        logger.error("freeze_data failed — full traceback:", exc_info=True)
        raise
    logger.info(
        "experiments/freeze_data.py complete — %.2f seconds",
        time.time() - started,
    )


if __name__ == "__main__":
    main()
