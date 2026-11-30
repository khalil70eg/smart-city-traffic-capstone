"""Run the whole Part 3 pipeline in order.

    python run_all.py            # fresh run: clears mlruns/, models/, outputs/ first
    python run_all.py --keep     # keep previous MLflow history (model versions keep increasing)
"""
import argparse
import logging
import shutil
import subprocess
import sys
import time

from src import config
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)

STEPS = [
    ("Task 1  supervised models", "src.task1_supervised"),
    ("Task 2  unsupervised learning", "src.task2_unsupervised"),
    ("Task 3  LSTM + SHAP", "src.task3_deep_learning"),
    ("Task 4/6.1/6.2  MLflow tuning, registry, champions", "src.task4_mlflow_tracking"),
    ("Task 5  recommendation engine", "src.task5_recommender"),
    ("Task 6.4/6.5  monitoring and alerting", "src.task6_monitoring"),
    ("Task 7  fairness analysis", "src.task7_fairness"),
    ("Interactive results dashboard", "src.results_dashboard"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="do not clear previous MLflow runs and outputs")
    args = parser.parse_args()
    if not args.keep:
        for path in (config.MLRUNS_DIR, config.MODELS_DIR, config.OUTPUTS_DIR, config.LOGS_DIR):
            shutil.rmtree(path, ignore_errors=True)
    config.ensure_dirs()
    setup_logging("run_all")
    if not args.keep:
        logger.info("Cleared previous artefacts")
    for title, module in STEPS:
        start = time.time()
        logger.info("=== %s ===", title)
        result = subprocess.run([sys.executable, "-m", module], cwd=config.PART3_DIR)
        if result.returncode != 0:
            logger.error("Step '%s' failed with exit code %d", title, result.returncode)
            sys.exit(result.returncode)
        logger.info("Finished '%s' in %.0fs", title, time.time() - start)
    logger.info("All steps complete. Start the API with: uvicorn src.api_app:app --port 8000")


if __name__ == "__main__":
    main()
