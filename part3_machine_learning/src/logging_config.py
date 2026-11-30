"""Logging setup. Entry-point scripts call setup_logging(); modules use logging.getLogger(__name__)."""
import logging
import sys

from .config import LOGS_DIR

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging(log_name: str = "part3", level: int = logging.INFO) -> None:
    """Send INFO+ messages to the console and to logs/<log_name>.log."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    formatter = logging.Formatter(_FORMAT)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(LOGS_DIR / f"{log_name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)

    # Third-party libraries are chatty at INFO
    for noisy in ("PIL", "numba", "urllib3", "alembic", "git", "mlflow", "absl"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
