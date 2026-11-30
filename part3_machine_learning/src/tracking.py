"""Thin MLflow helpers: local file-based tracking store inside part3_machine_learning/mlruns."""
import logging
import os
from typing import Dict, Optional

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from . import config  # noqa: E402

logger = logging.getLogger(__name__)


def init_tracking(experiment_name: str) -> None:
    config.MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLRUNS_DIR.as_uri())
    mlflow.set_experiment(experiment_name)


def log_sklearn_run(experiment: str, run_name: str, model, params: Dict, metrics: Dict[str, float],
                    X_example, tags: Optional[Dict[str, str]] = None,
                    registered_name: Optional[str] = None, log_model: bool = True):
    """Log one training run (params, metrics, model + signature) and optionally register a model version.

    Set log_model=False to track only parameters and metrics (keeps the MLflow store small).
    Returns (run_id, registered_model_version or None).
    """
    init_tracking(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        version = None
        if log_model:
            example = X_example.head(5).astype("float64")  # float schema tolerates missing values at inference
            signature = infer_signature(example, model.predict(example))
            info = mlflow.sklearn.log_model(model, name="model", signature=signature, input_example=example,
                                            registered_model_name=registered_name)
            version = getattr(info, "registered_model_version", None)
        logger.info("MLflow run '%s' logged in experiment '%s' (run_id=%s)", run_name, experiment, run.info.run_id)
        return run.info.run_id, version
