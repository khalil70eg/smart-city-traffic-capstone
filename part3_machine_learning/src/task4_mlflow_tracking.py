"""Task 4 (advanced technique: MLflow) and Task 6.1/6.2 (model versioning + experiment tracking).

* Hyper-parameter sweeps for the gradient-boosting models; every trial is an MLflow run with
  parameters and chronological-validation metrics (the test set is never used for selection).
* Three versions of each model (baseline -> random forest -> tuned boosting) are registered in the
  MLflow Model Registry; the version with the best validation score gets the `champion` alias.
* The champion models are exported for the API, together with a model card.
Run from part3_machine_learning:  python -m src.task4_mlflow_tracking
"""
import itertools
import json
import logging
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data_prep import FEATURE_COLUMNS, prepare_datasets
from .logging_config import setup_logging
from .metrics import classification_metrics, regression_metrics
from .tracking import init_tracking, log_sklearn_run

logger = logging.getLogger(__name__)
RS = config.RANDOM_STATE
VALIDATION_FRACTION = 0.15

REG_GRID = {"learning_rate": [0.05, 0.1], "max_iter": [200, 400], "max_leaf_nodes": [31, 63]}
CLF_GRID = {"learning_rate": [0.05, 0.1], "max_iter": [150, 300], "max_depth": [None, 6]}


def _grid(space):
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def _split_validation(train: pd.DataFrame):
    cut = int(len(train) * (1 - VALIDATION_FRACTION))
    return train.iloc[:cut], train.iloc[cut:]


def sweep(experiment, space, make_model, fit_df, val_df, target, task):
    """Run one MLflow run per parameter combination; return the best params by validation score."""
    init_tracking(experiment)
    X_fit, X_val = fit_df[FEATURE_COLUMNS], val_df[FEATURE_COLUMNS]
    best_score, best_params = None, None
    for params in _grid(space):
        with mlflow.start_run(run_name="trial_" + "_".join(f"{k}={v}" for k, v in params.items())):
            model = make_model(**params).fit(X_fit, fit_df[target])
            if task == "regression":
                m = {f"val_{k}": v for k, v in regression_metrics(val_df[target], model.predict(X_val)).items()}
                score = -m["val_mae"]
            else:
                proba = model.predict_proba(X_val)[:, 1]
                m = {f"val_{k}": v for k, v in
                     classification_metrics(val_df[target], (proba >= 0.5).astype(int), proba).items()}
                score = m["val_f1"]
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(m)
            mlflow.set_tags({"task": "4", "stage": "tuning"})
            logger.info("%s trial %s -> %s", experiment, params,
                        {k: round(v, 3) for k, v in m.items() if k in ("val_mae", "val_f1")})
        if best_score is None or score > best_score:
            best_score, best_params = score, params
    logger.info("%s best params: %s", experiment, best_params)
    return best_params


def register_versions(task, candidates, registered_name, experiment, fit_df, val_df, train, test, target):
    """Train candidates (validation score for selection, refit on full train for test metrics) and register them."""
    rows = []
    for version_label, (name, model) in candidates.items():
        val_model = clone(model).fit(fit_df[FEATURE_COLUMNS], fit_df[target])
        final = clone(model).fit(train[FEATURE_COLUMNS], train[target])
        if task == "regression":
            val_m = regression_metrics(val_df[target], val_model.predict(val_df[FEATURE_COLUMNS]))
            test_m = regression_metrics(test[target], final.predict(test[FEATURE_COLUMNS]))
            selection = -val_m["mae"]
        else:
            vp = val_model.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
            val_m = classification_metrics(val_df[target], (vp >= 0.5).astype(int), vp)
            tp = final.predict_proba(test[FEATURE_COLUMNS])[:, 1]
            test_m = classification_metrics(test[target], (tp >= 0.5).astype(int), tp)
            selection = val_m["f1"]
        metrics = {**{f"val_{k}": v for k, v in val_m.items()}, **{f"test_{k}": v for k, v in test_m.items()}}
        run_id, version = log_sklearn_run(
            experiment, f"{version_label}_{name}", final, {"model": name, "version_label": version_label},
            metrics, train[FEATURE_COLUMNS], tags={"task": "6", "stage": "versioning"},
            registered_name=registered_name)
        rows.append({"registered_model": registered_name, "version_label": version_label, "mlflow_version": version,
                     "algorithm": name, "run_id": run_id, "selection_score": selection,
                     **{f"val_{k}": round(v, 4) for k, v in val_m.items()},
                     **{f"test_{k}": round(v, 4) for k, v in test_m.items()}, "_model": final})
    champion = max(rows, key=lambda r: r["selection_score"])
    client = MlflowClient()
    client.set_registered_model_alias(registered_name, "champion", str(champion["mlflow_version"]))
    logger.info("%s: champion is version %s (%s, selected on validation)", registered_name,
                champion["mlflow_version"], champion["algorithm"])
    for r in rows:
        r["is_champion"] = r is champion
    return rows, champion


def _simple_params(model) -> dict:
    """Scalar hyper-parameters of the final estimator (for the model card)."""
    estimator = model[-1] if hasattr(model, "steps") else model
    return {k: v for k, v in estimator.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}


def write_versions_markdown(reg_rows, clf_rows) -> None:
    """Task 6.1: human-readable model version log (generated from the registry results)."""
    lines = ["# Model versions (Task 6.1)", "",
             "Generated by `src/task4_mlflow_tracking.py`. Validation = last 15% of the training period; "
             "test = held-out final ~11 months. Champions are chosen on **validation** only.", "",
             f"## Regression: `{config.REGISTERED_REGRESSOR}`", "",
             "| Version | Algorithm | Val MAE | Test MAE | Test RMSE | Test R2 | Champion |", "|---|---|---|---|---|---|---|"]
    for r in reg_rows:
        lines.append(f"| {r['mlflow_version']} | {r['algorithm']} | {r['val_mae']:.1f} | {r['test_mae']:.1f} | "
                     f"{r['test_rmse']:.1f} | {r['test_r2']:.3f} | {'yes' if r['is_champion'] else ''} |")
    lines += ["", f"## Classification (proxy high-risk): `{config.REGISTERED_CLASSIFIER}`", "",
              "| Version | Algorithm | Val F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC AUC | Champion |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in clf_rows:
        lines.append(f"| {r['mlflow_version']} | {r['algorithm']} | {r['val_f1']:.3f} | {r['test_accuracy']:.3f} | "
                     f"{r['test_precision']:.3f} | {r['test_recall']:.3f} | {r['test_f1']:.3f} | "
                     f"{r['test_roc_auc']:.3f} | {'yes' if r['is_champion'] else ''} |")
    lines += ["", "Each version links to an MLflow run (see `outputs/tables/task6_model_versions.csv` for run ids). "
              "The `champion` alias in the MLflow Model Registry points at the version served by the API."]
    (config.REPORTS_DIR / "model_versions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", config.REPORTS_DIR / "model_versions.md")


def main() -> None:
    setup_logging("task4_mlflow_tracking")
    config.ensure_dirs()
    data = prepare_datasets()
    train, test = data["train"], data["test"]
    fit_df, val_df = _split_validation(train)
    logger.info("Tuning on %d rows, validating on %d later rows", len(fit_df), len(val_df))

    best_reg = sweep("task4-regression-tuning", REG_GRID,
                     lambda **p: HistGradientBoostingRegressor(random_state=RS, **p), fit_df, val_df,
                     "traffic_volume", "regression")
    best_clf = sweep("task4-classification-tuning", CLF_GRID,
                     lambda **p: HistGradientBoostingClassifier(class_weight="balanced", random_state=RS, **p),
                     fit_df, val_df, "high_risk", "classification")

    reg_candidates = {
        "v1": ("linear_regression", make_pipeline(StandardScaler(), LinearRegression())),
        "v2": ("random_forest", RandomForestRegressor(n_estimators=100, min_samples_leaf=15, n_jobs=-1, random_state=RS)),
        "v3": ("tuned_hist_gradient_boosting", HistGradientBoostingRegressor(random_state=RS, **best_reg)),
    }
    clf_candidates = {
        "v1": ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
        "v2": ("random_forest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced_subsample",
                                                       n_jobs=-1, random_state=RS)),
        "v3": ("tuned_hist_gradient_boosting", HistGradientBoostingClassifier(class_weight="balanced", random_state=RS, **best_clf)),
    }
    reg_rows, reg_champion = register_versions("regression", reg_candidates, config.REGISTERED_REGRESSOR,
                                               "task6-model-versions-regression", fit_df, val_df, train, test,
                                               "traffic_volume")
    clf_rows, clf_champion = register_versions("classification", clf_candidates, config.REGISTERED_CLASSIFIER,
                                               "task6-model-versions-classification", fit_df, val_df, train, test,
                                               "high_risk")

    joblib.dump(reg_champion["_model"], config.MODELS_DIR / "champion_regressor.joblib")
    joblib.dump(clf_champion["_model"], config.MODELS_DIR / "champion_classifier.joblib")
    logger.info("Saved champion models to %s", config.MODELS_DIR)

    versions = pd.DataFrame([{k: v for k, v in r.items() if k != "_model"} for r in reg_rows + clf_rows])
    versions.to_csv(config.TABLES_DIR / "task6_model_versions.csv", index=False)
    write_versions_markdown(reg_rows, clf_rows)

    card = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_columns": FEATURE_COLUMNS,
        "congestion_thresholds": data["thresholds"],
        "regressor": {"registered_name": config.REGISTERED_REGRESSOR, "version": reg_champion["mlflow_version"],
                      "algorithm": reg_champion["algorithm"], "params": _simple_params(reg_champion["_model"]),
                      "tuned_boosting_params": best_reg,
                      "test_mae": reg_champion["test_mae"], "test_r2": reg_champion["test_r2"],
                      "val_mae": reg_champion["val_mae"]},
        "classifier": {"registered_name": config.REGISTERED_CLASSIFIER, "version": clf_champion["mlflow_version"],
                       "algorithm": clf_champion["algorithm"], "params": _simple_params(clf_champion["_model"]),
                       "tuned_boosting_params": best_clf,
                       "test_f1": clf_champion["test_f1"], "test_roc_auc": clf_champion["test_roc_auc"]},
        "label_note": "high_risk is a documented PROXY (high/severe congestion + severe or low-visibility weather); "
                      "it is not a real accident label.",
    }
    (config.MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    logger.info("Task 4 / 6.1 / 6.2 complete")


if __name__ == "__main__":
    main()
