"""Task 1: supervised models.

Regression (traffic_volume) and classification (proxy `high_risk`) share one feature set.
Each task trains a simple baseline plus two tree ensembles; everything is logged to MLflow.
Run from part3_machine_learning:  python -m src.task1_supervised
"""
import logging

import joblib
import matplotlib
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data_prep import FEATURE_COLUMNS, prepare_datasets
from .logging_config import setup_logging
from .metrics import classification_metrics, regression_metrics
from .tracking import log_sklearn_run

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

RS = config.RANDOM_STATE


def regression_models():
    return {
        "Linear Regression (baseline)": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=15, n_jobs=-1, random_state=RS),
        "Gradient Boosting (HistGB)": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=RS),
    }


def classification_models():
    return {
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=RS),
        "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                                     class_weight="balanced", random_state=RS),
    }


def _slug(name: str) -> str:
    return name.split(" (")[0].lower().replace(" ", "_")


def run_regression(train, test) -> pd.DataFrame:
    X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
    rows, predictions = [], {}
    for name, model in regression_models().items():
        model.fit(X_train, train["traffic_volume"])
        pred = model.predict(X_test)
        m = regression_metrics(test["traffic_volume"], pred)
        rows.append({"model": name, **m})
        predictions[name] = pred
        joblib.dump(model, config.MODELS_DIR / f"task1_regressor_{_slug(name)}.joblib")
        log_sklearn_run("task1-regression", name, model, {"model": name, "n_features": len(FEATURE_COLUMNS)},
                        m, X_train, tags={"task": "1", "target": "traffic_volume"}, log_model=False)
        logger.info("Regression | %-30s MAE=%.1f RMSE=%.1f R2=%.3f", name, m["mae"], m["rmse"], m["r2"])
    results = pd.DataFrame(rows)
    results.to_csv(config.TABLES_DIR / "task1_regression_metrics.csv", index=False)

    best = results.sort_values("mae").iloc[0]["model"]
    window = test.iloc[: 24 * 7]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(window["date_time"], window["traffic_volume"], label="Actual", color="black", linewidth=1.5)
    for name, pred in predictions.items():
        ax.plot(window["date_time"], pred[: len(window)], label=name, linewidth=1, alpha=0.8)
    ax.set(title="Traffic volume: actual vs predicted (first 7 test days)", ylabel="vehicles / hour")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task1_regression_actual_vs_predicted.png", dpi=130)
    plt.close(fig)
    logger.info("Best regressor on test MAE: %s", best)
    return results


def run_classification(train, test) -> pd.DataFrame:
    X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
    y_train, y_test = train["high_risk"], test["high_risk"]
    rows, fitted = [], {}
    for name, model in classification_models().items():
        model.fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        pred = (score >= 0.5).astype(int)
        m = classification_metrics(y_test, pred, score)
        rows.append({"model": name, **m})
        fitted[name] = (model, pred, score)
        joblib.dump(model, config.MODELS_DIR / f"task1_classifier_{_slug(name)}.joblib")
        log_sklearn_run("task1-classification", name, model, {"model": name, "threshold": 0.5,
                                                              "n_features": len(FEATURE_COLUMNS)},
                        m, X_train, tags={"task": "1", "target": "high_risk_proxy"}, log_model=False)
        logger.info("Classification | %-30s acc=%.3f prec=%.3f rec=%.3f f1=%.3f auc=%.3f", name,
                    m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"])
    results = pd.DataFrame(rows)
    results.to_csv(config.TABLES_DIR / "task1_classification_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    best = results.sort_values("f1").iloc[-1]["model"]
    for name, (model, pred, score) in fitted.items():
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=axes[0])
    axes[0].set_title("ROC curves (proxy high_risk)")
    ConfusionMatrixDisplay.from_predictions(y_test, fitted[best][1], ax=axes[1], colorbar=False)
    axes[1].set_title(f"Confusion matrix: {best}")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task1_classification_roc_confusion.png", dpi=130)
    plt.close(fig)
    logger.info("Best classifier on test F1: %s", best)
    return results


def main() -> None:
    setup_logging("task1_supervised")
    config.ensure_dirs()
    data = prepare_datasets()
    run_regression(data["train"], data["test"])
    run_classification(data["train"], data["test"])
    logger.info("Task 1 complete")


if __name__ == "__main__":
    main()
