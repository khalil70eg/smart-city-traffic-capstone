"""Task 7: quantitative evidence for the bias and fairness report.

Measures (a) data coverage gaps and (b) how the champion models' errors are distributed across
time bands, day types, weather, seasons and congestion levels on the hold-out year.
Run from part3_machine_learning:  python -m src.task7_fairness
"""
import logging

import matplotlib
import numpy as np
import pandas as pd

from . import config
from .data_prep import FEATURE_COLUMNS, load_clean_data, prepare_datasets
from .inference import load_champions
from .logging_config import setup_logging
from .task2_unsupervised import _time_of_day, _weather_group

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def add_slices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_band"] = df["hour"].map(_time_of_day).str.replace("time=", "", regex=False)
    df["day_type"] = np.where(df["is_holiday"] == 1, "Holiday", np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    df["weather_group"] = df["weather_main"].map(_weather_group).str.replace("weather=", "", regex=False)
    df["season"] = df["month"].map(SEASONS)
    return df


def coverage_tables(full: pd.DataFrame) -> pd.DataFrame:
    """Rows per year and the share of possible hourly records that are missing."""
    rows = []
    for year, g in full.groupby(full["date_time"].dt.year):
        start = max(g["date_time"].min(), pd.Timestamp(year=year, month=1, day=1))
        end = g["date_time"].max()
        possible = int((end - start) / pd.Timedelta(hours=1)) + 1
        rows.append({"year": year, "rows": len(g), "first": start.date(), "last": end.date(),
                     "missing_hours_pct": round(100 * (1 - len(g) / possible), 1)})
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "task7_coverage_by_year.csv", index=False)
    return table


def error_by_slice(test: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    test = test.assign(pred=pred, error=pred - test["traffic_volume"])
    test["abs_error"] = test["error"].abs()
    rows = []
    for slice_type in ("time_band", "day_type", "weather_group", "season"):
        for value, g in test.groupby(slice_type):
            rows.append({"slice_type": slice_type, "slice": value, "n": len(g),
                         "mean_volume": round(g["traffic_volume"].mean()), "mae": round(g["abs_error"].mean(), 1),
                         "relative_mae_pct": round(100 * g["abs_error"].sum() / g["traffic_volume"].sum(), 1),
                         "bias_mean_error": round(g["error"].mean(), 1)})
    for value, g in test.groupby("congestion_category"):
        rows.append({"slice_type": "congestion_category", "slice": value, "n": len(g),
                     "mean_volume": round(g["traffic_volume"].mean()), "mae": round(g["abs_error"].mean(), 1),
                     "relative_mae_pct": round(100 * g["abs_error"].sum() / g["traffic_volume"].sum(), 1),
                     "bias_mean_error": round(g["error"].mean(), 1)})
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "task7_regression_error_by_slice.csv", index=False)
    return table


def classifier_by_slice(test: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    test = test.assign(pred=(proba >= 0.5).astype(int))
    rows = []
    for slice_type in ("time_band", "day_type", "weather_group", "season"):
        for value, g in test.groupby(slice_type):
            tp = int(((g["pred"] == 1) & (g["high_risk"] == 1)).sum())
            fp = int(((g["pred"] == 1) & (g["high_risk"] == 0)).sum())
            fn = int(((g["pred"] == 0) & (g["high_risk"] == 1)).sum())
            rows.append({"slice_type": slice_type, "slice": value, "n": len(g), "positives": int(g["high_risk"].sum()),
                         "recall": round(tp / (tp + fn), 3) if tp + fn else np.nan,
                         "precision": round(tp / (tp + fp), 3) if tp + fp else np.nan,
                         "false_positives": fp, "false_negatives": fn})
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "task7_classification_by_slice.csv", index=False)
    return table


def main() -> None:
    setup_logging("task7_fairness")
    config.ensure_dirs()
    data = prepare_datasets()
    train, test = add_slices(data["train"]), add_slices(data["test"])
    regressor, classifier = load_champions()

    cover = coverage_tables(data["full"])
    logger.info("Coverage by year:\n%s", cover.to_string(index=False))
    train_weather = train["weather_main"].value_counts()
    train_weather.to_csv(config.TABLES_DIR / "task7_train_weather_counts.csv", header=["rows"])
    rare = train_weather[train_weather < 100]
    if len(rare):
        logger.warning("Weather categories with fewer than 100 training rows (unreliable estimates): %s",
                       ", ".join(f"{k}={v}" for k, v in rare.items()))

    reg = error_by_slice(test, regressor.predict(test[FEATURE_COLUMNS]))
    logger.info("Regression error by slice:\n%s", reg.to_string(index=False))
    clf = classifier_by_slice(test, classifier.predict_proba(test[FEATURE_COLUMNS])[:, 1])
    logger.info("Classification by slice:\n%s", clf.to_string(index=False))

    by_hour = (test.assign(abs_error=(regressor.predict(test[FEATURE_COLUMNS]) - test["traffic_volume"]).abs())
                   .groupby("hour")["abs_error"].mean())
    fig, ax = plt.subplots(figsize=(10, 4))
    by_hour.plot.bar(ax=ax, color="steelblue")
    ax.set(title="Regression MAE by hour of day (hold-out year)", ylabel="MAE (vehicles/hour)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task7_mae_by_hour.png", dpi=130)
    plt.close(fig)
    logger.info("Task 7 analysis complete")
    from .results_dashboard import main as build_results_dashboard
    build_results_dashboard()


if __name__ == "__main__":
    main()
