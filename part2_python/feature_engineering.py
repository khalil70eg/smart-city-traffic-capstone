"""Feature engineering: turns the cleaned traffic dataset from pipeline.py into ML-ready features.

Congestion target logic
-----------------------
`congestion_level` is derived from `traffic_volume` with data-driven thresholds:
the 33.3rd and 66.7th percentiles of the cleaned dataset.

    traffic_volume <= P33.3            -> "Low"
    P33.3 < traffic_volume <= P66.7    -> "Medium"
    traffic_volume > P66.7             -> "High"

Percentiles are used instead of fixed numbers because traffic volume is bimodal
(quiet nights vs. commuter peaks), so the thresholds adapt to the observed demand
and give three roughly balanced classes. `congestion_code` stores the same
category as an ordinal integer (0, 1, 2). Note: the thresholds are computed on
the whole dataset; when training a model, fit them on the training split only
to avoid leakage.

Logging
-------
INFO and above go to the console and `feature_engineering.log`.
DEBUG messages (intermediate values) go only to `feature_engineering_debug.log`.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import (DATE_COLUMN, clean_data, impute_missing_by_month,
                      load_data, validate_schema)

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
RAW_DATA_PATH = BASE_DIR.parent / "raw data" / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT_PATH = BASE_DIR / "output" / "traffic_features.csv"

LOW_QUANTILE = 1 / 3
HIGH_QUANTILE = 2 / 3
CONGESTION_LABELS = ["Low", "Medium", "High"]
KELVIN_OFFSET = 273.15
OVERCAST_THRESHOLD = 75  # clouds_all (% cover) at or above this counts as overcast

#-------------------------------------------------------------------------
# Logging: INFO+ to console/file, DEBUG only to its own file
#-------------------------------------------------------------------------
logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.handlers:
    _formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    _console_handler = logging.StreamHandler(sys.stdout)
    _console_handler.setLevel(logging.INFO)
    _console_handler.setFormatter(_formatter)

    _info_file_handler = logging.FileHandler(LOG_DIR / "feature_engineering.log", encoding="utf-8")
    _info_file_handler.setLevel(logging.INFO)
    _info_file_handler.setFormatter(_formatter)

    _debug_file_handler = logging.FileHandler(LOG_DIR / "feature_engineering_debug.log", encoding="utf-8")
    _debug_file_handler.setLevel(logging.DEBUG)
    _debug_file_handler.addFilter(lambda record: record.levelno == logging.DEBUG)
    _debug_file_handler.setFormatter(_formatter)

    for _handler in (_console_handler, _info_file_handler, _debug_file_handler):
        logger.addHandler(_handler)


#-------------------------------------------------------------------------
# Time features
#-------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day of week, weekend flag and cyclical (sin/cos) encodings."""
    dates = df[DATE_COLUMN]
    df["hour"] = dates.dt.hour
    df["day_of_week"] = dates.dt.dayofweek  # Monday=0 ... Sunday=6
    df["month"] = dates.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encoding so 23:00 sits next to 00:00, Sunday next to Monday, December next to January
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    logger.debug("Weekend share: %.4f; hour range: %d-%d", df["is_weekend"].mean(),
                 df["hour"].min(), df["hour"].max())
    logger.info("Added time features. Shape: %s", df.shape)
    return df


#-------------------------------------------------------------------------
# Weather features
#-------------------------------------------------------------------------
def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode weather_main and derive weather/holiday indicators."""
    # Missing holiday means an ordinary day in this dataset
    df["is_holiday"] = (df["holiday"].notna() & (df["holiday"] != "none")).astype(int)
    df["temp_celsius"] = df["temp"] - KELVIN_OFFSET
    df["is_freezing"] = (df["temp_celsius"] <= 0).astype(int)
    df["is_raining"] = (df["rain_1h"] > 0).astype(int)
    df["is_snowing"] = (df["snow_1h"] > 0).astype(int)
    df["is_overcast"] = (df["clouds_all"] >= OVERCAST_THRESHOLD).astype(int)

    weather_dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, weather_dummies], axis=1)

    logger.debug("weather_main categories encoded: %s", list(weather_dummies.columns))
    logger.debug("Share of rows: holiday=%.4f, freezing=%.4f, raining=%.4f, snowing=%.4f, overcast=%.4f",
                 df["is_holiday"].mean(), df["is_freezing"].mean(), df["is_raining"].mean(),
                 df["is_snowing"].mean(), df["is_overcast"].mean())
    logger.info("Added weather features (%d one-hot columns). Shape: %s",
                weather_dummies.shape[1], df.shape)
    return df


#-------------------------------------------------------------------------
# Numerical features
#-------------------------------------------------------------------------
def _zscore(series: pd.Series, name: str) -> pd.Series:
    mean, std = series.mean(), series.std()
    logger.debug("z-score %s: mean=%.4f, std=%.4f", name, mean, std)
    if std == 0 or pd.isnull(std):
        logger.warning("Column %s has zero variance; scaled values set to 0.", name)
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


def _minmax(series: pd.Series, name: str) -> pd.Series:
    low, high = series.min(), series.max()
    logger.debug("min-max %s: min=%.4f, max=%.4f", name, low, high)
    if high == low:
        logger.warning("Column %s is constant; scaled values set to 0.", name)
        return pd.Series(0.0, index=series.index)
    return (series - low) / (high - low)


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add standardised temperature, min-max cloud cover and log-scaled rainfall."""
    df["temp_scaled"] = _zscore(df["temp_celsius"], "temp_celsius")
    df["clouds_all_scaled"] = _minmax(df["clouds_all"], "clouds_all")
    # Rainfall is highly skewed, so compress with log1p before scaling to [0, 1]
    df["rain_1h_scaled"] = _minmax(np.log1p(df["rain_1h"]), "log1p(rain_1h)")

    logger.info("Added scaled features. Shape: %s", df.shape)
    return df


#-------------------------------------------------------------------------
# Traffic target
#-------------------------------------------------------------------------
def add_congestion_category(df: pd.DataFrame) -> pd.DataFrame:
    """Create the data-driven congestion category (see module docstring)."""
    low_threshold, high_threshold = df["traffic_volume"].quantile([LOW_QUANTILE, HIGH_QUANTILE])
    logger.info("Congestion thresholds: Low <= %.1f < Medium <= %.1f < High",
                low_threshold, high_threshold)

    if low_threshold >= high_threshold:
        logger.error("Congestion thresholds are not distinct (%.1f, %.1f); cannot categorise.",
                     low_threshold, high_threshold)
        raise ValueError("Congestion thresholds are not distinct.")

    df["congestion_level"] = pd.cut(df["traffic_volume"],
                                    bins=[-np.inf, low_threshold, high_threshold, np.inf],
                                    labels=CONGESTION_LABELS)
    df["congestion_code"] = df["congestion_level"].cat.codes

    logger.info("Congestion class counts:\n%s", df["congestion_level"].value_counts().to_string())
    logger.info("Added congestion target. Shape: %s", df.shape)
    return df


#-------------------------------------------------------------------------
# Orchestration
#-------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps to a cleaned DataFrame."""
    df = df.copy()
    logger.info("Starting feature engineering. Input shape: %s", df.shape)
    df = add_time_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_category(df)
    logger.debug("Final columns: %s", list(df.columns))
    logger.info("Feature engineering complete. Final shape: %s", df.shape)
    return df


def run_feature_engineering(input_path: Path = RAW_DATA_PATH,
                            output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    """Load, validate, clean and impute the raw data, then build and save the features."""
    df = load_data(str(input_path))
    validate_schema(df)
    df = clean_data(df)
    df = impute_missing_by_month(df)
    df = build_features(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved feature dataset to %s", output_path)
    return df


if __name__ == "__main__":
    run_feature_engineering()
