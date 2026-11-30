"""Data loading, cleaning, feature engineering, proxy labels and the chronological split.

Proxy accident-risk label
-------------------------
No accident dataset exists for this capstone. `high_risk` is a *proxy*: High/Severe
congestion (traffic_volume above the training-set median) occurring together with severe
or low-visibility weather. It is not a measurement of real accidents.

Quartile thresholds are computed on the training split only so test data never influences
the labels used for training.
"""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)

CONGESTION_ORDER = ["Low", "Medium", "High", "Severe"]

TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_rush_hour"]
CYCLICAL_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
HOLIDAY_FEATURES = ["is_holiday"]
WEATHER_NUMERIC = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_severity", "is_low_visibility"]
WEATHER_ONE_HOT = ["weather_" + w for w in config.WEATHER_CATEGORIES]
FEATURE_COLUMNS = TIME_FEATURES + CYCLICAL_FEATURES + HOLIDAY_FEATURES + WEATHER_NUMERIC + WEATHER_ONE_HOT


def load_clean_data(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and return one clean row per hourly timestamp."""
    df = pd.read_csv(path, parse_dates=["date_time"])
    logger.info("Loaded %d rows from %s", len(df), path)

    # `holiday` is recorded on the first hour of a holiday only; spread it across the whole calendar day
    day = df["date_time"].dt.normalize()
    holiday_named = df["holiday"].notna() & (df["holiday"].astype(str).str.lower() != "none")
    df["is_holiday"] = holiday_named.groupby(day).transform("max").astype(int)

    unknown = set(df["weather_main"]) - set(config.WEATHER_SEVERITY)
    if unknown:
        logger.warning("Unknown weather categories (severity set to 1): %s", sorted(unknown))
    df["weather_severity"] = df["weather_main"].map(config.WEATHER_SEVERITY).fillna(1).astype(int)

    # Several rows can share a timestamp (one per weather description). Volume is identical,
    # so keep the most severe weather observation for each hour.
    before = len(df)
    df = (df.sort_values(["date_time", "weather_severity"], ascending=[True, False])
            .drop_duplicates("date_time", keep="first")
            .reset_index(drop=True))
    logger.warning("Dropped %d rows with duplicate timestamps (kept most severe weather per hour)",
                   before - len(df))

    n_temp = int((df["temp"] <= 0).sum())
    if n_temp:
        month_median = df.loc[df["temp"] > 0].groupby(df["date_time"].dt.month)["temp"].median()
        bad = df["temp"] <= 0
        df.loc[bad, "temp"] = df.loc[bad, "date_time"].dt.month.map(month_median)
        logger.warning("Replaced %d impossible temperatures (0 K) with the monthly median", n_temp)

    n_rain = int((df["rain_1h"] > config.RAIN_OUTLIER_MM).sum())
    if n_rain:
        cap = df.loc[df["rain_1h"] <= config.RAIN_OUTLIER_MM, "rain_1h"].max()
        df.loc[df["rain_1h"] > config.RAIN_OUTLIER_MM, "rain_1h"] = cap
        logger.warning("Capped %d implausible rain_1h outliers at the largest plausible value (%.1f mm)",
                       n_rain, cap)

    n_missing = int(df[["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]].isna().sum().sum())
    if n_missing:
        logger.warning("%d missing numeric values remain; dropping affected rows", n_missing)
        df = df.dropna(subset=["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"])

    span_hours = int((df["date_time"].iloc[-1] - df["date_time"].iloc[0]) / pd.Timedelta(hours=1)) + 1
    logger.info("Clean data: %d hourly rows covering %d possible hours (%d hours missing)",
                len(df), span_hours, span_hours - len(df))
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time, cyclical, weather and holiday features (no target information)."""
    df = df.copy()
    t = df["date_time"]
    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["month"] = t.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    rush = df["hour"].isin([7, 8, 16, 17, 18])
    df["is_rush_hour"] = (rush & (df["is_weekend"] == 0)).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    df["temp_c"] = df["temp"] - config.KELVIN_OFFSET
    df["is_low_visibility"] = df["weather_main"].isin(config.LOW_VISIBILITY_WEATHER).astype(int)
    for category in config.WEATHER_CATEGORIES:
        df["weather_" + category] = (df["weather_main"] == category).astype(int)
    return df


def compute_congestion_thresholds(traffic_volume: pd.Series) -> Tuple[float, float, float]:
    q1, q2, q3 = traffic_volume.quantile([0.25, 0.5, 0.75]).values
    return float(q1), float(q2), float(q3)


def add_labels(df: pd.DataFrame, thresholds: Tuple[float, float, float]) -> pd.DataFrame:
    """Add the quartile congestion category and the proxy `high_risk` label."""
    q1, q2, q3 = thresholds
    df = df.copy()
    bins = [-np.inf, q1, q2, q3, np.inf]
    df["congestion_category"] = pd.cut(df["traffic_volume"], bins=bins, labels=CONGESTION_ORDER).astype(str)
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(config.SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    return df


def chronological_split(df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION
                        ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    logger.info("Chronological split: train %s -> %s (%d rows); test %s -> %s (%d rows)",
                train["date_time"].min().date(), train["date_time"].max().date(), len(train),
                test["date_time"].min().date(), test["date_time"].max().date(), len(test))
    return train, test


def prepare_datasets() -> Dict[str, object]:
    """Full preparation: clean, featurise, split, label with train-only thresholds."""
    df = add_features(load_clean_data())
    train, test = chronological_split(df)
    thresholds = compute_congestion_thresholds(train["traffic_volume"])
    logger.info("Congestion quartile thresholds from training data: Q1=%.0f, median=%.0f, Q3=%.0f", *thresholds)
    train = add_labels(train, thresholds)
    test = add_labels(test, thresholds)
    rate_train, rate_test = train["high_risk"].mean(), test["high_risk"].mean()
    logger.info("Proxy high_risk positive rate: train %.2f%%, test %.2f%%", 100 * rate_train, 100 * rate_test)
    if rate_train < 0.05:
        logger.warning("High-risk class is rare (%.2f%%); class weights are applied", 100 * rate_train)
    return {"full": add_labels(df, thresholds), "train": train, "test": test, "thresholds": thresholds}
