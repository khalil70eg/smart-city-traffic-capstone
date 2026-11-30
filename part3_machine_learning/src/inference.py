"""Inference helpers shared by the API, tests and the recommender: raw request -> model feature row."""
import json
import logging
from typing import Dict

import joblib
import pandas as pd

from . import config
from .data_prep import FEATURE_COLUMNS, add_features

logger = logging.getLogger(__name__)


def request_to_features(date_time, weather_main: str, temp_c: float, rain_1h: float = 0.0, snow_1h: float = 0.0,
                        clouds_all: int = 0, is_holiday: bool = False) -> pd.DataFrame:
    """Build the one-row model input from observable raw values."""
    if weather_main not in config.WEATHER_SEVERITY:
        raise ValueError(f"Unknown weather_main '{weather_main}'. Choose from {config.WEATHER_CATEGORIES}")
    row = pd.DataFrame({
        "date_time": [pd.Timestamp(date_time)],
        "weather_main": [weather_main],
        "temp": [temp_c + config.KELVIN_OFFSET],
        "rain_1h": [float(rain_1h)], "snow_1h": [float(snow_1h)], "clouds_all": [int(clouds_all)],
        "is_holiday": [int(is_holiday)],
        "weather_severity": [config.WEATHER_SEVERITY[weather_main]],
    })
    return add_features(row)[FEATURE_COLUMNS]


def congestion_category(volume: float, thresholds) -> str:
    q1, q2, q3 = thresholds
    if volume <= q1:
        return "Low"
    if volume <= q2:
        return "Medium"
    if volume <= q3:
        return "High"
    return "Severe"


def load_model_card() -> Dict:
    return json.loads((config.MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))


def load_champions():
    regressor = joblib.load(config.MODELS_DIR / "champion_regressor.joblib")
    classifier = joblib.load(config.MODELS_DIR / "champion_classifier.joblib")
    logger.info("Loaded champion regressor and classifier from %s", config.MODELS_DIR)
    return regressor, classifier
