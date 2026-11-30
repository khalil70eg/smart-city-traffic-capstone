"""Central paths and constants shared by every Part 3 module."""
from pathlib import Path

PART3_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PART3_DIR.parent
RAW_DATA_PATH = REPO_DIR / "raw data" / "Metro_Interstate_Traffic_Volume.csv"

MODELS_DIR = PART3_DIR / "models"
OUTPUTS_DIR = PART3_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = PART3_DIR / "reports"
LOGS_DIR = PART3_DIR / "logs"
MLRUNS_DIR = PART3_DIR / "mlruns"

RANDOM_STATE = 42
TEST_FRACTION = 0.20  # chronological split: the latest 20 % of timestamps are held out

# Weather groups used for the proxy accident-risk label
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]

# Ordinal weather severity (0 = benign ... 5 = most disruptive); a modelling assumption
WEATHER_SEVERITY = {
    "Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Drizzle": 2, "Rain": 3,
    "Fog": 4, "Smoke": 4, "Snow": 4, "Squall": 5, "Thunderstorm": 5,
}
WEATHER_CATEGORIES = sorted(WEATHER_SEVERITY)

KELVIN_OFFSET = 273.15
RAIN_OUTLIER_MM = 9000  # one record reports ~9.8 m of rain in an hour

REGISTERED_REGRESSOR = "traffic_volume_regressor"
REGISTERED_CLASSIFIER = "traffic_risk_classifier"


def ensure_dirs() -> None:
    for directory in (MODELS_DIR, FIGURES_DIR, TABLES_DIR, REPORTS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
