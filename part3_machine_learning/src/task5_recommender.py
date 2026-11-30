"""Task 5: travel-timing recommendation engine.

The dataset covers a single corridor, so the system recommends *when* to travel, not which route.
For a day type, weather scenario and month it predicts hourly volume with the champion regression
model, finds the lowest-traffic windows inside the traveller's allowed hours and writes a plain-language
recommendation.

Library use:   TravelRecommender.load().recommend("weekday", weather="Snow")
Command line:  python -m src.task5_recommender --day-type weekday --weather Rain --earliest 6 --latest 20
Demo outputs:  python -m src.task5_recommender            (no arguments)
"""
import argparse
import json
import logging
from datetime import date, timedelta
from typing import Dict, List, Optional

import joblib
import matplotlib
import numpy as np
import pandas as pd

from . import config
from .data_prep import FEATURE_COLUMNS, add_features, load_clean_data
from .logging_config import setup_logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

PROFILE_PATH = config.MODELS_DIR / "recommender_profile.json"
DAY_TYPES = ("weekday", "weekend", "holiday")
ADVERSE_WEATHER = {"Snow", "Thunderstorm", "Squall", "Fog", "Smoke"}


def build_profile() -> Dict:
    """Summarise history: typical weather parameters, monthly temperatures and hourly volume by day type."""
    df = add_features(load_clean_data())
    weather = (df.groupby("weather_main")[["rain_1h", "snow_1h", "clouds_all"]].median()
                 .round(3).to_dict(orient="index"))
    month_temp = df.groupby("month")["temp"].median().round(2).to_dict()
    day_type = np.where(df["is_holiday"] == 1, "holiday", np.where(df["is_weekend"] == 1, "weekend", "weekday"))
    hourly = (df.assign(day_type=day_type).groupby(["day_type", "hour"])["traffic_volume"].mean().round(0)
                .unstack(0).to_dict())
    profile = {"weather": weather, "month_temp_kelvin": {str(k): v for k, v in month_temp.items()},
               "historical_hourly_mean": {dt: {str(h): v for h, v in vals.items()} for dt, vals in hourly.items()}}
    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    logger.info("Saved recommender profile to %s", PROFILE_PATH)
    return profile


def _reference_date(day_type: str, month: int) -> date:
    """A real 2018 date in `month` that matches the day type (first Wednesday / Saturday / Monday)."""
    target_dow = {"weekday": 2, "weekend": 5, "holiday": 0}[day_type]
    d = date(2018, month, 1)
    while d.weekday() != target_dow:
        d += timedelta(days=1)
    return d


class TravelRecommender:
    def __init__(self, model, profile: Dict):
        self.model = model
        self.profile = profile

    @classmethod
    def load(cls) -> "TravelRecommender":
        model = joblib.load(config.MODELS_DIR / "champion_regressor.joblib")
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8")) if PROFILE_PATH.exists() else build_profile()
        return cls(model, profile)

    def hourly_forecast(self, day_type: str = "weekday", weather: str = "Clear", month: int = 6) -> pd.DataFrame:
        """Predicted traffic volume for each hour of a typical day under the given scenario."""
        if day_type not in DAY_TYPES:
            raise ValueError(f"day_type must be one of {DAY_TYPES}")
        if weather not in self.profile["weather"]:
            raise ValueError(f"weather must be one of {sorted(self.profile['weather'])}")
        if not 1 <= month <= 12:
            raise ValueError("month must be between 1 and 12")
        day = _reference_date(day_type, month)
        w = self.profile["weather"][weather]
        rows = pd.DataFrame({
            "date_time": [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in range(24)],
            "weather_main": weather,
            "temp": self.profile["month_temp_kelvin"][str(month)],
            "rain_1h": w["rain_1h"], "snow_1h": w["snow_1h"], "clouds_all": w["clouds_all"],
            "is_holiday": int(day_type == "holiday"),
            "weather_severity": config.WEATHER_SEVERITY[weather],
        })
        features = add_features(rows)
        rows["predicted_volume"] = np.clip(self.model.predict(features[FEATURE_COLUMNS]), 0, None)
        rows["hour"] = np.arange(24)
        rows["historical_mean_volume"] = [self.profile["historical_hourly_mean"][day_type].get(str(h), np.nan)
                                          for h in range(24)]
        return rows[["hour", "predicted_volume", "historical_mean_volume"]]

    def recommend(self, day_type: str = "weekday", weather: str = "Clear", month: int = 6,
                  earliest: int = 6, latest: int = 20, window_hours: int = 1, top_n: int = 3) -> Dict:
        """Return the best non-overlapping travel windows within [earliest, latest] and a text recommendation."""
        if not (0 <= earliest < latest <= 24) or window_hours < 1 or latest - earliest < window_hours:
            raise ValueError("Need 0 <= earliest < latest <= 24 and a window that fits inside them")
        forecast = self.hourly_forecast(day_type, weather, month).set_index("hour")
        vol = forecast["predicted_volume"]

        candidates = []
        for start in range(earliest, latest - window_hours + 1):
            hours = range(start, start + window_hours)
            candidates.append({"start": start, "end": start + window_hours,
                               "mean_volume": float(vol.loc[list(hours)].mean()),
                               "historical_mean_volume": float(forecast.loc[list(hours), "historical_mean_volume"].mean())})
        candidates.sort(key=lambda c: c["mean_volume"])
        chosen: List[Dict] = []
        for c in candidates:
            if all(c["end"] <= o["start"] or c["start"] >= o["end"] for o in chosen):
                chosen.append(c)
            if len(chosen) == top_n:
                break

        peak = max(candidates, key=lambda c: c["mean_volume"])
        for c in chosen:
            c["reduction_vs_peak_pct"] = round(100 * (1 - c["mean_volume"] / peak["mean_volume"]), 1)
        text = self._text(day_type, weather, chosen[0], peak, chosen[1:], window_hours)
        return {"day_type": day_type, "weather": weather, "month": month, "earliest": earliest, "latest": latest,
                "window_hours": window_hours, "recommended_windows": chosen,
                "peak_window": peak, "recommendation": text}

    @staticmethod
    def _text(day_type, weather, best, peak, alternatives, window_hours) -> str:
        fmt = lambda h: f"{h % 24:02d}:00"  # noqa: E731
        weather_phrase = {"Clear": "clear weather", "Clouds": "cloudy weather", "Rain": "rain", "Drizzle": "drizzle",
                          "Snow": "snow", "Thunderstorm": "thunderstorms", "Fog": "fog", "Mist": "mist", "Haze": "haze",
                          "Smoke": "smoke", "Squall": "squalls"}[weather]
        text = (f"For a {day_type} journey in {weather_phrase}, consider travelling between {fmt(best['start'])} and "
                f"{fmt(best['end'])}, when traffic is typically lowest within your allowed hours "
                f"(about {best['mean_volume']:,.0f} vehicles/hour, {best['reduction_vs_peak_pct']:.0f}% less than the "
                f"{fmt(peak['start'])}-{fmt(peak['end'])} peak at about {peak['mean_volume']:,.0f}).")
        if alternatives:
            alt = "; ".join(f"{fmt(a['start'])}-{fmt(a['end'])}" for a in alternatives)
            text += f" Alternatives: {alt}."
        if weather in ADVERSE_WEATHER:
            text += (f" {weather} is associated with reduced visibility or hazardous driving here: allow extra "
                     "time and consider postponing non-essential trips.")
        return text


SCENARIOS = [
    ("weekday", "Clear"), ("weekday", "Rain"), ("weekday", "Snow"),
    ("weekend", "Clear"), ("holiday", "Clear"), ("weekday", "Fog"),
]


def run_demo() -> None:
    rec = TravelRecommender.load()
    rows = []
    for day_type, weather in SCENARIOS:
        result = rec.recommend(day_type, weather, month=6 if weather != "Snow" else 1)
        best = result["recommended_windows"][0]
        rows.append({"day_type": day_type, "weather": weather, "month": result["month"],
                     "best_window": f"{best['start']:02d}:00-{best['end']:02d}:00",
                     "predicted_volume": round(best["mean_volume"]),
                     "historical_mean_volume": round(best["historical_mean_volume"]),
                     "reduction_vs_peak_pct": best["reduction_vs_peak_pct"],
                     "recommendation": result["recommendation"]})
        logger.info("%s / %s -> %s", day_type, weather, result["recommendation"])
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "task5_example_recommendations.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for day_type in DAY_TYPES:
        f = rec.hourly_forecast(day_type, "Clear", 6)
        ax.plot(f["hour"], f["predicted_volume"], marker="o", markersize=3, label=day_type.capitalize())
    best = rec.recommend("weekday", "Clear", 6)["recommended_windows"][0]
    ax.axvspan(best["start"], best["end"], color="green", alpha=0.2, label="Recommended weekday window")
    ax.set(title="Predicted hourly traffic volume (June, clear weather)", xlabel="hour of day",
           ylabel="vehicles / hour", xticks=range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task5_hourly_profiles.png", dpi=130)
    plt.close(fig)


def main() -> None:
    setup_logging("task5_recommender")
    config.ensure_dirs()
    parser = argparse.ArgumentParser(description="Recommend low-traffic travel windows on the I-94 corridor.")
    parser.add_argument("--day-type", choices=DAY_TYPES)
    parser.add_argument("--weather", default="Clear")
    parser.add_argument("--month", type=int, default=6)
    parser.add_argument("--earliest", type=int, default=6)
    parser.add_argument("--latest", type=int, default=20)
    parser.add_argument("--window", type=int, default=1, help="journey window length in hours")
    args = parser.parse_args()

    build_profile()
    if args.day_type is None:
        run_demo()
        logger.info("Task 5 complete")
        return
    result = TravelRecommender.load().recommend(args.day_type, args.weather, args.month, args.earliest,
                                                args.latest, args.window)
    print(result["recommendation"])  # direct output for the end user of this command-line tool


if __name__ == "__main__":
    main()
