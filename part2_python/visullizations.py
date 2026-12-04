"""Traffic pattern visualisations built from the feature-engineered dataset.

Each plot function saves a PNG into `figures/`, writes a short interpretation as a
caption on the figure itself, and logs an INFO message with the saved file path.
"""
import logging
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to files only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from feature_engineering import OUTPUT_PATH, run_feature_engineering

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
CONGESTION_COLORS = {"Low": "#4daf4a", "Medium": "#ff7f00", "High": "#e41a1c"}
MIN_WEATHER_ROWS = 100  # skip weather types too rare to compare reliably

#-------------------------------------------------------------------------
# Logging
#-------------------------------------------------------------------------
logger = logging.getLogger("visualizations")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    _formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    _console_handler = logging.StreamHandler(sys.stdout)
    _console_handler.setFormatter(_formatter)
    _file_handler = logging.FileHandler(LOG_DIR / "visualizations.log", encoding="utf-8")
    _file_handler.setFormatter(_formatter)
    logger.addHandler(_console_handler)
    logger.addHandler(_file_handler)


def _save_figure(fig: plt.Figure, file_name: str, interpretation: str) -> Path:
    """Add the interpretation as a caption, save the figure and log its path."""
    caption = textwrap.fill("Interpretation: " + interpretation, width=115)
    fig.text(0.01, 0.01, caption, ha="left", va="bottom", fontsize=9, style="italic")
    fig.tight_layout(rect=(0, 0.16, 1, 1))

    path = FIGURES_DIR / file_name
    try:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    except OSError:
        logger.error("Failed to save figure to %s", path, exc_info=True)
        raise
    finally:
        plt.close(fig)

    logger.info("Figure saved successfully: %s", path)
    return path


#-------------------------------------------------------------------------
# Figures
#-------------------------------------------------------------------------
def plot_traffic_by_hour(df: pd.DataFrame) -> Path:
    """Average traffic volume by hour of day, weekdays vs weekends."""
    hourly = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    weekday, weekend = hourly[0], hourly[1]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot(weekday.index, weekday.values, marker="o", label="Weekday")
    ax.plot(weekend.index, weekend.values, marker="s", label="Weekend")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average traffic volume (vehicles/hour)")
    ax.set_title("Traffic Demand by Hour: Weekday vs Weekend")
    ax.grid(alpha=0.3)
    ax.legend()

    morning_peak = int(weekday.loc[:11].idxmax())
    evening_peak = int(weekday.loc[12:].idxmax())
    weekday_mean = df.loc[df["is_weekend"] == 0, "traffic_volume"].mean()
    weekend_mean = df.loc[df["is_weekend"] == 1, "traffic_volume"].mean()
    interpretation = (
        f"Weekdays show two commuter peaks, at {morning_peak:02d}:00 (~{weekday[morning_peak]:,.0f} "
        f"vehicles/h) and {evening_peak:02d}:00 (~{weekday[evening_peak]:,.0f}), with a deep overnight "
        f"trough. Weekends have no sharp morning peak; traffic builds gradually to one midday-afternoon "
        f"plateau (max ~{weekend.max():,.0f} at {int(weekend.idxmax()):02d}:00). Average volume is "
        f"{weekday_mean:,.0f} on weekdays vs {weekend_mean:,.0f} on weekends, so time of day and day type "
        f"are the main drivers of demand."
    )
    return _save_figure(fig, "traffic_by_hour_weekday_weekend.png", interpretation)


def plot_temperature_vs_traffic(df: pd.DataFrame) -> Path:
    """Density of temperature vs traffic volume with the average per temperature band."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    hexbin = ax.hexbin(df["temp_celsius"], df["traffic_volume"], gridsize=45, bins="log",
                       mincnt=1, cmap="viridis")
    fig.colorbar(hexbin, ax=ax, label="Number of hours (log scale)")

    bands = pd.cut(df["temp_celsius"], bins=[-np.inf, -10, 0, 10, 20, np.inf],
                   labels=["<= -10", "-10 to 0", "0 to 10", "10 to 20", "> 20"])
    band_means = df.groupby(bands, observed=True)["traffic_volume"].mean()
    band_centres = df.groupby(bands, observed=True)["temp_celsius"].mean()
    ax.plot(band_centres.values, band_means.values, color="red", marker="D", linewidth=2,
            label="Average per temperature band")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Traffic volume (vehicles/hour)")
    ax.set_title("Temperature vs Traffic Volume")
    ax.legend(loc="upper left")

    corr = df["temp_celsius"].corr(df["traffic_volume"])
    interpretation = (
        f"The relationship is weak (correlation r = {corr:.2f}). Average volume rises from "
        f"~{band_means.iloc[0]:,.0f} vehicles/h in the coldest band to ~{band_means.iloc[-1]:,.0f} above "
        f"20°C, but at every temperature volumes span nearly the whole range, so temperature alone "
        f"explains little. Part of the warm-weather uplift likely reflects summer and daytime travel "
        f"rather than temperature itself."
    )
    return _save_figure(fig, "temperature_vs_traffic.png", interpretation)


def plot_traffic_distribution(df: pd.DataFrame) -> Path:
    """Histogram of traffic volume with the congestion thresholds marked."""
    low_threshold = df.loc[df["congestion_level"] == "Low", "traffic_volume"].max()
    high_threshold = df.loc[df["congestion_level"] == "Medium", "traffic_volume"].max()

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.hist(df["traffic_volume"], bins=50, color="steelblue", edgecolor="white")
    ax.axvline(low_threshold, color="black", linestyle="--", label=f"Low / Medium: {low_threshold:,.0f}")
    ax.axvline(high_threshold, color="red", linestyle="--", label=f"Medium / High: {high_threshold:,.0f}")
    ax.set_xlabel("Traffic volume (vehicles/hour)")
    ax.set_ylabel("Number of hours")
    ax.set_title("Traffic Volume Distribution and Congestion Thresholds")
    ax.legend()

    mean, median = df["traffic_volume"].mean(), df["traffic_volume"].median()
    interpretation = (
        f"Volumes are not bell-shaped: many hours sit at very low volumes (quiet overnight periods) "
        f"while another large block sits at high commuter-hour volumes (mean {mean:,.0f}, median "
        f"{median:,.0f}). The dashed lines are the 33rd and 67th percentiles used to define the "
        f"Low / Medium / High congestion target, which gives three near-equal classes."
    )
    return _save_figure(fig, "traffic_distribution.png", interpretation)


def plot_congestion_by_weather(df: pd.DataFrame) -> Path:
    """Share of Low / Medium / High congestion hours for each weather type."""
    counts = df["weather_main"].value_counts()
    common = counts[counts >= MIN_WEATHER_ROWS].index
    subset = df[df["weather_main"].isin(common)]
    shares = pd.crosstab(subset["weather_main"], subset["congestion_level"], normalize="index") * 100
    shares = shares[["Low", "Medium", "High"]].sort_values("High")

    fig, ax = plt.subplots(figsize=(10, 6.5))
    shares.plot(kind="barh", stacked=True, ax=ax,
                color=[CONGESTION_COLORS[level] for level in shares.columns])
    ax.set_xlabel("Share of hours (%)")
    ax.set_ylabel("Weather type")
    ax.set_title("Congestion Level by Weather Type")
    ax.legend(title="Congestion", loc="lower right")

    top_weather, bottom_weather = shares["High"].idxmax(), shares["High"].idxmin()
    interpretation = (
        f"The share of High-congestion hours ranges only from {shares['High'].min():.0f}% "
        f"({bottom_weather}) to {shares['High'].max():.0f}% ({top_weather}), so weather type "
        f"separates congestion levels weakly. Fog and mist show many Low hours, but these conditions "
        f"occur disproportionately overnight when traffic is low anyway, so the time-of-day effect is "
        f"mixed in with the weather effect."
    )
    return _save_figure(fig, "congestion_by_weather.png", interpretation)


def create_all_figures(df: pd.DataFrame) -> list:
    """Create every figure and return the saved file paths."""
    logger.info("Creating figures from dataset with shape %s", df.shape)
    paths = [
        plot_traffic_by_hour(df),
        plot_temperature_vs_traffic(df),
        plot_traffic_distribution(df),
        plot_congestion_by_weather(df),
    ]
    logger.info("All %d figures created in %s", len(paths), FIGURES_DIR)
    return paths


def main() -> None:
    if OUTPUT_PATH.exists():
        df = pd.read_csv(OUTPUT_PATH, parse_dates=["date_time"])
        logger.info("Loaded feature dataset from %s", OUTPUT_PATH)
    else:
        logger.warning("%s not found; running feature engineering first.", OUTPUT_PATH)
        df = run_feature_engineering()
    create_all_figures(df)


if __name__ == "__main__":
    main()
