"""Mini traffic analytics CLI built on the processed dataset (output/traffic_features.csv).

Commands
--------
    at         Traffic for a specific date, or date and hour
    peaks      Highest-traffic hours of the day
    compare    Weekday vs weekend traffic
    recommend  Best (lowest-traffic) hours to travel
    weather    Traffic by weather condition

Examples
--------
    python traffic_cli.py at 2017-05-18
    python traffic_cli.py at "2017-05-18 08:00"
    python traffic_cli.py peaks --top 5
    python traffic_cli.py compare
    python traffic_cli.py recommend --day weekday --top 4
    python traffic_cli.py weather --condition rain

Logging
-------
Every invocation logs the command and its arguments at INFO level. Invalid input is
logged as a single ERROR line (no traceback) and the program exits with code 2.
Logs go to stderr and `traffic_cli.log`; query results go to stdout.
"""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
DATA_PATH = BASE_DIR / "output" / "traffic_features.csv"

DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M")
EXIT_OK, EXIT_ERROR = 0, 2

logger = logging.getLogger("traffic_cli")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for _handler in (logging.StreamHandler(sys.stderr),
                     logging.FileHandler(LOG_DIR / "traffic_cli.log", encoding="utf-8")):
        _handler.setFormatter(_formatter)
        logger.addHandler(_handler)


class InputError(Exception):
    """Raised for invalid user input; reported as a clean ERROR log line."""


class LoggingArgumentParser(argparse.ArgumentParser):
    """Report argparse usage errors through the logger instead of printing a usage dump."""

    def error(self, message):
        logger.error("Invalid command line: %s (run with --help for usage)", message)
        sys.exit(EXIT_ERROR)


#-------------------------------------------------------------------------
# Data loading and input parsing
#-------------------------------------------------------------------------
def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the processed dataset, building it with the pipeline if it does not exist yet."""
    if not path.exists():
        logger.warning("%s not found; running the feature engineering pipeline first.", path)
        from feature_engineering import run_feature_engineering
        return run_feature_engineering(output_path=path)
    try:
        return pd.read_csv(path, parse_dates=["date_time"])
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise InputError(f"Could not read processed dataset {path}: {exc}")


def parse_datetime(text: str):
    """Return (datetime, has_time) for a supported date/time string."""
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), fmt), fmt != "%Y-%m-%d"
        except ValueError:
            continue
    raise InputError(f"Invalid date/time '{text}'. Use YYYY-MM-DD or 'YYYY-MM-DD HH:MM'.")


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number")
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def hour_label(hour: int) -> str:
    return f"{hour:02d}:00-{hour:02d}:59"


def print_table(df: pd.DataFrame) -> None:
    print(df.to_string(index=False, float_format=lambda value: f"{value:,.1f}"))


#-------------------------------------------------------------------------
# Commands
#-------------------------------------------------------------------------
def cmd_at(df: pd.DataFrame, args) -> None:
    """Traffic for a specific date (daily summary) or date and hour (matching records)."""
    moment, has_time = parse_datetime(args.when)
    day = df[df["date_time"].dt.date == moment.date()]
    if day.empty:
        logger.warning("No records for %s (data covers %s to %s).", moment.date(),
                       df["date_time"].min().date(), df["date_time"].max().date())
        return

    if has_time:
        rows = day[day["date_time"].dt.hour == moment.hour]
        if rows.empty:
            logger.warning("No records for %s at hour %02d.", moment.date(), moment.hour)
            return
        columns = ["date_time", "traffic_volume", "congestion_level", "weather_main",
                   "weather_description", "temp_celsius", "rain_1h", "snow_1h", "holiday"]
        print_table(rows[columns])
        return

    peak = day.loc[day["traffic_volume"].idxmax()]
    quiet = day.loc[day["traffic_volume"].idxmin()]
    print(f"Date: {moment.date()}  ({len(day)} hourly records)")
    print(f"Average traffic volume: {day['traffic_volume'].mean():,.0f}")
    print(f"Busiest hour: {peak['date_time']:%H:%M} ({peak['traffic_volume']:,.0f})")
    print(f"Quietest hour: {quiet['date_time']:%H:%M} ({quiet['traffic_volume']:,.0f})")
    print("Weather: " + ", ".join(sorted(day["weather_main"].unique())))
    print("Congestion: " + ", ".join(f"{level}={count}" for level, count
                                      in day["congestion_level"].value_counts().items()))


def cmd_peaks(df: pd.DataFrame, args) -> None:
    """Hours of the day with the highest average traffic."""
    by_hour = df.groupby("hour").agg(avg_traffic=("traffic_volume", "mean"),
                                     high_congestion_pct=("congestion_level",
                                                          lambda s: (s == "High").mean() * 100))
    top = by_hour.sort_values("avg_traffic", ascending=False).head(args.top).reset_index()
    top.insert(0, "period", top["hour"].map(hour_label))
    print(f"Top {len(top)} high-traffic hours (average vehicles/hour):")
    print_table(top[["period", "avg_traffic", "high_congestion_pct"]])


def cmd_compare(df: pd.DataFrame, args) -> None:
    """Weekday vs weekend traffic overall and for the busiest hours."""
    labelled = df.assign(day_type=df["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
    summary = labelled.groupby("day_type")["traffic_volume"].agg(["count", "mean", "median", "max"])
    print("Weekday vs weekend traffic volume:")
    print_table(summary.reset_index())

    by_hour = labelled.pivot_table(index="hour", columns="day_type",
                                   values="traffic_volume", aggfunc="mean")
    by_hour["difference"] = by_hour["Weekday"] - by_hour["Weekend"]
    print(f"\nHours with the largest weekday/weekend gap (top {args.top}):")
    gap = by_hour.reindex(by_hour["difference"].abs().sort_values(ascending=False).index)
    print_table(gap.head(args.top).reset_index())


def cmd_recommend(df: pd.DataFrame, args) -> None:
    """Lowest-traffic hours, optionally restricted to weekdays or weekends."""
    scope = df
    if args.day == "weekday":
        scope = df[df["is_weekend"] == 0]
    elif args.day == "weekend":
        scope = df[df["is_weekend"] == 1]

    # Skip the overnight hours, which are always quiet but rarely useful for travel
    scope = scope[(scope["hour"] >= args.from_hour) & (scope["hour"] <= args.to_hour)]
    if scope.empty:
        raise InputError(f"No data between hours {args.from_hour} and {args.to_hour}.")

    best = (scope.groupby("hour")["traffic_volume"].mean()
            .sort_values().head(args.top).reset_index(name="avg_traffic"))
    best.insert(0, "period", best["hour"].map(hour_label))
    print(f"Recommended travel periods ({args.day}, {args.from_hour:02d}:00-{args.to_hour:02d}:59, "
          "lowest average traffic first):")
    print_table(best[["period", "avg_traffic"]])


def cmd_weather(df: pd.DataFrame, args) -> None:
    """Traffic by weather condition, or all records' summary for a single condition."""
    available = sorted(df["weather_main"].unique())
    if args.condition:
        condition = args.condition.strip().lower()
        if condition not in available:
            raise InputError(f"Unknown weather condition '{args.condition}'. "
                             f"Choose from: {', '.join(available)}.")
        df = df[df["weather_main"] == condition]

    summary = (df.groupby("weather_main")
               .agg(records=("traffic_volume", "size"),
                    avg_traffic=("traffic_volume", "mean"),
                    avg_temp_c=("temp_celsius", "mean"),
                    avg_rain_mm=("rain_1h", "mean"),
                    high_congestion_pct=("congestion_level",
                                         lambda s: (s == "High").mean() * 100))
               .sort_values("avg_traffic", ascending=False).reset_index())
    print_table(summary)


#-------------------------------------------------------------------------
# CLI
#-------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = LoggingArgumentParser(description="Mini traffic analytics application.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=LoggingArgumentParser)

    at = sub.add_parser("at", help="traffic for a date or date and hour")
    at.add_argument("when", help="YYYY-MM-DD or 'YYYY-MM-DD HH:MM'")
    at.set_defaults(func=cmd_at)

    peaks = sub.add_parser("peaks", help="highest-traffic hours of the day")
    peaks.add_argument("--top", type=positive_int, default=5, help="number of hours (default 5)")
    peaks.set_defaults(func=cmd_peaks)

    compare = sub.add_parser("compare", help="weekday vs weekend traffic")
    compare.add_argument("--top", type=positive_int, default=5,
                         help="number of hours in the gap table (default 5)")
    compare.set_defaults(func=cmd_compare)

    recommend = sub.add_parser("recommend", help="lowest-traffic hours to travel")
    recommend.add_argument("--day", choices=["all", "weekday", "weekend"], default="all")
    recommend.add_argument("--top", type=positive_int, default=5, help="number of hours (default 5)")
    recommend.add_argument("--from-hour", type=int, choices=range(24), metavar="0-23", default=6,
                           help="earliest hour considered (default 6)")
    recommend.add_argument("--to-hour", type=int, choices=range(24), metavar="0-23", default=22,
                           help="latest hour considered (default 22)")
    recommend.set_defaults(func=cmd_recommend)

    weather = sub.add_parser("weather", help="traffic by weather condition")
    weather.add_argument("--condition", help="a single weather_main value, e.g. rain, snow, clear")
    weather.set_defaults(func=cmd_weather)
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    logged_args = {key: value for key, value in vars(args).items() if key not in ("func", "command")}
    logger.info("Command invoked: %s %s", args.command, logged_args)

    try:
        args.func(load_dataset(), args)
    except InputError as exc:
        logger.error("%s", exc)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
