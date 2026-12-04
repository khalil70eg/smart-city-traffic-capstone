# Part 2 – Python: Traffic Data Pipeline, Features, Visualisations and CLI

This folder turns the raw Metro Interstate traffic volume data into a cleaned,
ML-ready dataset, visualises it, and exposes it through a small command-line
analytics tool.

```
raw data/Metro_Interstate_Traffic_Volume.csv
        │  pipeline.py            load → validate → clean → impute
        ▼
  feature_engineering.py          time, weather, scaled and congestion features
        │
        ▼
  output/traffic_features.csv
        ├── visullizations.py     → figures/*.png
        └── traffic_cli.py        → query results in the terminal
```

## Requirements

- Python 3.9+
- `pandas`, `numpy`, `matplotlib`

```powershell
pip install pandas numpy matplotlib
```

Run all commands from inside this folder (`part2_python`), because the modules
import each other by name (`from pipeline import ...`).

## Files

| File | Purpose |
|---|---|
| [pipeline.py](pipeline.py) | Reusable pipeline functions: `load_data`, `validate_schema`, `clean_data`, `impute_missing_by_month`. Defines no entry point; it is imported by the other scripts. |
| [feature_engineering.py](feature_engineering.py) | Runs the pipeline on the raw CSV, builds features and writes `output/traffic_features.csv`. |
| [visullizations.py](visullizations.py) | Creates four figures in `figures/` from the feature dataset. |
| [traffic_cli.py](traffic_cli.py) | Command-line application for querying the processed dataset. |
| `output/traffic_features.csv` | Generated feature dataset. |
| `output/traffic_cli_results.txt` | Saved console output from running every CLI command. |
| `figures/` | Generated PNG charts. |
| `logs/` | Log files written by each script. |

## 1. Data pipeline ([pipeline.py](pipeline.py))

1. **Load** – `load_data` reads the CSV, handling missing file, permission, empty file, parse
   and encoding errors with specific `except` clauses (no bare `except`), and logs row/column counts
   and missing values.
2. **Validate** – `validate_schema` raises `ValueError` if any expected column is missing.
3. **Clean** – `clean_data` strips and lower-cases text columns, parses dates, drops duplicate
   rows, and replaces impossible values with the median (`temp <= 0` Kelvin and `rain_1h > 9000` mm).
   Every replacement is logged as a warning.
4. **Impute** – `impute_missing_by_month` fills missing numeric values with the mean of the same
   month, not a global average, using explicit loops over columns and months.

The pipeline does not save a cleaned file. `feature_engineering.py` calls these functions
in memory each time it runs.

## 2. Feature engineering ([feature_engineering.py](feature_engineering.py))

```powershell
python feature_engineering.py
```

Reads the raw CSV, runs the pipeline and adds:

- **Time features** – `hour`, `day_of_week`, `month`, `is_weekend`, plus sin/cos cyclical encodings.
- **Weather features** – `is_holiday`, `temp_celsius`, `is_freezing`, `is_raining`, `is_snowing`,
  `is_overcast`, and one-hot `weather_*` columns.
- **Scaled features** – `temp_scaled` (z-score), `clouds_all_scaled` (min-max), `rain_1h_scaled`
  (`log1p` then min-max).
- **Target** – `congestion_level` (`Low` / `Medium` / `High`) and `congestion_code` (0/1/2),
  split at the 33.3rd and 66.7th percentiles of `traffic_volume`.

The thresholds are computed on the whole dataset. Fit them on the training split only when training a model,
to avoid leakage.

Logs: `logs/feature_engineering.log` (INFO and above) and `logs/feature_engineering_debug.log` (DEBUG only).

## 3. Visualisations ([visullizations.py](visullizations.py))

```powershell
python visullizations.py
```

Uses `output/traffic_features.csv` (builds it first if missing) and saves to `figures/`:

- `traffic_by_hour_weekday_weekend.png`
- `temperature_vs_traffic.png`
- `traffic_distribution.png`
- `congestion_by_weather.png`

Each figure carries a short written interpretation. Log: `logs/visualizations.log`.

## 4. Traffic analytics CLI ([traffic_cli.py](traffic_cli.py))

```powershell
python traffic_cli.py <command> [options]
python traffic_cli.py --help
```

Reads `output/traffic_features.csv` (builds it first if missing).

| Command | Description | Example |
|---|---|---|
| `at <when>` | Traffic for a date (daily summary) or date and hour (matching records with weather and congestion). Accepts `YYYY-MM-DD` or `"YYYY-MM-DD HH:MM"`. | `python traffic_cli.py at "2017-05-18 08:00"` |
| `peaks [--top N]` | Highest-traffic hours of the day and their share of High congestion (default 5). | `python traffic_cli.py peaks --top 3` |
| `compare [--top N]` | Weekday vs weekend traffic, plus the hours with the largest gap. | `python traffic_cli.py compare` |
| `recommend [--day all\|weekday\|weekend] [--top N] [--from-hour H] [--to-hour H]` | Lowest-traffic hours to travel. Considers 06:00–22:59 by default. | `python traffic_cli.py recommend --day weekday --top 3` |
| `weather [--condition X]` | Traffic, temperature, rainfall and High-congestion share by weather condition, or for a single condition. | `python traffic_cli.py weather --condition rain` |

### Logging and error handling

- Every run logs `Command invoked: <command> {<arguments>}` at **INFO** level.
- Invalid input (malformed date, unknown weather condition, unknown command, non-numeric
  `--top`) is logged as a single **ERROR** line with no traceback, and the program exits with code `2`.
- A date with no records logs a **WARNING** and exits with code `0`.
- Logs go to stderr and `logs/traffic_cli.log`. Query results go to stdout, so they can be redirected on their own:

```powershell
python traffic_cli.py peaks --top 5 > peaks.txt
```

Sample output for all commands, including the error cases, is in
[output/traffic_cli_results.txt](output/traffic_cli_results.txt).

### Notes on the data

- The data covers 2012-10-02 to 2018-09-30 and has one row per weather description per hour,
  so a single hour can return several rows (for example, rain, drizzle and mist at the same time).
- Weather names are lower-case after cleaning (`clear`, `clouds`, `rain`, `snow`, ...).

## Typical workflow

```powershell
cd part2_python
python feature_engineering.py     # build output/traffic_features.csv
python visullizations.py          # build figures/
python traffic_cli.py peaks       # query the data
```
