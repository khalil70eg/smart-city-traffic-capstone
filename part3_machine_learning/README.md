# Part 3 – Machine Learning and AI: an intelligent mobility solution

Predicts hourly traffic volume on the westbound I-94 corridor, estimates a **proxy** high-risk condition, finds
traffic patterns, explains an LSTM-style forecaster with SHAP, recommends low-traffic travel windows, and simulates
the MLOps lifecycle (MLflow tracking and registry, FastAPI serving, drift monitoring, PASS/ALERT reporting).

> **Accident data: a documented proxy was used – no real accident dataset was sourced.**
> `high_risk = 1` when congestion is High/Severe (volume above the training-set median) **and** the weather is
> severe (thunderstorm, snow, squall) or low-visibility (fog, mist, haze, smoke). It is not a measurement of
> real accidents and must not be read as one. See `reports/bias_fairness_report.md`.

This folder is the Part 3 deliverable (the brief calls it `capstone_part3`; here it is `part3_machine_learning`).
Source data: `../raw data/Metro_Interstate_Traffic_Volume.csv`.

## Structure

```
part3_machine_learning/
├── run_all.py                   # runs every step in order (a fresh run clears mlruns/, models/, outputs/, logs/)
├── requirements.txt
├── src/
│   ├── config.py                # paths and constants
│   ├── logging_config.py        # logging setup
│   ├── data_prep.py             # cleaning, features, proxy label, chronological split
│   ├── metrics.py, tracking.py  # shared metrics, MLflow helper
│   ├── task1_supervised.py      # Task 1  regression + classification (3 algorithms each)
│   ├── task2_unsupervised.py    # Task 2  K-means + association rules
│   ├── task3_deep_learning.py   # Task 3  LSTM + SHAP on a comparable tree model
│   ├── task4_mlflow_tracking.py # Task 4 / 6.1 / 6.2  MLflow sweeps, model registry, champions
│   ├── task5_recommender.py     # Task 5  travel-timing recommendation engine (library + CLI)
│   ├── inference.py, api_app.py # Task 6.3  FastAPI deployment mock-up
│   ├── task6_monitoring.py      # Task 6.4 / 6.5  drift monitoring + PASS/ALERT reporting
│   ├── results_dashboard.py     # self-contained interactive results/report dashboard
│   └── task7_fairness.py        # Task 7  slice-level error and coverage evidence
├── tests/test_part3.py          # smoke tests (features, label, PSI, recommender, API)
├── notebooks/
│   ├── 01_supervised_learning.ipynb              # Task 1: features, targets, saved metrics, plots
│   ├── 02_patterns_and_recommendations.ipynb     # Tasks 2 and 5: patterns, rules, recommender
│   └── 03_deep_learning_mlops_and_fairness.ipynb # Tasks 3, 4, 6 and 7: results and responsible AI
├── models/                      # champion models, LSTM, model_card.json, recommender profile
├── mlruns/                      # MLflow tracking store + model registry (local file store)
├── outputs/
│   ├── figures/                 # all charts
│   ├── tables/                  # all metric tables (CSV)
│   └── monitoring_dashboard.html # interactive results dashboard (charts, filters, reports)
├── reports/
│   ├── capstone_report.md       # final report: methodology and findings for every task
│   ├── bias_fairness_report.md  # Task 7 bias, fairness, governance, sustainability
│   ├── model_versions.md        # Task 6.1 version log
│   └── monitoring_report.json   # latest PASS/ALERT result (also served by the API)
└── logs/                        # one log file per script
```

The notebooks are interactive companions to the scripts, not separate implementations. They load the outputs
from the latest full pipeline run; Task 1 also has an optional cell to retrain its models.

## How to run

Python 3.9+ (developed on 3.9.4). From this folder:

```powershell
pip install -r requirements.txt
python run_all.py                  # ~6 minutes on a laptop CPU; add --keep to retain old MLflow history
python -m pytest tests -q          # optional smoke tests (need the models from run_all.py)
```

For notebook use, select the same Python environment as the scripts in VS Code and open files in `notebooks/`.
Run `python run_all.py` first to create the models, tables and figures displayed by the notebooks. The dependencies
include `ipykernel` so the environment can be selected as a notebook kernel.

Individual steps: `python -m src.task1_supervised`, `src.task2_unsupervised`, `src.task3_deep_learning`,
`src.task4_mlflow_tracking` (run it before steps 5–7: it creates the champion models), `src.task5_recommender`,
`src.task6_monitoring`, `src.task7_fairness`.

**MLflow UI** – `mlflow ui --backend-store-uri mlruns`, then open http://127.0.0.1:5000. Experiments:
`task1-*`, `task3-lstm`, `task4-*-tuning`, `task6-model-versions-*`; registered models
`traffic_volume_regressor` and `traffic_risk_classifier` (alias `champion`). The store records absolute artifact
paths, so re-run `python run_all.py` after moving the project to another machine.

**API** – `uvicorn src.api_app:app --port 8000`, interactive docs at http://127.0.0.1:8000/docs.

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict/traffic-volume -H "Content-Type: application/json" `
  -d '{\"date_time\":\"2018-10-15T17:00:00\",\"weather_main\":\"Snow\",\"temp_c\":-3,\"snow_1h\":0.2,\"clouds_all\":90}'
curl.exe -X POST http://127.0.0.1:8000/recommend -H "Content-Type: application/json" -d '{\"day_type\":\"weekday\",\"weather_main\":\"Rain\"}'
curl.exe http://127.0.0.1:8000/monitoring/status
```

Endpoints: `GET /health`, `GET /model-info`, `POST /predict/traffic-volume`, `POST /predict/risk`,
`POST /recommend`, `GET /monitoring/status`.

**Recommender CLI** – `python -m src.task5_recommender --day-type weekday --weather Rain --earliest 6 --latest 20 --window 2`
(with no arguments it writes the demo scenarios to `outputs/tables/task5_example_recommendations.csv`).

**Interactive results dashboard** – open `outputs/monitoring_dashboard.html` in a browser after `python run_all.py`.
It includes model comparisons, cluster/rule exploration, recommendation scenarios, drift and fairness views, an
**All figures** gallery containing every PNG in `outputs/figures/`, and embedded report text. To rebuild it from
current artifacts without rerunning training, use
`python -m src.results_dashboard`.

## Method conventions

* **No leakage:** chronological split (train 2012-10-02 → 2017-10-26, test 2017-10-26 → 2018-09-30); congestion
  quartiles and the proxy label come from training data only; model/champion selection uses a validation slice of
  the training period, never the test set.
* **Logging:** every module uses `logging.getLogger(__name__)`; INFO for milestones, WARNING for dropped rows,
  outlier handling and monitoring alerts. `print()` is used only by the recommender CLI for end-user output.
* **Reproducibility:** fixed seeds (`RANDOM_STATE = 42`); MLflow records parameters, metrics and model versions.

Start with `reports/capstone_report.md`.
