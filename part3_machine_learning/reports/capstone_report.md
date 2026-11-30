# Capstone Part 3 – Final Report: an intelligent mobility solution for the I-94 corridor

All numbers below come from `python run_all.py` (tables in `outputs/tables/`, charts in `outputs/figures/`,
logs in `logs/`). Test data = the final ~11 months (2017-10-26 → 2018-09-30, 8,115 hourly records) and is used only
for final reporting.

**Accident data statement.** No accident dataset was available and none was sourced. Every "accident-risk" result
uses the documented *proxy* `high_risk` label (Section 1.2). It is a demonstration of the classification workflow,
not a prediction of real accidents.

---

## 0. Data and preparation (`src/data_prep.py`)

| Step | Finding / action | Logged as |
|---|---|---|
| Raw rows | 48,204 | INFO |
| Duplicate timestamps | 7,629 rows share a timestamp with another row (one row per weather description; volume is identical). Kept the most severe weather observation per hour → **40,575 hourly rows** | WARNING |
| Impossible temperature | 10 rows at 0 K replaced with the monthly median | WARNING |
| Rain outlier | 1 row (≈9.8 m of rain in an hour) capped at the largest plausible value, 55.6 mm | WARNING |
| Holiday flag | Named only on the first hour of a holiday in the raw file; spread to the whole calendar day (3.0% of hours) | – |
| Gaps | 11,976 of 52,551 possible hours are missing (22.8%), concentrated in 2013–2016 | INFO |

**Feature set (29 columns, shared by both Task 1 models):** hour, day of week, month, weekend and weekday-rush-hour
flags; cyclical sin/cos encodings of **hour, day of week and month**; holiday flag; temperature (°C), rain, snow,
cloud cover; an ordinal weather-severity score; a low-visibility flag; one-hot weather (11 categories).

**Split:** chronological – 80% train (32,460 rows, 2012-10-02 → 2017-10-26) / 20% test (8,115 rows). Random splits
would leak neighbouring hours into training and overstate performance.

---

## 1. Task 1 – Supervised models (`src/task1_supervised.py`)

### 1.1 Regression: hourly traffic volume

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear regression (baseline) | 637.2 | 854.0 | 0.812 |
| Random forest (100 trees) | **237.1** | 404.0 | 0.958 |
| Gradient boosting (HistGB) | 239.6 | **402.2** | **0.958** |

Linear regression cannot represent the bimodal commuter pattern (morning and evening peaks, interactions between
hour and weekday) even with sin/cos features; the tree ensembles cut MAE by ~63%. RF and HistGB are
statistically indistinguishable (< 1% apart). Typical error ≈ 237 vehicles/hour against a mean of ≈ 3,300.

### 1.2 Classification: proxy accident-risk

Congestion category = quartiles of `traffic_volume` (thresholds from training data: Q1 = 1,239, median = 3,415,
Q3 = 4,953). `high_risk` = High/Severe congestion **and** (weather ∈ {Thunderstorm, Snow, Squall} **or**
low-visibility ∈ {Fog, Mist, Haze, Smoke}). Positive rate: 7.4% (train), 10.2% (test). Class imbalance is handled
with balanced class weights.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.960 | 0.720 | 0.989 | 0.833 | 0.995 |
| Random forest | 0.985 | 0.883 | 0.986 | **0.932** | 0.997 |
| Gradient boosting (HistGB) | 0.985 | 0.890 | 0.970 | 0.928 | **0.998** |

**Interpretation.** The scores are very high because the label is a deterministic function of weather (a model
input) and a volume band that the time features predict well. This measures how well the models rediscover the
labelling rule, **not** their ability to foresee accidents. Accuracy alone is misleading (a model predicting "never"
scores 90%); recall/precision/F1 are the informative columns. The logistic baseline over-warns (precision 0.72).

Figures: `task1_regression_actual_vs_predicted.png`, `task1_classification_roc_confusion.png`.

---

## 2. Task 2 – Unsupervised learning (`src/task2_unsupervised.py`)

### 2.1 K-means on traffic conditions
Features (standardised): hour (sin/cos), weekend flag, weather severity, traffic volume. k was scanned over 2–8 with
inertia and silhouette (`task2_kmeans_k_selection.png`); the best silhouette is at k = 8 (0.346), but the curve is
flat (0.30–0.35 for all k), so the clusters are a useful *segmentation*, not sharply separated natural groups.

| Cluster | Share | Mean volume | Typical hour | Weekend | Weather severity | Interpretation |
|---|---|---|---|---|---|---|
| 1 | 15.0% | 5,449 | 16:00 | 0% | 0.9 | **Weekday evening rush**, fair weather |
| 5 | 15.5% | 5,176 | 09:00 | 0% | 0.8 | **Weekday morning rush**, fair weather |
| 4 | 8.3% | 4,981 | 11:00 | 8% | 3.7 | **Bad-weather daytime** (rain/snow/fog): busy *and* 54% proxy high-risk |
| 6 | 14.0% | 3,934 | 15:00 | 100% | 1.0 | **Weekend daytime** leisure traffic |
| 2 | 13.0% | 2,566 | 21:00 | 0% | 0.8 | **Weekday evening wind-down** |
| 3 | 9.1% | 1,317 | 05:00 | 27% | 3.8 | **Snowy/hazardous early hours** – low volume, hazardous conditions |
| 0 | 11.5% | 1,229 | 05:00 | 100% | 0.8 | **Weekend overnight** |
| 7 | 13.8% | 870 | 02:00 | 0% | 0.7 | **Weekday overnight** |

The key operational finding is cluster 4: the only cluster where heavy traffic and severe weather coincide, and it
holds over half of the proxy-risk hours (`task2_kmeans_clusters_pca.png`, `task2_kmeans_cluster_profiles.csv`).

### 2.2 Association rules (Apriori, min support 1%, confidence ≥ 0.5)
Items: time of day (5 bands), day type (weekday/weekend/holiday), weather group (4), temperature band (4) and the
congestion quartile. Because congestion classes are quartiles (25% base rate), the maximum possible lift is 4.
Highest-lift rules (all in `task2_association_rules_top.csv`):

| Rule | Confidence | Lift | Plain language |
|---|---|---|---|
| Weekend + freezing + night (0–5) → **Low** | 94.7% | 3.79 | Freezing weekend nights are almost always the quietest hours |
| Weekday + cold (0–10 °C) + morning peak (6–9) → **Severe** | 92.0% | 3.68 | Cold weekday mornings are very nearly always severely congested |
| Weekend + warm (> 20 °C) + evening (15–18) → **High** | 91.1% | 3.64 | Warm weekend afternoons produce heavy leisure traffic |
| Weekday + morning peak + mist/fog/haze → **Severe** | 90.8% | 3.63 | Poor visibility does not reduce commuter demand |
| Weekday + morning peak + rain/storm → **Severe** | 88.1% | 3.53 | Commuters drive regardless of rain |
| Evening (19–23) + rain/storm → **Medium** | 80.0% | 3.20 | Rainy evenings keep traffic moderate rather than light |

Takeaway: time of day and day type dominate; weather mostly modifies the *level* only marginally. High-lift rules
are long antecedents with overlapping items, so they should be read as patterns, not independent causes.

---

## 3. Task 3 – Deep learning with explainability (`src/task3_deep_learning.py`)

**Model.** An LSTM (64 units) reads the previous 24 hourly observations (volume, calendar, weather) and a small
dense branch receives the known covariates of the hour being predicted (calendar, weather forecast). Target:
next-hour traffic volume. Windows are built only from contiguous hours; 11,680 of 40,551 candidate windows
(29%) were dropped because of data gaps (WARNING). Windows: 19,067 train / 2,118 validation / 7,686 test. Scaling
statistics come from the training period only; MSE loss, Adam, early stopping (patience 5, max 40 epochs).

| Model (next hour, test) | MAE | RMSE | R² |
|---|---|---|---|
| **LSTM (24 h window)** | 155.9 | 239.8 | 0.985 |
| Gradient boosting on lagged volumes (SHAP model) | **152.8** | **234.8** | **0.986** |
| Naive: previous hour | 585.3 | 811.8 | 0.830 |
| Naive: same hour yesterday | 571.6 | 1,030.8 | 0.726 |

The LSTM beats both naive baselines by ~73% MAE, but a gradient-boosted model on the same information is as good
(slightly better) at a fraction of the cost – an honest result: for a 24-step, low-dimensional series the deep model
adds no accuracy.

**Explainability.** LSTMs are hard to explain directly, so, as the brief permits, **SHAP (TreeExplainer) is applied
to the comparable gradient-boosting model** trained on the same problem and information (lagged volumes at 1, 2, 3,
6, 12, 24 h, the 24 h mean, and the same target-hour covariates). The explanation therefore describes how *that*
model uses the information, and is only indicative of the LSTM's behaviour.

Mean |SHAP| (vehicles/hour; 1,500 test samples): `volume_lag_1h` 1,364; `hour_cos` 448; `volume_lag_24h` 112;
`volume_lag_2h` 87; `volume_lag_3h` 84; `hour_sin` 60; `is_weekend` 39. Reading `task3_shap_summary.png`: a high
previous-hour volume pushes the forecast up by up to ~2,500; hour-of-day (cosine encodes night vs midday) is the
second driver; holidays push the forecast down (red points, left); weather variables contribute almost nothing at a
one-hour horizon because the last hour's volume already reflects current weather. In the local example (the busiest
sampled hour, base value 3,289) the previous-hour volume of 6,364 contributed +2,370 and the time of day +457.

---

## 4. Task 4 – Advanced technique: MLflow (`src/tracking.py`, `src/task4_mlflow_tracking.py`)

* **Why:** it directly supports the MLOps requirements (Task 6) – reproducible experiments, comparable runs and a
  versioned model registry – and, unlike GANs or quantisation, it improves how the *whole* solution is managed.
* **How:** a local file store (`mlruns/`). Every training run logs parameters, metrics, tags and (for registry
  candidates) the model with an input/output signature. Two grid sweeps (8 trials each) tune HistGB for regression
  and classification on a chronological validation slice. Three versions per task are registered in the Model
  Registry and the best by validation score receives the alias `champion`.
  Experiments: `task1-regression`, `task1-classification`, `task3-lstm`, `task4-regression-tuning`,
  `task4-classification-tuning`, `task6-model-versions-regression`, `task6-model-versions-classification`.
* **Value:** every number in this report is traceable to a run; model selection is documented and never touches
  the test set; the champion served by the API is reproducible from its registry version.
* **Limitations:** a local file store is single-user and records absolute paths (not portable); no remote tracking
  server, access control or CI/CD promotion gates; tuning grids are small; the registry alias is not enforced by the
  API (it loads the exported champion file).

---

## 5. Task 5 – Travel-timing recommendation engine (`src/task5_recommender.py`)

One corridor, so the engine recommends *when*, not *which route*. For a day type (weekday / weekend / holiday),
weather scenario and month it builds the 24 hourly feature rows, predicts volume with the champion regression
model, slides a window of the requested length over the traveller's allowed hours (default 06:00–20:00), picks the
three lowest-volume non-overlapping windows and writes a sentence including the saving versus the peak and a
safety note for fog, snow, thunderstorm, squall or smoke. Predicted volumes track the historical hourly means
(e.g. weekday 19:00: predicted 3,409 vs historical 3,349).

| Scenario | Best window | Predicted volume | vs peak |
|---|---|---|---|
| Weekday, clear (June) | 19:00–20:00 (alternatives 10:00–11:00, 18:00–19:00) | 3,409 | −47.4% |
| Weekday, rain | 19:00–20:00 | 3,350 | −48.1% |
| Weekday, snow (January) | 19:00–20:00 + safety warning | 3,066 | −48.5% |
| Weekend, clear | 06:00–07:00 | 1,440 | −68.2% |
| Holiday, clear | 07:00–08:00 (alternatives 08:00–09:00, 06:00–07:00) | 3,155 | −26.7% |

Example output: *"For a weekday journey in clear weather, consider travelling between 19:00 and 20:00, when traffic
is typically lowest within your allowed hours (about 3,409 vehicles/hour, 47% less than the 16:00–17:00 peak at about
6,485). Alternatives: 10:00–11:00; 18:00–19:00."* Narrowing the allowed hours to 06–19 returns *10:00–11:00*
(about 4,628 vehicles/hour, 29% below the peak).

**Limitations.** It minimises *traffic volume*, not travel time (no speed/incident data); "lowest" at the edge of
the allowed range is common (06:00 on weekends); the model learned little weather effect on volume, so weather
mostly changes the warning text; typical weather parameters per category are medians, not forecasts; holiday
profiles rest on only ~50 observations per hour (1,203 holiday hours spanning several different holidays) and are
the least reliable.

---

## 6. Task 6 – MLOps and deployment simulation

### 6.1 Model versioning (`reports/model_versions.md`)

| Registered model | v1 | v2 | v3 | Champion (chosen on validation) |
|---|---|---|---|---|
| `traffic_volume_regressor` (test MAE / R²) | Linear 637.2 / 0.812 | Random forest 237.1 / 0.958 | Tuned HistGB 237.3 / 0.959 | **v2** (val MAE 210.1 vs 210.7 – effectively a tie) |
| `traffic_risk_classifier` (test F1 / AUC) | Logistic 0.833 / 0.995 | Random forest 0.931 / 0.998 | Tuned HistGB 0.926 / 0.998 | **v3** (val F1 0.971 vs 0.969) |

Tuned HistGB parameters (best of 8 trials): regression `learning_rate=0.05, max_iter=200, max_leaf_nodes=63`;
classification `learning_rate=0.05, max_iter=150, max_depth=None`. `models/model_card.json` records the champions,
features, thresholds and the proxy-label warning.

### 6.2 Experiment tracking
MLflow tracks parameters, metrics, models and versions as described in Section 4
(`mlflow ui --backend-store-uri mlruns`).

### 6.3 Deployment (`src/api_app.py`)
FastAPI service loading the champion models at start-up: `POST /predict/traffic-volume` (volume + congestion
category), `POST /predict/risk` (proxy probability with an explicit disclaimer), `POST /recommend`,
`GET /model-info`, `GET /monitoring/status`, `GET /health`. Inputs are validated (unknown weather → HTTP 422).
Verified live: Monday 17:00 snow at −3 °C → 5,598 vehicles/hour ("Severe"), proxy-risk probability 0.95.

### 6.4 Monitoring and 6.5 Alerting (`src/task6_monitoring.py`, `outputs/monitoring_dashboard.html`)
* **Feature drift:** Population Stability Index (PSI) and a KS test per monitored feature against the training data.
* **Prediction-error drift:** MAE of the champion regressor vs its validation-time MAE (210.1).
* **Rule:** `ALERT / Requires investigation` if MAE ≥ 1.25× reference **or** ≥ 2 monitored features have PSI ≥ 0.25;
  otherwise `PASS / Normal`. A single drifting feature is a "watch" item (avoids alert fatigue) and is logged as a
  WARNING. All alerts are logged as WARNING and shown on the dashboard and via the API.

| Batch | Status | MAE (ratio) | Mean error | Reason |
|---|---|---|---|---|
| Real hold-out year | **PASS / Normal** | 237.1 (1.13×) | −14 | watch: `clouds_all` PSI 0.29 |
| Simulated covariate drift (+10 °C, 35% of hours snowing) | **ALERT** | 242.7 (1.16×) | +2 | PSI ≥ 0.25 on temp_c (0.81), snow_1h (3.06), clouds_all, weather_severity (0.77) |
| Simulated concept drift (traffic −25%) | **ALERT** | 823.6 (3.92×) | +814 | prediction error drift |

Findings: (1) the `clouds_all` watch item is **real**, not simulated – cloud cover was recorded with a different
distribution in later years (the share of exact 0% readings swings between 0% and 11% from year to year, and the
share of readings in the 0–20% band between 26% and 55%), a likely sensor/reporting change
worth escalating to the data owner; (2) under covariate drift the model's error barely moves (1.16×), so feature
drift alone is an early warning rather than proof of degradation, while concept drift is caught by the error check;
(3) true error monitoring needs actual volumes to arrive, so in production it lags feature monitoring.

---

## 7. Task 7 – Responsible and sustainable AI
Full analysis in `reports/bias_fairness_report.md`. Headline points: single-corridor / single-direction data with
22.8% of hours missing (up to 26% in 2015); the proxy label is structurally zero for clear/cloudy/rain-only hours
and at night; errors are uneven (relative MAE 5.6% on weekdays and 5.5% at midday vs 24.7% on holidays, 15.3% in
snow where the model over-predicts by ~169 vehicles/hour); recommended governance controls and a sustainability
assessment (tree models match the LSTM at a fraction of the compute).

---

## 8. Limitations and next steps
* Replace the proxy with real crash records (e.g. state crash database) before any safety claim; re-derive the label,
  features and fairness analysis.
* Test-year MAE is 13% worse than at validation time, suggesting mild non-stationarity; schedule periodic retraining.
* Add real speed/travel-time data to move the recommender from volume to journey-time optimisation.
* Production hardening: authentication, rate limiting, remote MLflow server, automated retraining and canary release.
