# Bias, Fairness, Governance and Sustainability Report (Task 7)

Evidence: `outputs/tables/task7_*.csv` (produced by `python -m src.task7_fairness` on the final hold-out year,
2017-10-26 → 2018-09-30, with the champion models). Relative MAE = total absolute error ÷ total actual volume.
Bias = mean(predicted − actual): positive means the model over-predicts traffic.

**Scope note.** The data contain no people, vehicles or demographics, so classic person-level fairness metrics
(e.g. equalised odds across protected groups) cannot be computed. "Fairness" here means *who and what the model
serves less well*: time periods, weather conditions and the road users that depend on them.

## 1. Data sampling and coverage limitations

| Limitation | Evidence | Consequence |
|---|---|---|
| **Single location and direction** | One westbound I-94 sensor near Minneapolis–St Paul | Results do not transfer to other corridors, to eastbound traffic or to the road network; a "quiet" hour here may push traffic elsewhere |
| **Uneven temporal coverage** | 11,976 of 52,551 possible hours missing (22.8%). Missing share by year: 2013 16.7%, 2014 14.4%, **2015 26.3%** (no data 2014-08-08 → 2015-06-11), 2016 10.8%, 2017 0.5%, 2018 0.3% | Seasonal and weekday patterns of 2014–2015 are under-represented; LSTM windows lost 29% of candidates to gaps; the test year is the best-covered period, so test scores are likely *optimistic* for patchy future data |
| **Rare conditions** | Training rows: Smoke 18, Squall 1, Drizzle 201; test: Smoke 2 | Estimates for these categories are unreliable; Smoke and Squall are treated as "severe/low visibility" by assumption, not evidence |
| **Few holidays** | 1,203 holiday hours (≈3%), ~50 per hour of day across many different holidays | Holiday behaviour is poorly learned (largest errors, below) and holiday recommendations are the least reliable |
| **Duplicate timestamps** | 7,629 rows dropped, keeping the *most severe* weather per hour | Biases the weather feature towards severity for hours with several reports; a different rule would change the labels |
| **Cleaning choices** | 10 temperatures of 0 K imputed (monthly median); 1 rain outlier capped | Small, but they are modelling decisions and are logged as WARNINGs |
| **Period** | 2012–2018 | Pre-pandemic, pre-remote-work and pre-ride-hailing growth; behaviour has since changed (see the concept-drift drill in the capstone report) |
| **Measurement drift** | `clouds_all` distribution shifts across years (PSI 0.29, monitoring watch item) | Likely sensor/reporting change; the model may confuse reporting change with real weather |

## 2. Proxy labels and their risks

`high_risk` = High/Severe congestion (volume above the training median) **and** (Thunderstorm, Snow or Squall **or**
Fog, Mist, Haze or Smoke). It substitutes for the missing accident dataset.

| Risk | Evidence / explanation |
|---|---|
| **Not accidents** | No crash, severity, injury or location data was used. Congestion and bad weather are plausible *correlates* of risk, not measurements |
| **Circularity** | The label is a deterministic rule over `traffic_volume` and weather; weather is also a model input. ROC AUC ≈ 0.998 reflects rediscovering the rule, not forecasting harm |
| **Structural blind spots** | Zero positives in Clear, Clouds, Drizzle-only and all night-time hours (0 of 5,392 clear/cloudy test hours; 0 of 2,015 night hours). Real accidents happen in clear weather at rush hour, in ice-free conditions, and at night with low traffic and high speeds. The model would label those hours "safe" |
| **Arbitrary thresholds** | Quartile cut-offs and the choice of which weather types count as "severe"/"low visibility" (e.g. Mist counts, Rain does not) change who is flagged. Mist alone is 5,950 raw rows |
| **Moving base rate** | Positive rate 7.4% in training vs 10.2% in the test year; the quartile thresholds were fixed on training data, so a change in traffic levels silently changes label frequency |
| **Misuse** | A "risk probability" invites use for enforcement, liability or insurance. The API response carries an explicit disclaimer and `model_card.json` records the label definition; the label should never be presented as accident likelihood |

## 3. Uneven error across conditions and time periods

### 3.1 Regression (traffic volume)

| Slice | n | MAE | Relative MAE | Bias (pred − actual) |
|---|---|---|---|---|
| Weekday | 5,536 | 202.7 | 5.6% | −7 |
| Weekend | 2,340 | 280.2 | 10.5% | −44 |
| **Holiday** | 239 | 612.9 | **24.7%** | **+111** |
| Midday (10–14) | 1,695 | 255.1 | 5.5% | −2 |
| Morning peak (6–9) | 1,351 | 317.9 | 7.1% | +11 |
| Evening peak (15–18) | 1,354 | 329.6 | 6.4% | −33 |
| Evening (19–23) | 1,700 | 259.4 | 10.2% | −31 |
| Night (0–5) | 2,015 | 86.8 | 10.4% | −13 |
| Clear/Clouds | 5,392 | 224.2 | 6.6% | −40 |
| Rain/Storm | 1,132 | 184.0 | 5.3% | +15 |
| Mist/Fog/Haze | 793 | 176.5 | 6.0% | −59 |
| **Snow** | 798 | 459.6 | **15.3%** | **+169** |
| Summer / Winter | 2,203 / 2,154 | 176.2 / 301.0 | 5.2% / 9.5% | −4 / −33 |
| Low-congestion hours | 1,989 | 99.6 | 16.5% | +52 |
| Severe-congestion hours | 2,020 | 250.8 | 4.4% | **−128** |

Reading the table:

* **Holidays and snow are the worst-served conditions**, and the errors are *directional*: in snow the model
  over-predicts traffic (+169/h), so the recommender and any capacity planning would be too pessimistic on snowy days
  (people may be told to expect more congestion than occurs); on holidays it also over-predicts.
* **The model systematically under-predicts the heaviest traffic** (−128 vehicles/hour in "Severe" hours) and
  over-predicts quiet hours (+52). Peak-hour congestion – the situation decision-makers care most about – is
  therefore understated, a typical regression-to-the-mean effect.
* Weekends have roughly twice the relative error of weekdays: weekend travel is more variable, and the model has
  fewer high-quality weekend examples per pattern.
* Overall MAE in the test year (237) is 13% above validation-time MAE (210), i.e. there is some non-stationarity.

### 3.2 Classification (proxy risk, threshold 0.5)

| Slice | Positives | Recall | Precision | False positives | False negatives |
|---|---|---|---|---|---|
| Weekday | 670 | 0.990 | 0.939 | 43 | 7 |
| Weekend | 136 | 0.926 | 0.716 | 50 | 10 |
| Holiday | 22 | 0.955 | 0.538 | 18 | 1 |
| Midday / Morning peak | 297 / 308 | 0.997 / 0.994 | 0.905 / 0.947 | 31 / 17 | 1 / 2 |
| Evening peak (15–18) | 199 | 0.970 | 0.877 | 27 | 6 |
| **Evening (19–23)** | 24 | **0.625** | **0.294** | 36 | 9 |
| Snow | 359 | 0.978 | 0.803 | 86 | 8 |
| Mist/Fog/Haze | 336 | 0.976 | 0.970 | 10 | 8 |
| Rain/Storm | 133 | 0.985 | 0.897 | 15 | 2 |
| Night / Clear-Cloudy | 0 | – | – | 0 | 0 |

The classifier is weakest in the evening (few positives, recall 0.63 and precision 0.29 – mostly false alarms),
on weekends and holidays (precision 0.72 / 0.54), and over-warns in snow (86 false positives). For night-time and
fair-weather hours it can say nothing (no positives exist by construction).

## 4. Mitigations applied and recommended

Applied: chronological validation (no leakage); weakest conditions measured and reported; class weights for the
rare proxy class; drift and error monitoring with alerting; proxy disclaimers in the API and model card; the
recommender adds safety text for hazardous weather.

Recommended before real use: (1) obtain real crash data and re-define the target; (2) add more years and fill the
2014–2016 gaps; (3) train/evaluate with slice-specific targets (holiday and snow indicators, quantile or
heavy-tail-aware models) and report slice metrics at every release; (4) calibrate thresholds per slice
(e.g. lower the alert threshold for evening/weekend); (5) communicate uncertainty (prediction intervals) in the
recommender; (6) consider equity of recommendations – shifting everyone to the same off-peak window creates a new
peak, and shift workers or people without schedule flexibility cannot act on timing advice.

## 5. Governance: oversight before the model is trusted

1. **Purpose and use limitation** – documented intended use (informing travel timing and traffic-management
   planning); explicit exclusions (enforcement, liability, insurance, individual risk scoring, safety-critical
   control). Proxy outputs may not be labelled "accident risk".
2. **Human in the loop** – operators review model-driven advice; automated actions (signal changes, road closures)
   require human approval; clear escalation path when the dashboard shows ALERT.
3. **Validation gate** – independent sign-off on slice-level metrics (Section 3), a back-test on at least one full
   unseen year, and comparison with the current operational method (including the naive baselines used here) before
   go-live; criteria for rollback pre-agreed.
4. **Accountability and traceability** – named model owner; MLflow registry with versions and a `champion` alias;
   model card; change log; retained prediction logs so decisions can be audited and contested.
5. **Continuous monitoring** – the PSI/MAE rules in `task6_monitoring.py`, scheduled with real actuals; periodic
   (e.g. quarterly) re-validation and retraining; incident review when an ALERT fires.
6. **Data governance** – confirm the data licence and sensor provenance; no personal data is used, but any future
   addition of vehicle, plate, phone or camera data would need privacy impact assessment and minimisation.
7. **Transparency** – publish limitations (this report) to users and the public; keep SHAP-style explanations for
   reviewers, remembering that the Task 3 explanation describes a surrogate tree model, not the LSTM itself.
8. **Security** – authentication, rate limiting and input validation on the API (only validation is implemented in
   the mock-up).

## 6. Sustainability and resource trade-offs

| Choice | Measured cost here | Trade-off |
|---|---|---|
| Linear / logistic baselines | < 1 s to train | Cheapest, but 2.7× the MAE of the tree models – not good enough |
| Random forest / HistGB | Task 1 (all six models plus MLflow logging) ran in 19 s on a laptop CPU; champion models are 0.5 MB (classifier) and 14.5 MB (regressor) | Best accuracy per unit of compute; the shipped champion RF is deliberately small (100 trees, min leaf 15 – the first 300-tree version was 234 MB) |
| LSTM (+ SHAP step) | Task 3 took 148 s on CPU – about 8× the whole of Task 1 | No accuracy gain over gradient boosting on the same inputs (MAE 155.9 vs 152.8), so the extra energy is not justified for this problem |
| Hyper-parameter grids | 16 sweep trials plus version registration: 98 s | Kept small deliberately; larger searches multiply energy for sub-1% gains (RF and HistGB differ by <1%) |
| Experiment tracking | MLflow store ≈ 20 MB; model artifacts only for registry candidates | Logging every model of every trial would have cost ~500 MB of storage |
| Retraining cadence | Not yet decided | More frequent retraining improves drift resilience but costs energy; trigger retraining on ALERT rather than on a fixed calendar |
| Deep learning for recommendations | Not used | The recommender reuses the cheap champion regressor |

Wider mobility considerations: the intended benefit is lower congestion and emissions through better trip timing, but
the effect is only realised if advice is adopted and does not simply move the peak; any such benefit is not measured
in this project, and energy figures above are wall-clock indications, not measured kWh or CO₂. Models that run on
modest CPU hardware can be re-trained on the edge or in a municipal data centre without GPU capacity, which also
reduces the barrier to independent audit and re-use.
