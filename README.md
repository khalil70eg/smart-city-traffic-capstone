# Create Smart City Traffic Intelligence from Data Analytics to AI-Powered Mobility 
I am part of a Smart City Mobility Analytics Team supporting a city government in improving traffic management and commuter mobility. The city has collected approximately 48,000 hourly records of westbound I-94 traffic volume near Minneapolis–St Paul, together with weather conditions and US federal holiday information. The dataset contains traffic volume, temperature, weather and time-related information that can be used to understand traffic patterns, identify congestion, build predictive models and develop AI-enabled mobility solutions. 
### Project/repository structure
* `part1_data_analytics/` – SQL analysis, Power BI dashboard and insights report.
* `part2_python/` – data pipeline, feature engineering, visualisations and command-line analytics app.
* `part3_machine_learning/` – supervised/unsupervised models, LSTM + SHAP, MLflow, recommendation engine, FastAPI deployment mock-up, drift monitoring, final report and bias/fairness report. **Start with [part3_machine_learning/README.md](part3_machine_learning/README.md).** Part 3 uses a documented *proxy* accident-risk label; no real accident dataset was sourced.
  * Open the self-contained [interactive results dashboard](part3_machine_learning/outputs/monitoring_dashboard.html) in a browser to explore model results, patterns, recommendations, monitoring, fairness, embedded reports and an All Figures gallery. It is a static snapshot; run `python run_all.py` from `part3_machine_learning/` to refresh it.
  * For Power BI, import the result tables from `part3_machine_learning/outputs/tables/` and build native Power BI visuals.
* `raw data/` – `Metro_Interstate_Traffic_Volume.csv`.
