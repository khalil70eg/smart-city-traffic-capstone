"""Smoke tests for the feature builder, recommender, monitoring maths and API.

Run from part3_machine_learning (after the pipeline has produced models):  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.data_prep import FEATURE_COLUMNS, add_labels
from src.inference import request_to_features
from src.task6_monitoring import psi
from src.task5_recommender import TravelRecommender
from src.results_dashboard import dashboard_data, render_results_dashboard


def test_request_features_match_training_columns():
    row = request_to_features("2018-10-15 08:00", "Snow", -5.0, snow_1h=0.2, clouds_all=90)
    assert list(row.columns) == FEATURE_COLUMNS
    assert row["is_weekend"].iloc[0] == 0 and row["weather_Snow"].iloc[0] == 1
    assert row["hour_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * 8 / 24))


def test_unknown_weather_rejected():
    with pytest.raises(ValueError):
        request_to_features("2018-10-15 08:00", "Tornado", 0.0)


def test_proxy_label_needs_congestion_and_bad_weather():
    df = pd.DataFrame({"traffic_volume": [6000, 6000, 100, 6000],
                       "weather_main": ["Snow", "Clear", "Snow", "Mist"],
                       "is_low_visibility": [0, 0, 0, 1]})
    labelled = add_labels(df, (1000, 3000, 5000))
    assert labelled["high_risk"].tolist() == [1, 0, 0, 1]


def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.RandomState(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, a) < 0.001
    assert psi(a, a + 3) > 0.25


def test_recommender_window_is_within_allowed_hours():
    result = TravelRecommender.load().recommend("weekday", "Clear", month=6, earliest=7, latest=12, window_hours=2)
    best = result["recommended_windows"][0]
    assert best["start"] >= 7 and best["end"] <= 12
    assert "weekday" in result["recommendation"]


def test_results_dashboard_embeds_interactive_views_and_reports():
    dashboard = render_results_dashboard()
    assert 'data-tab="overview"' in dashboard
    assert 'data-tab="figures"' in dashboard
    assert 'id="recommendationChart"' in dashboard
    assert "data:image/png;base64," in dashboard
    assert "no real accident dataset was available or sourced" in dashboard
    assert "Bias, Fairness, Governance and Sustainability Report" in dashboard
    figure_names = {figure["filename"] for figure in dashboard_data()["figures"]}
    assert figure_names == {path.name for path in config.FIGURES_DIR.glob("*.png")}
    assert "task2_kmeans_k_selection.png" in figure_names
    assert "task3_lstm_training_and_predictions.png" in figure_names
    assert "task3_shap_bar.png" in figure_names


def test_api_endpoints():
    from src.api_app import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        payload = {"date_time": "2018-10-15T17:00:00", "weather_main": "Clear", "temp_c": 12}
        r = client.post("/predict/traffic-volume", json=payload).json()
        assert r["predicted_traffic_volume"] > 3000  # Monday evening peak
        night = client.post("/predict/traffic-volume", json={**payload, "date_time": "2018-10-15T03:00:00"}).json()
        assert night["predicted_traffic_volume"] < r["predicted_traffic_volume"]
        assert 0 <= client.post("/predict/risk", json=payload).json()["high_risk_probability"] <= 1
        assert client.post("/predict/traffic-volume", json={**payload, "weather_main": "Tornado"}).status_code == 422
        assert "recommendation" in client.post("/recommend", json={"day_type": "weekend"}).json()
