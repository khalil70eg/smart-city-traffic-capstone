"""Task 6.3: FastAPI deployment mock-up.

Run from part3_machine_learning:  uvicorn src.api_app:app --port 8000   (docs at /docs)
Requires the champion models: run `python -m src.task4_mlflow_tracking` first.
"""
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .inference import congestion_category, load_champions, load_model_card, request_to_features
from .logging_config import setup_logging
from .task5_recommender import DAY_TYPES, TravelRecommender

setup_logging("api")
logger = logging.getLogger(__name__)

_state: dict = {}
MONITORING_REPORT = config.REPORTS_DIR / "monitoring_report.json"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _state["regressor"], _state["classifier"] = load_champions()
    _state["card"] = load_model_card()
    _state["recommender"] = TravelRecommender.load()
    logger.info("API ready (regressor v%s, classifier v%s)", _state["card"]["regressor"]["version"],
                _state["card"]["classifier"]["version"])
    yield
    _state.clear()


app = FastAPI(title="I-94 Traffic Intelligence API (mock-up)", version="1.0", lifespan=lifespan)


class ConditionsRequest(BaseModel):
    date_time: datetime = Field(..., examples=["2018-10-15T08:00:00"])
    weather_main: str = Field("Clear", examples=["Clear"], description="One of " + ", ".join(config.WEATHER_CATEGORIES))
    temp_c: float = Field(10.0, ge=-50, le=50)
    rain_1h: float = Field(0.0, ge=0, le=500, description="mm in the last hour")
    snow_1h: float = Field(0.0, ge=0, le=50, description="mm in the last hour")
    clouds_all: int = Field(0, ge=0, le=100, description="% cloud cover")
    is_holiday: bool = False


class RecommendRequest(BaseModel):
    day_type: str = "weekday"
    weather_main: str = "Clear"
    month: int = Field(6, ge=1, le=12)
    earliest: int = Field(6, ge=0, le=23)
    latest: int = Field(20, ge=1, le=24)
    window_hours: int = Field(1, ge=1, le=6)


def _features(req: ConditionsRequest):
    try:
        return request_to_features(req.date_time, req.weather_main, req.temp_c, req.rain_1h, req.snow_1h,
                                  req.clouds_all, req.is_holiday)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_loaded": "regressor" in _state}


@app.get("/model-info")
def model_info() -> dict:
    return _state["card"]


@app.post("/predict/traffic-volume")
def predict_volume(req: ConditionsRequest) -> dict:
    volume = max(0.0, float(_state["regressor"].predict(_features(req))[0]))
    category = congestion_category(volume, _state["card"]["congestion_thresholds"])
    logger.info("Volume prediction for %s (%s): %.0f", req.date_time, req.weather_main, volume)
    return {"predicted_traffic_volume": round(volume), "congestion_category": category,
            "model_version": _state["card"]["regressor"]["version"]}


@app.post("/predict/risk")
def predict_risk(req: ConditionsRequest) -> dict:
    probability = float(_state["classifier"].predict_proba(_features(req))[0, 1])
    return {"high_risk_probability": round(probability, 4), "high_risk": probability >= 0.5,
            "model_version": _state["card"]["classifier"]["version"],
            "note": "PROXY label (high/severe congestion with severe or low-visibility weather); "
                    "not a prediction of real accidents."}


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict:
    if req.day_type not in DAY_TYPES:
        raise HTTPException(status_code=422, detail=f"day_type must be one of {DAY_TYPES}")
    try:
        return _state["recommender"].recommend(req.day_type, req.weather_main, req.month, req.earliest,
                                               req.latest, req.window_hours)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/monitoring/status")
def monitoring_status() -> Optional[dict]:
    """Latest PASS / ALERT outcome written by `python -m src.task6_monitoring`."""
    if not MONITORING_REPORT.exists():
        raise HTTPException(status_code=404, detail="No monitoring report yet; run src.task6_monitoring")
    return json.loads(MONITORING_REPORT.read_text(encoding="utf-8"))
