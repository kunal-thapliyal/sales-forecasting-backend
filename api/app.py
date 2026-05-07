import warnings
warnings.filterwarnings("ignore")

import os, sys, time
from datetime import datetime
from typing import List, Optional, Dict, Any
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import *
from models.model_registry import load_registry, load_best_model

try:
    from models.model_registry import REGISTRY_PATH
except ImportError:
    REGISTRY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "artifacts", "registry.json")

from models.sarima_model  import SARIMAForecaster
from models.prophet_model import ProphetForecaster
from models.xgboost_model import XGBoostForecaster
from models.lstm_model    import LSTMForecaster

app = FastAPI(title="Sales Forecasting API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@lru_cache(maxsize=10)
def _get_model(state: str):
    try:
        model, model_name = load_best_model(state)
        return model, model_name
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model for '{state}' not found: {e}")

# --- SCHEMAS ---
class ForecastPoint(BaseModel):
    date: str
    forecast: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    week_number: int

class ForecastResponse(BaseModel):
    state: str
    model_used: str
    horizon_weeks: int
    generated_at: str
    forecast: List[ForecastPoint]
    val_metrics: Optional[Dict[str, float]] = None

class BatchForecastRequest(BaseModel):
    states: List[str]
    horizon_weeks: int = Field(default=8, ge=1, le=52)

class BatchForecastResponse(BaseModel):
    results: List[ForecastResponse]
    failed: List[str]
    total_ms: float

class StateInfo(BaseModel):
    state: str
    best_model: str
    best_mape: float
    val_metrics: Dict[str, Any]

class RegistryResponse(BaseModel):
    total_states: int
    states: List[StateInfo]
    model_distribution: Dict[str, int]

def _future_dates(n: int) -> pd.DatetimeIndex:
    today = pd.Timestamp.today().normalize()
    days_ahead = (6 - today.dayofweek) % 7
    if days_ahead == 0: days_ahead = 7
    return pd.date_range(start=today + pd.Timedelta(days=days_ahead), periods=n, freq="W-SUN")

# --- ROUTES ---
@app.get("/health")
def health():
    return {"status": "healthy", "models_in_cache": _get_model.cache_info().currsize}

@app.get("/registry", response_model=RegistryResponse)
def get_registry():
    try:
        registry = load_registry()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    states = []
    model_dist: Dict[str, int] = {}
    for state, info in registry.items():
        states.append(StateInfo(state=state, best_model=info["best_model"], best_mape=info["best_mape"], val_metrics=info["val_metrics"]))
        model_dist[info["best_model"]] = model_dist.get(info["best_model"], 0) + 1
    return RegistryResponse(total_states=len(states), states=sorted(states, key=lambda x: x.state), model_distribution=model_dist)

@app.post("/forecast/batch", response_model=BatchForecastResponse)
def batch_forecast(request: BatchForecastRequest):
    t0 = time.time()
    results, failed = [], []
    for state in request.states:
        try:
            results.append(forecast_state(state=state, horizon=request.horizon_weeks))
        except Exception as e:
            failed.append(f"{state}: {str(e)}")
    return BatchForecastResponse(results=results, failed=failed, total_ms=round((time.time() - t0) * 1000, 1))

@app.get("/forecast/{state}/all-models")
def forecast_all_models(state: str, horizon: int = Query(default=8, ge=1, le=52)):
    state = state.strip().title()
    try:
        registry = load_registry()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Registry not found")
    if state not in registry:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")

    loaders = {"SARIMA": SARIMAForecaster.load, "Prophet": ProphetForecaster.load, "XGBoost": XGBoostForecaster.load, "LSTM": LSTMForecaster.load}
    fut_dates = _future_dates(horizon)
    all_results = {}
    val_metrics = registry[state].get("val_metrics", {})

    for name, loader in loaders.items():
        try:
            m = loader(state, MODEL_DIR)
            fc, ci = m.predict(n_periods=horizon)
            all_results[name] = {"forecast": [round(float(v), 2) for v in fc], "dates": [d.strftime("%Y-%m-%d") for d in fut_dates], "val_metrics": val_metrics.get(name, {}), "is_best": name == registry[state]["best_model"]}
        except Exception as e:
            all_results[name] = {"error": str(e)}

    return {"state": state, "best_model": registry[state]["best_model"], "horizon_weeks": horizon, "models": all_results}

@app.get("/forecast/{state}", response_model=ForecastResponse)
def forecast_state(state: str, horizon: int = Query(default=8, ge=1, le=52)):
    state = state.strip().title()
    model, model_name = _get_model(state)
    try:
        fc, ci = model.predict(n_periods=horizon)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {e}")

    fut_dates = _future_dates(horizon)
    points = []
    for i, (d, f) in enumerate(zip(fut_dates, fc)):
        lower, upper = None, None
        try:
            if ci is not None:
                if hasattr(ci, "shape") and len(ci.shape) == 2:
                    lower, upper = float(ci[i, 0]), float(ci[i, 1])
                elif isinstance(ci, (list, tuple)):
                    lower, upper = float(ci[i][0]), float(ci[i][1])
        except Exception:
            pass 
        points.append(ForecastPoint(date=d.strftime("%Y-%m-%d"), forecast=round(float(f), 2), week_number=i + 1))
        
    # ── FIXED: Added generated_at and val_metrics mapping back! ──
    val_metrics = None
    try:
        reg = load_registry()
        if state in reg:
            best_m = reg[state]["best_model"]
            val_metrics = {k: round(v, 4) for k, v in reg[state]["val_metrics"][best_m].items()}
    except Exception:
        pass

    return ForecastResponse(
        state=state, 
        model_used=model_name, 
        horizon_weeks=horizon, 
        generated_at=datetime.utcnow().isoformat() + "Z", 
        forecast=points,
        val_metrics=val_metrics
    )