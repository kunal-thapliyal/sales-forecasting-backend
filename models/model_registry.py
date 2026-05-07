"""
models/model_registry.py
Orchestrates training of all 4 models per state, selects best model,
and maintains a registry mapping state → best model artifact.
"""
import warnings
warnings.filterwarnings("ignore")

import os, json, time
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *
from utils.metrics import evaluate_all, select_best_model
from models.sarima_model   import SARIMAForecaster
from models.prophet_model  import ProphetForecaster
from models.xgboost_model  import XGBoostForecaster
from models.lstm_model     import LSTMForecaster


REGISTRY_PATH = os.path.join(MODEL_DIR, "registry.json")


# ──────────────────────────────────────────────────────────────────────────────
# Train one state, all models
# ──────────────────────────────────────────────────────────────────────────────

def train_state(state: str,
                full_series: pd.Series,
                verbose: bool = True) -> Dict[str, Any]:
    """
    Trains all 4 models on a single state's weekly time series.
    Returns a dict with validation metrics and best model selection.
    """
    # ── Train / validation split ──────────────────────────────────────────────
    split_idx    = len(full_series) - VALIDATION_WEEKS
    train_series = full_series.iloc[:split_idx]
    val_series   = full_series.iloc[split_idx:]

    if verbose:
        print(f"\n{'='*60}")
        print(f"  STATE: {state}  |  train={len(train_series)}  val={len(val_series)}")
        print(f"{'='*60}")

    results   = {}   # model_name → metrics
    artifacts = {}   # model_name → fitted object

    # ── 1. SARIMA ─────────────────────────────────────────────────────────────
    try:
        t0    = time.time()
        sarima = SARIMAForecaster(state)
        metrics = sarima.validate(train_series, val_series)
        # Refit on full data for final model
        sarima.fit(full_series)
        results["SARIMA"]   = metrics
        artifacts["SARIMA"] = sarima
        if verbose:
            print(f"  SARIMA  → MAPE={metrics['MAPE']:.2f}%  [{time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  SARIMA  → FAILED: {e}")

    # ── 2. Prophet ────────────────────────────────────────────────────────────
    try:
        t0      = time.time()
        prophet = ProphetForecaster(state)
        metrics = prophet.validate(train_series, val_series)
        prophet.fit(full_series)
        results["Prophet"]   = metrics
        artifacts["Prophet"] = prophet
        if verbose:
            print(f"  Prophet → MAPE={metrics['MAPE']:.2f}%  [{time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  Prophet → FAILED: {e}")

    # ── 3. XGBoost ────────────────────────────────────────────────────────────
    try:
        t0      = time.time()
        xgb_m   = XGBoostForecaster(state)
        metrics = xgb_m.validate(train_series, val_series)
        xgb_m.fit(full_series)
        results["XGBoost"]   = metrics
        artifacts["XGBoost"] = xgb_m
        if verbose:
            print(f"  XGBoost → MAPE={metrics['MAPE']:.2f}%  [{time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  XGBoost → FAILED: {e}")

    # ── 4. LSTM ───────────────────────────────────────────────────────────────
    try:
        t0      = time.time()
        lstm    = LSTMForecaster(state)
        metrics = lstm.validate(train_series, val_series)
        lstm.fit(full_series)
        results["LSTM"]   = metrics
        artifacts["LSTM"] = lstm
        if verbose:
            print(f"  LSTM    → MAPE={metrics['MAPE']:.2f}%  [{time.time()-t0:.1f}s]")
    except Exception as e:
        print(f"  LSTM    → FAILED: {e}")

    # ── Select best model ─────────────────────────────────────────────────────
    best = select_best_model(results)
    if verbose:
        print(f"  ✓ Best model: {best}")

    # ── Save best model artifact ──────────────────────────────────────────────
    best_artifact = artifacts[best]
    best_artifact.save(MODEL_DIR)

    # Save all model artifacts (optional, for later comparison)
    for name, art in artifacts.items():
        if name != best:
            art.save(MODEL_DIR)

    return {
        "state":       state,
        "best_model":  best,
        "val_metrics": {m: {k: float(v) for k, v in r.items()}
                        for m, r in results.items()},
        "best_mape":   float(results[best]["MAPE"]),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Train all states
# ──────────────────────────────────────────────────────────────────────────────

def train_all(panel: pd.DataFrame,
              states: list = None,
              verbose: bool = True) -> Dict[str, Any]:
    """
    Trains all models for all states (or a subset).
    Returns registry dict and saves it to REGISTRY_PATH.
    """
    if states is None:
        states = sorted(panel.columns.tolist())

    registry = {}
    summary  = []

    for state in tqdm(states, desc="Training states"):
        series = panel[state].dropna()
        try:
            result = train_state(state, series, verbose=verbose)
            registry[state] = result
            summary.append(result)
        except Exception as e:
            print(f"  [{state}] FATAL ERROR: {e}")

    # Persist registry
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2, default=str)
    print(f"\n[Registry] Saved → {REGISTRY_PATH}")

    # Print summary table
    df_sum = pd.DataFrame(summary)[["state", "best_model", "best_mape"]]
    df_sum = df_sum.sort_values("best_mape")
    print("\n" + "="*50)
    print("MODEL SELECTION SUMMARY")
    print("="*50)
    print(df_sum.to_string(index=False))
    print("\nBest model distribution:")
    print(df_sum["best_model"].value_counts().to_string())

    return registry


# ──────────────────────────────────────────────────────────────────────────────
# Load registry
# ──────────────────────────────────────────────────────────────────────────────

def load_registry() -> Dict[str, Any]:
    if not os.path.exists(REGISTRY_PATH):
        raise FileNotFoundError(
            f"Registry not found at {REGISTRY_PATH}. Run train_all() first."
        )
    with open(REGISTRY_PATH) as f:
        return json.load(f)


def load_best_model(state: str):
    """Load the best model artifact for a given state."""
    registry = load_registry()
    if state not in registry:
        raise ValueError(f"State '{state}' not found in registry. "
                         f"Available: {list(registry.keys())}")

    best_model_name = registry[state]["best_model"]
    loaders = {
        "SARIMA":  SARIMAForecaster.load,
        "Prophet": ProphetForecaster.load,
        "XGBoost": XGBoostForecaster.load,
        "LSTM":    LSTMForecaster.load,
    }
    return loaders[best_model_name](state, MODEL_DIR), best_model_name
