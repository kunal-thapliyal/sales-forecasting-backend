"""
utils/metrics.py
Evaluation metrics for time-series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%)."""
    actual, predicted = np.array(actual), np.array(predicted)
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Symmetric MAPE (%)."""
    actual, predicted = np.array(actual), np.array(predicted)
    denom = (np.abs(actual) + np.abs(predicted)) / 2
    mask = denom != 0
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / denom[mask]) * 100)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.array(actual) - np.array(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.array(actual) - np.array(predicted))))


def evaluate_all(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Return all metrics as a dict."""
    return {
        "MAPE":  round(mape(actual, predicted),  4),
        "SMAPE": round(smape(actual, predicted),  4),
        "RMSE":  round(rmse(actual, predicted),   2),
        "MAE":   round(mae(actual, predicted),    2),
    }


def select_best_model(results: Dict[str, Dict]) -> str:
    """
    Given {model_name: metrics_dict}, select the best model by MAPE.
    Falls back to SMAPE if MAPE is NaN.
    """
    best, best_score = None, float("inf")
    for model_name, metrics in results.items():
        score = metrics.get("MAPE", float("inf"))
        if np.isnan(score):
            score = metrics.get("SMAPE", float("inf"))
        if score < best_score:
            best_score = score
            best = model_name
    return best
