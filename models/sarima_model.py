"""
models/sarima_model.py
SARIMA forecasting using pmdarima's auto_arima for automatic order selection.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib, os
import pmdarima as pm
from typing import Tuple, Dict, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *
from utils.metrics import evaluate_all


class SARIMAForecaster:
    """
    Wraps pmdarima auto_arima with seasonal period = 52 (weekly annual cycle).
    Works on log-transformed data to handle scale and heteroscedasticity.
    """

    def __init__(self, state: str):
        self.state     = state
        self.model     = None
        self.log_mean_ = None   # for back-transform bias correction
        self.log_std_  = None

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, train_series: pd.Series) -> "SARIMAForecaster":
        """
        train_series: pd.Series with DatetimeIndex (weekly), raw sales values.
        """
        log_series = np.log1p(train_series.dropna())
        self.log_mean_ = log_series.mean()
        self.log_std_  = log_series.std()

        self.model = pm.auto_arima(
            log_series,
            start_p=1, start_q=1,
            max_p=SARIMA_MAX_P, max_q=SARIMA_MAX_Q,
            d=None,                     # auto-detect integration order
            max_d=SARIMA_MAX_D,
            seasonal=True,
            m=SARIMA_SEASONAL_PERIOD,
            start_P=0, start_Q=0,
            max_P=1, max_Q=1, max_D=1,  # keep search tractable
            D=None,
            information_criterion="aic",
            stepwise=True,              # Hyndman stepwise search
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
            n_jobs=1,
        )
        print(f"  [SARIMA] {self.state}: order={self.model.order}  "
              f"seasonal_order={self.model.seasonal_order}  AIC={self.model.aic():.1f}")
        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, n_periods: int = FORECAST_HORIZON,
                return_conf_int: bool = True
                ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Returns (forecast_raw, conf_int_raw) where conf_int_raw has shape (n,2).
        All values are back-transformed from log scale.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted yet.")

        if return_conf_int:
            fc_log, ci_log = self.model.predict(
                n_periods=n_periods, return_conf_int=True, alpha=0.05
            )
            fc  = np.expm1(fc_log)
            ci  = np.expm1(ci_log)
            return fc, ci
        else:
            fc_log = self.model.predict(n_periods=n_periods)
            return np.expm1(fc_log), None

    def predict_in_sample(self, n_val: int) -> np.ndarray:
        """Re-predict last n_val steps in-sample for validation."""
        fc_log = self.model.predict_in_sample()
        return np.expm1(fc_log[-n_val:])

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self, train_series: pd.Series,
                 val_series: pd.Series) -> Dict[str, float]:
        """
        Fits on train, forecasts len(val_series) steps, returns metrics.
        """
        self.fit(train_series)
        preds, _ = self.predict(n_periods=len(val_series))
        return evaluate_all(val_series.values, preds)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str = MODEL_DIR) -> str:
        path = os.path.join(directory, f"{self.state}_sarima.pkl")
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, state: str, directory: str = MODEL_DIR) -> "SARIMAForecaster":
        path = os.path.join(directory, f"{state}_sarima.pkl")
        return joblib.load(path)
