"""
models/prophet_model.py
Facebook Prophet wrapper for weekly sales forecasting.
Prophet handles irregular dates natively — no resampling needed at input.
We feed resampled weekly data for consistency, but Prophet tolerates gaps.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib, os
from typing import Tuple, Dict, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *
from utils.metrics import evaluate_all

# Suppress Stan / cmdstanpy output
import logging
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

from prophet import Prophet


class ProphetForecaster:
    """
    Multiplicative Prophet model with annual seasonality, COVID regressors,
    and US holiday events.
    """

    def __init__(self, state: str):
        self.state   = state
        self.model   = None
        self._last_train_ds = None

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _to_prophet_df(series: pd.Series) -> pd.DataFrame:
        """Convert pd.Series (DatetimeIndex, raw values) to Prophet format."""
        df = series.reset_index()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        # Log-transform target (multiplicative structure on raw is same as
        # additive on log, but Prophet's built-in multiplicative mode is simpler)
        df["y"] = np.log1p(df["y"])
        return df

    @staticmethod
    def _covid_regressor(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["covid"] = (
            (df["ds"] >= pd.Timestamp(COVID_START)) &
            (df["ds"] <= pd.Timestamp(COVID_END))
        ).astype(float)
        return df

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, train_series: pd.Series) -> "ProphetForecaster":
        train_df = self._to_prophet_df(train_series.dropna())
        train_df = self._covid_regressor(train_df)
        self._last_train_ds = train_df["ds"].max()

        m = Prophet(**PROPHET_PARAMS)
        m.add_regressor("covid", standardize=False)

        # Add US country holidays
        m.add_country_holidays(country_name="US")

        m.fit(train_df, iter=500)
        self.model = m
        print(f"  [Prophet] {self.state}: fitted  "
              f"changepoints={len(m.changepoints)}")
        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, n_periods: int = FORECAST_HORIZON
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (forecast_raw, conf_int_raw).
        conf_int_raw has shape (n_periods, 2): [[lower, upper], ...]
        """
        if self.model is None:
            raise RuntimeError("Model not fitted.")

        # Build future dataframe
        future = self.model.make_future_dataframe(
            periods=n_periods, freq="W-SUN", include_history=False
        )
        future = self._covid_regressor(future)
        forecast = self.model.predict(future)

        fc  = np.expm1(forecast["yhat"].values[-n_periods:])
        ci  = np.expm1(
            forecast[["yhat_lower", "yhat_upper"]].values[-n_periods:]
        )
        return fc, ci

    def predict_val(self, val_index: pd.DatetimeIndex) -> np.ndarray:
        """Predict for specific future dates (validation)."""
        future = pd.DataFrame({"ds": val_index})
        future = self._covid_regressor(future)
        forecast = self.model.predict(future)
        return np.expm1(forecast["yhat"].values)

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self, train_series: pd.Series,
                 val_series: pd.Series) -> Dict[str, float]:
        self.fit(train_series)
        preds = self.predict_val(val_series.index)
        return evaluate_all(val_series.values, preds)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str = MODEL_DIR) -> str:
        path = os.path.join(directory, f"{self.state}_prophet.pkl")
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, state: str, directory: str = MODEL_DIR) -> "ProphetForecaster":
        path = os.path.join(directory, f"{state}_prophet.pkl")
        return joblib.load(path)
