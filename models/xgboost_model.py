"""
models/xgboost_model.py
XGBoost with lag/calendar features for weekly sales forecasting.
Uses recursive multi-step forecasting strategy (predict t+1, append, predict t+2...).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib, os
from typing import Tuple, Dict, List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *
from utils.preprocessing import make_features, get_feature_cols
from utils.metrics import evaluate_all

import xgboost as xgb


FEATURE_COLS = get_feature_cols()


class XGBoostForecaster:
    """
    XGBoost model trained on lag + calendar features.
    Recursive multi-step strategy: each step's prediction is appended to
    history before computing features for the next step.
    """

    def __init__(self, state: str):
        self.state      = state
        self.model      = None
        self._history   = None   # full training series (raw), for recursion

    # ── Feature builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_features(series: pd.Series) -> pd.DataFrame:
        feat = make_features(series)
        return feat

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, train_series: pd.Series,
            val_series: Optional[pd.Series] = None) -> "XGBoostForecaster":
        """
        train_series: raw weekly sales (DatetimeIndex).
        val_series  : optional; if provided, used for early stopping.
        """
        from typing import Optional

        self._history = train_series.copy()

        feat_df = self._build_features(train_series)
        clean   = feat_df.dropna(subset=FEATURE_COLS + ["log_y"])
        X_train = clean[FEATURE_COLS]
        y_train = clean["log_y"]

        params = {k: v for k, v in XGB_PARAMS.items()}
        # Handle GPU availability gracefully
        try:
            import torch
            if not torch.cuda.is_available():
                params["device"] = "cpu"
        except ImportError:
            params["device"] = "cpu"

        self.model = xgb.XGBRegressor(**params)

        if val_series is not None and len(val_series) > 0:
            feat_val  = self._build_features(
                pd.concat([train_series, val_series])
            )
            clean_val = feat_val.iloc[len(train_series):].dropna(
                subset=FEATURE_COLS
            )
            X_val = clean_val[FEATURE_COLS]
            y_val = clean_val["log_y"] if "log_y" in clean_val else \
                    np.log1p(val_series.values[:len(clean_val)])

            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=XGB_EARLY_STOPPING,
                verbose=False,
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)

        print(f"  [XGBoost] {self.state}: best_ntree={self.model.best_iteration or params['n_estimators']}")
        return self

    # ── Recursive multi-step prediction ───────────────────────────────────────

    def predict(self, n_periods: int = FORECAST_HORIZON
                ) -> Tuple[np.ndarray, None]:
        """
        Recursive strategy: generate one step, append predicted value to
        history, recompute features, repeat.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted.")

        history  = self._history.copy()
        preds_log = []

        for step in range(n_periods):
            next_date  = history.index[-1] + pd.Timedelta(weeks=1)
            # Extend series with NaN placeholder for the forecasted date
            extended   = pd.concat([history, pd.Series([np.nan], index=[next_date])])
            feat_df    = self._build_features(extended)
            last_feat  = feat_df.iloc[[-1]][FEATURE_COLS]

            if last_feat.isnull().any().any():
                # fill any remaining NaN with column medians from training
                last_feat = last_feat.fillna(feat_df[FEATURE_COLS].median())

            pred_log   = self.model.predict(last_feat)[0]
            preds_log.append(pred_log)

            # Append predicted (raw) value to history for next step
            pred_raw   = np.expm1(pred_log)
            history    = pd.concat([history, pd.Series([pred_raw], index=[next_date])])

        return np.expm1(np.array(preds_log)), None

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self, train_series: pd.Series,
                 val_series: pd.Series) -> Dict[str, float]:
        self.fit(train_series, val_series)
        preds, _ = self.predict(n_periods=len(val_series))
        return evaluate_all(val_series.values, preds)

    # ── Feature importance ────────────────────────────────────────────────────

    def feature_importance(self) -> pd.Series:
        if self.model is None:
            return pd.Series()
        return pd.Series(
            self.model.feature_importances_,
            index=FEATURE_COLS
        ).sort_values(ascending=False)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str = MODEL_DIR) -> str:
        path = os.path.join(directory, f"{self.state}_xgboost.pkl")
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, state: str, directory: str = MODEL_DIR) -> "XGBoostForecaster":
        path = os.path.join(directory, f"{state}_xgboost.pkl")
        return joblib.load(path)


