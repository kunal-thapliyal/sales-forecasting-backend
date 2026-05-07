"""
utils/preprocessing.py
Handles all data loading, cleaning, resampling, and feature engineering.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import holidays
from typing import Tuple, Dict
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD & VALIDATE RAW DATA
# ──────────────────────────────────────────────────────────────────────────────

def load_raw(path: str = RAW_FILE) -> pd.DataFrame:
    """Load the raw Excel file and do type coercion."""
    df = pd.read_excel(path)
    df[DATE_COL]   = pd.to_datetime(df[DATE_COL])
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df[STATE_COL]  = df[STATE_COL].astype(str).str.strip()
    print(f"[load] Rows={len(df):,}  States={df[STATE_COL].nunique()}  "
          f"DateRange={df[DATE_COL].min().date()} → {df[DATE_COL].max().date()}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. RESAMPLE EACH STATE TO REGULAR WEEKLY GRID
# ──────────────────────────────────────────────────────────────────────────────

def resample_state(df_state: pd.DataFrame) -> pd.Series:
    """
    Given one state's data (irregular timestamps), resample to weekly Sunday
    grid. Aggregates duplicate dates by mean, then forward-fills single gaps.
    """
    s = (
        df_state
        .set_index(DATE_COL)[TARGET_COL]
        .resample(RESAMPLE_FREQ)
        .mean()                          # aggregate if multiple records in same week
    )
    # Forward-fill isolated missing weeks (≤2 consecutive), then interpolate rest
    s = s.ffill(limit=2)
    s = s.interpolate(method="time")
    return s


def build_weekly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a wide DataFrame: index=Date (weekly), columns=States.
    """
    states = sorted(df[STATE_COL].unique())
    panels = {}
    for state in states:
        sub = df[df[STATE_COL] == state].copy()
        panels[state] = resample_state(sub)
    panel = pd.DataFrame(panels)
    print(f"[resample] Weekly panel shape: {panel.shape}  "
          f"NaN remaining: {panel.isna().sum().sum()}")
    return panel


# ──────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────────

def _us_holiday_weeks(index: pd.DatetimeIndex) -> pd.Series:
    """Returns 1 if the week-ending Sunday contains a major US holiday."""
    us_hols = holidays.UnitedStates(years=index.year.unique().tolist())
    hol_set = set(pd.to_datetime(list(us_hols.keys())))
    flags = []
    for week_end in index:
        week_start = week_end - pd.Timedelta(days=6)
        week_dates = pd.date_range(week_start, week_end, freq="D")
        flags.append(int(any(d in hol_set for d in week_dates)))
    return pd.Series(flags, index=index, name="holiday_flag")


def make_features(series: pd.Series, state: str = "") -> pd.DataFrame:
    """
    Build a rich feature DataFrame from a single state's weekly time series.

    Features:
      • Lag values (1w, 4w, 7w, 13w, 26w)
      • Rolling mean & std (4w, 8w, 13w, 26w)
      • Calendar: week_of_year, month, quarter, year
      • COVID anomaly flag
      • US holiday flag
      • Log-target (for scale stabilisation)
    """
    df = pd.DataFrame({"y": series})
    df.index.name = DATE_COL

    # Log target (stabilise variance)
    df["log_y"] = np.log1p(df["y"])

    # Lag features (on log scale)
    for lag in LAG_WEEKS:
        df[f"lag_{lag}w"] = df["log_y"].shift(lag)

    # Rolling statistics (on log scale, computed on past only → shift(1) avoids leakage)
    for win in ROLLING_WINDOWS:
        df[f"roll_mean_{win}w"] = df["log_y"].shift(1).rolling(win, min_periods=win//2).mean()
        df[f"roll_std_{win}w"]  = df["log_y"].shift(1).rolling(win, min_periods=win//2).std()

    # Calendar
    df["week_of_year"] = df.index.isocalendar().week.astype(int)
    df["month"]        = df.index.month
    df["quarter"]      = df.index.quarter
    df["year"]         = df.index.year
    df["year_trend"]   = (df["year"] - df["year"].min())   # numeric trend

    # COVID flag
    df["covid_flag"] = (
        (df.index >= pd.Timestamp(COVID_START)) &
        (df.index <= pd.Timestamp(COVID_END))
    ).astype(int)

    # Holiday flag
    df["holiday_flag"] = _us_holiday_weeks(df.index)

    # Fourier terms for annual seasonality (helps tree models)
    for k in [1, 2, 3]:
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * df["week_of_year"] / 52)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * df["week_of_year"] / 52)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / VALIDATION SPLIT (time-aware, no leakage)
# ──────────────────────────────────────────────────────────────────────────────

def time_split(df: pd.DataFrame,
               val_weeks: int = VALIDATION_WEEKS
               ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits df (feature DataFrame with index=Date) into train and validation.
    Validation = last `val_weeks` rows. Zero data leakage guaranteed because
    all lag/rolling features are shifted forward.
    """
    split_idx = len(df) - val_weeks
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def get_xy(df_feat: pd.DataFrame,
           feature_cols: list
           ) -> Tuple[pd.DataFrame, pd.Series]:
    """Drop NaN rows and return X, log_y."""
    clean = df_feat.dropna(subset=feature_cols + ["log_y"])
    return clean[feature_cols], clean["log_y"]


# ──────────────────────────────────────────────────────────────────────────────
# 5. FULL PIPELINE ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def build_all_features(raw_path: str = RAW_FILE
                       ) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Full preprocessing pipeline.
    Returns:
        panel      – wide weekly DataFrame (index=Date, cols=States)
        feat_dict  – {state: feature_DataFrame}
    """
    df    = load_raw(raw_path)
    panel = build_weekly_panel(df)

    feat_dict = {}
    for state in panel.columns:
        feat_dict[state] = make_features(panel[state], state=state)

    # Persist processed panel
    panel.to_parquet(PROCESSED_FILE)
    print(f"[preprocess] Saved weekly panel → {PROCESSED_FILE}")

    return panel, feat_dict


# ──────────────────────────────────────────────────────────────────────────────
# 6. FEATURE COLUMN REGISTRY
# ──────────────────────────────────────────────────────────────────────────────

def get_feature_cols() -> list:
    """Returns the canonical list of ML feature columns (for XGBoost / LSTM)."""
    lag_cols     = [f"lag_{l}w"          for l in LAG_WEEKS]
    roll_mean    = [f"roll_mean_{w}w"    for w in ROLLING_WINDOWS]
    roll_std     = [f"roll_std_{w}w"     for w in ROLLING_WINDOWS]
    calendar     = ["week_of_year", "month", "quarter", "year", "year_trend",
                    "covid_flag", "holiday_flag"]
    fourier      = [f"sin_{k}" for k in [1,2,3]] + [f"cos_{k}" for k in [1,2,3]]
    return lag_cols + roll_mean + roll_std + calendar + fourier
