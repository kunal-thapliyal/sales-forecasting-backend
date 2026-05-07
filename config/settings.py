"""
config/settings.py
Central configuration for the forecasting system.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR       = os.path.join(BASE_DIR, "data")
MODEL_DIR      = os.path.join(BASE_DIR, "models", "artifacts")
RESULTS_DIR    = os.path.join(BASE_DIR, "models", "results")

os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Data ───────────────────────────────────────────────────────────────────────
RAW_FILE       = os.path.join(DATA_DIR, "Forecasting_Case-_Study.xlsx")
PROCESSED_FILE = os.path.join(DATA_DIR, "processed_weekly.parquet")
RESAMPLE_FREQ  = "W-SUN"          # Week ending Sunday (dominant day in data)

# ── Forecasting ────────────────────────────────────────────────────────────────
FORECAST_HORIZON = 8              # weeks ahead
VALIDATION_WEEKS = 8              # hold-out window for model selection
TARGET_COL       = "Total"
DATE_COL         = "Date"
STATE_COL        = "State"

# ── Lag / Rolling feature windows ─────────────────────────────────────────────
LAG_WEEKS        = [1, 4, 7, 13, 26]   # 1w, 1m, ~2m, 1q, 6m
ROLLING_WINDOWS  = [4, 8, 13, 26]      # 1m, 2m, 1q, 6m

# ── COVID anomaly flag ─────────────────────────────────────────────────────────
COVID_START = "2020-03-01"
COVID_END   = "2020-07-01"

# ── SARIMA search space ────────────────────────────────────────────────────────
SARIMA_MAX_P = 2
SARIMA_MAX_Q = 2
SARIMA_MAX_D = 1
SARIMA_SEASONAL_PERIOD = 52

# ── XGBoost ────────────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     500,
    "learning_rate":    0.05,
    "max_depth":        4,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "random_state":     42,
    "n_jobs":          -1,
    "tree_method":      "hist",   # fast on GPU/CPU
    "device":           "cuda",   # auto-falls back to cpu
}
XGB_EARLY_STOPPING = 50

# ── LSTM ───────────────────────────────────────────────────────────────────────
LSTM_LOOKBACK    = 16     # weeks of history as input sequence
LSTM_HIDDEN      = 64
LSTM_LAYERS      = 2
LSTM_DROPOUT     = 0.3
LSTM_EPOCHS      = 150
LSTM_BATCH       = 16
LSTM_LR          = 1e-3
LSTM_PATIENCE    = 20     # early stopping patience

# ── Prophet ────────────────────────────────────────────────────────────────────
PROPHET_PARAMS = {
    "yearly_seasonality":  True,
    "weekly_seasonality":  False,
    "daily_seasonality":   False,
    "seasonality_mode":    "multiplicative",
    "changepoint_prior_scale":    0.1,
    "seasonality_prior_scale":    10.0,
    "interval_width":             0.95,
}

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Random seed ────────────────────────────────────────────────────────────────
SEED = 42
