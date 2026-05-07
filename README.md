# 🔮 Time Series Forecasting System
## US State Beverage Sales — Production-Ready Multi-Model Forecasting + REST API

---

## Project Structure

```
forecasting_system/
├── config/
│   └── settings.py          # All hyperparameters & paths (single source of truth)
├── utils/
│   ├── preprocessing.py     # Data loading, resampling, feature engineering
│   └── metrics.py           # MAPE, SMAPE, RMSE, MAE + model selection logic
├── models/
│   ├── sarima_model.py      # Auto-ARIMA with seasonal period=52
│   ├── prophet_model.py     # Facebook Prophet (multiplicative, COVID regressor)
│   ├── xgboost_model.py     # XGBoost with recursive multi-step forecasting
│   ├── lstm_model.py        # PyTorch LSTM (GPU-accelerated on T4)
│   └── model_registry.py   # Orchestrator: trains all models, selects best per state
├── api/
│   └── app.py               # FastAPI REST API with full Swagger docs
├── notebooks/
│   └── Forecasting_Colab.ipynb   # Complete Google Colab notebook
├── data/                    # Put your Excel file here
├── train_pipeline.py        # CLI entry point for training
└── requirements.txt
```

---

## Quickstart on Google Colab (T4 GPU)

### 1. Open the notebook
Upload `forecasting_system.zip` to Colab and run `notebooks/Forecasting_Colab.ipynb`

### 2. Or run manually:

```python
# In Colab cell:
!pip install pmdarima prophet xgboost fastapi uvicorn pydantic holidays tqdm nest-asyncio pyngrok

import sys
sys.path.insert(0, '/content/forecasting_system')

# Step 1: Preprocess
from utils.preprocessing import build_all_features
panel, feat_dict = build_all_features('data/Forecasting_Case-_Study.xlsx')

# Step 2: Train all models (all 43 states)
from models.model_registry import train_all
registry = train_all(panel)

# Step 3: Forecast a single state
from models.model_registry import load_best_model
model, model_name = load_best_model('California')
forecast, conf_int = model.predict(n_periods=8)
print(forecast)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Health check + cached models |
| GET | `/states` | List all available states |
| GET | `/registry` | Full model registry with metrics |
| GET | `/forecast/{state}?horizon=8` | Forecast next N weeks for a state |
| POST | `/forecast/batch` | Forecast multiple states at once |
| GET | `/forecast/{state}/all-models` | Compare all 4 models for a state |

### Example Requests

```bash
# Single state forecast
curl http://localhost:8000/forecast/California?horizon=8

# Batch forecast
curl -X POST http://localhost:8000/forecast/batch \
  -H "Content-Type: application/json" \
  -d '{"states": ["Texas", "Florida", "New York"], "horizon_weeks": 8}'

# All models comparison
curl http://localhost:8000/forecast/California/all-models
```

---

## Architecture Decisions

### Why log-transformation?
Sales values span $10M–$985M across states. Log-transform stabilises variance and
makes the additive model assumption valid (stabilises heteroscedasticity).

### Why irregular → weekly resampling?
Raw data has irregular dates (gaps of 1–21 days). All models require a consistent
time grid. Resampling to W-SUN (weekly, Sunday-ending) matches the dominant day
pattern in the data (66% of dates are Sundays).

### Why recursive multi-step for XGBoost/LSTM?
Direct multi-output would require 8 separate models. Recursive uses one model and
iteratively appends predictions to history, trading a small error accumulation for
simplicity and consistency. At 8 steps (8 weeks), error accumulation is minimal.

### Why MAPE for model selection?
States differ in magnitude by 48×. RMSE would always favour large-magnitude states.
MAPE normalises for scale, making it a fair comparison across Vermont ($14M/week)
and Texas ($687M/week).

### COVID handling
A binary `covid_flag` feature is added for March–July 2020. Prophet additionally
uses its changepoint detection to automatically find the COVID structural break.
SARIMA handles it implicitly via the differencing operator.

---

## Configuration

All hyperparameters live in `config/settings.py`:

```python
FORECAST_HORIZON = 8           # weeks ahead
VALIDATION_WEEKS = 8           # hold-out window
LSTM_LOOKBACK    = 16          # sequence length
LSTM_EPOCHS      = 150         # with early stopping
XGB_PARAMS       = {...}       # full XGBoost config
SARIMA_SEASONAL_PERIOD = 52   # annual weekly cycle
```

---

## Expected Training Time (Colab T4)

| Model | Per State | 43 States |
|-------|-----------|-----------|
| SARIMA | ~1-3 min | ~60-90 min |
| Prophet | ~20 sec | ~15 min |
| XGBoost | ~10 sec | ~7 min |
| LSTM | ~30 sec | ~22 min |
| **Total** | **~5 min** | **~30-45 min** |

> **Tip:** Run the subset option (5 states) for testing before full training.
