"""
models/lstm_model.py
PyTorch LSTM for weekly sales forecasting.
Sequence-to-one architecture with multi-step recursive inference.
Runs on GPU (T4) when available, auto-falls back to CPU.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib, os
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import *
from utils.preprocessing import make_features, get_feature_cols
from utils.metrics import evaluate_all

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURE_COLS = get_feature_cols()


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class SalesSequenceDataset(Dataset):
    """Sliding window dataset for LSTM training."""

    def __init__(self, X: np.ndarray, y: np.ndarray, lookback: int = LSTM_LOOKBACK):
        self.X        = torch.tensor(X, dtype=torch.float32)
        self.y        = torch.tensor(y, dtype=torch.float32)
        self.lookback = lookback

    def __len__(self):
        return len(self.y) - self.lookback

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.lookback]
        y_val = self.y[idx + self.lookback]
        return x_seq, y_val


# ──────────────────────────────────────────────────────────────────────────────
# Model Architecture
# ──────────────────────────────────────────────────────────────────────────────

class LSTMNet(nn.Module):
    def __init__(self, input_dim: int,
                 hidden_dim: int  = LSTM_HIDDEN,
                 num_layers: int  = LSTM_LAYERS,
                 dropout: float   = LSTM_DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        out    = self.dropout(out[:, -1, :])   # last timestep
        return self.head(out).squeeze(-1)


# ──────────────────────────────────────────────────────────────────────────────
# Forecaster
# ──────────────────────────────────────────────────────────────────────────────

class LSTMForecaster:
    """
    LSTM forecaster with StandardScaler on features and log-target.
    Recursive multi-step prediction.
    """

    def __init__(self, state: str):
        self.state       = state
        self.net         = None
        self.scaler_X    = StandardScaler()
        self.scaler_y    = StandardScaler()
        self._history    = None

    # ── Feature matrix ────────────────────────────────────────────────────────

    @staticmethod
    def _build_feat_matrix(series: pd.Series) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        feat   = make_features(series)
        clean  = feat.dropna(subset=FEATURE_COLS + ["log_y"])
        X      = clean[FEATURE_COLS].values.astype(np.float32)
        y      = clean["log_y"].values.astype(np.float32)
        return X, y, clean.index

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, train_series: pd.Series,
            val_series: Optional[pd.Series] = None) -> "LSTMForecaster":

        self._history = train_series.copy()

        X, y, _ = self._build_feat_matrix(train_series)

        # Scale
        X_sc = self.scaler_X.fit_transform(X)
        y_sc = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        n_train = len(X_sc) - (VALIDATION_WEEKS if val_series is None else 0)
        X_tr, y_tr = X_sc[:n_train], y_sc[:n_train]
        X_vl, y_vl = X_sc[n_train:], y_sc[n_train:]

        ds_tr = SalesSequenceDataset(X_tr, y_tr, LSTM_LOOKBACK)
        dl_tr = DataLoader(ds_tr, batch_size=LSTM_BATCH, shuffle=True,
                           drop_last=True if len(ds_tr) > LSTM_BATCH else False)

        self.net = LSTMNet(input_dim=X.shape[1]).to(DEVICE)
        opt      = torch.optim.Adam(self.net.parameters(), lr=LSTM_LR,
                                    weight_decay=1e-4)
        sched    = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=10, factor=0.5, min_lr=1e-5
        )
        loss_fn  = nn.HuberLoss()

        best_loss  = float("inf")
        patience_c = 0
        best_state = None

        for epoch in range(LSTM_EPOCHS):
            # Train
            self.net.train()
            ep_loss = 0.0
            for xb, yb in dl_tr:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                ep_loss += loss.item()

            ep_loss /= max(len(dl_tr), 1)

            # Validation (on internal split)
            val_loss = ep_loss
            if len(X_vl) > LSTM_LOOKBACK:
                self.net.eval()
                with torch.no_grad():
                    ds_vl   = SalesSequenceDataset(X_vl, y_vl, LSTM_LOOKBACK)
                    dl_vl   = DataLoader(ds_vl, batch_size=LSTM_BATCH)
                    vl_loss = 0.0
                    for xb, yb in dl_vl:
                        xb, yb   = xb.to(DEVICE), yb.to(DEVICE)
                        vl_loss += loss_fn(self.net(xb), yb).item()
                    val_loss = vl_loss / max(len(dl_vl), 1)

            sched.step(val_loss)

            # Early stopping
            if val_loss < best_loss - 1e-5:
                best_loss  = val_loss
                patience_c = 0
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                patience_c += 1

            if patience_c >= LSTM_PATIENCE:
                break

        if best_state:
            self.net.load_state_dict(best_state)
        self.net.to(DEVICE)

        print(f"  [LSTM] {self.state}: stopped at epoch={epoch+1}  "
              f"best_val_loss={best_loss:.6f}  device={DEVICE}")
        return self

    # ── Recursive multi-step prediction ───────────────────────────────────────

    def predict(self, n_periods: int = FORECAST_HORIZON
                ) -> Tuple[np.ndarray, None]:
        if self.net is None:
            raise RuntimeError("Model not fitted.")

        self.net.eval()
        history   = self._history.copy()
        preds_log = []

        for step in range(n_periods):
            next_date = history.index[-1] + pd.Timedelta(weeks=1)
            extended  = pd.concat([history, pd.Series([np.nan], index=[next_date])])
            feat      = make_features(extended)
            avail     = feat.dropna(subset=FEATURE_COLS)

            if len(avail) < LSTM_LOOKBACK:
                # Fallback: repeat last known value
                preds_log.append(np.log1p(history.iloc[-1]))
            else:
                X_step  = avail[FEATURE_COLS].values[-LSTM_LOOKBACK:]
                X_sc    = self.scaler_X.transform(X_step)
                x_t     = torch.tensor(X_sc, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    y_sc = self.net(x_t).item()
                pred_log = float(self.scaler_y.inverse_transform([[y_sc]])[0, 0])
                preds_log.append(pred_log)

            pred_raw = np.expm1(preds_log[-1])
            history  = pd.concat([history, pd.Series([pred_raw], index=[next_date])])

        return np.expm1(np.array(preds_log)), None

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self, train_series: pd.Series,
                 val_series: pd.Series) -> Dict[str, float]:
        self.fit(train_series, val_series)
        preds, _ = self.predict(n_periods=len(val_series))
        return evaluate_all(val_series.values, preds)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str = MODEL_DIR) -> str:
        path = os.path.join(directory, f"{self.state}_lstm.pkl")
        # Move net to CPU before pickling for portability
        self.net.cpu()
        joblib.dump(self, path)
        self.net.to(DEVICE)
        return path

    @classmethod
    def load(cls, state: str, directory: str = MODEL_DIR) -> "LSTMForecaster":
        path = os.path.join(directory, f"{state}_lstm.pkl")
        obj  = joblib.load(path)
        if obj.net is not None:
            obj.net.to(DEVICE)
        return obj
