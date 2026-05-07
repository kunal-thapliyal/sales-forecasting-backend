"""
train_pipeline.py
Entry point for running the full training pipeline:
  1. Preprocess data
  2. Train all models for all states
  3. Select best model per state
  4. Save registry
"""
import warnings
warnings.filterwarnings("ignore")

import os, sys, argparse, time
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config.settings import *
from utils.preprocessing import build_all_features
from models.model_registry import train_all, load_registry


def main(args):
    t_start = time.time()

    print("\n" + "="*70)
    print(" FORECASTING SYSTEM — TRAINING PIPELINE")
    print("="*70)

    # ── Step 1: Preprocess ────────────────────────────────────────────────────
    print("\n[Step 1/2] Preprocessing data...")
    panel, feat_dict = build_all_features(RAW_FILE)

    # ── Step 2: Train all models ──────────────────────────────────────────────
    states = args.states if args.states else None

    print(f"\n[Step 2/2] Training models for "
          f"{'all' if states is None else len(states)} states...")
    print(f"  Models: SARIMA, Prophet, XGBoost, LSTM")
    print(f"  Validation horizon: {VALIDATION_WEEKS} weeks\n")

    registry = train_all(panel, states=states, verbose=args.verbose)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f" TRAINING COMPLETE in {elapsed/60:.1f} minutes")
    print(f" Registry saved → {REGISTRY_PATH}")
    print(f" Model artifacts → {MODEL_DIR}/")
    print(f"{'='*70}\n")

    # Print top-5 best and worst performing states
    results = [(s, v["best_model"], v["best_mape"]) for s, v in registry.items()]
    results.sort(key=lambda x: x[2])
    print("Top 5 easiest to forecast (lowest MAPE):")
    for s, m, mape in results[:5]:
        print(f"  {s:<20} {m:<10} MAPE={mape:.2f}%")
    print("\nTop 5 hardest to forecast (highest MAPE):")
    for s, m, mape in results[-5:]:
        print(f"  {s:<20} {m:<10} MAPE={mape:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train forecasting models")
    parser.add_argument("--states",  nargs="+", default=None,
                        help="Specific states to train (default: all)")
    parser.add_argument("--verbose", action="store_true", default=True,
                        help="Verbose per-model output")
    args = parser.parse_args()
    main(args)
