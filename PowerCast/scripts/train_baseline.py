"""Baseline forecasting models for PowerCast: Persistence + Multi-Output Ridge Regression."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from scripts.config import MODELS_DIR, PROCESSED_DIR, TIMESERIES_FILENAME, ensure_directories
from scripts.dataset_utils import prepare_chronological_splits


def flatten_windows(X_seq: np.ndarray) -> np.ndarray:
    """Flatten (N, T, F) sequence into tabular lag features for Ridge regression."""
    return X_seq.reshape(X_seq.shape[0], -1)


def train_baselines(
    timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME,
    alpha: float = 25.0,
) -> None:
    ensure_directories()
    t0 = time.perf_counter()

    data = prepare_chronological_splits(timeseries_path=timeseries_path, save_artifacts=True)

    # 1. Persistence Baseline (last observed CPU & Memory carried forward)
    y_val_true = data.target_scaler.inverse_transform(data.y_val)
    pers_val_mae = float(np.mean(np.abs(y_val_true - data.last_val)))
    pers_val_rmse = float(np.sqrt(np.mean((y_val_true - data.last_val) ** 2)))

    # 2. Ridge Regression Baseline on flattened causal lookback features
    X_tr_flat = flatten_windows(data.X_train)
    X_val_flat = flatten_windows(data.X_val)

    ridge = Ridge(alpha=alpha, random_state=42)
    ridge.fit(X_tr_flat, data.y_train)

    y_val_pred_scaled = ridge.predict(X_val_flat)
    y_val_pred = np.maximum(0.0, data.target_scaler.inverse_transform(y_val_pred_scaled))

    ridge_val_mae = float(np.mean(np.abs(y_val_true - y_val_pred)))
    ridge_val_rmse = float(np.sqrt(np.mean((y_val_true - y_val_pred) ** 2)))

    ridge_path = MODELS_DIR / "baseline_ridge.pkl"
    with open(ridge_path, "wb") as fh:
        pickle.dump(ridge, fh)

    meta = {
        "model_names": ["persistence", "ridge"],
        "ridge_alpha": alpha,
        "lookback_steps": data.lookback_steps,
        "val_metrics": {
            "persistence_mae": round(pers_val_mae, 4),
            "persistence_rmse": round(pers_val_rmse, 4),
            "ridge_mae": round(ridge_val_mae, 4),
            "ridge_rmse": round(ridge_val_rmse, 4),
        },
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(MODELS_DIR / "baseline_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(
        f"[train_baseline] Validation MAE | Persistence={pers_val_mae:.3f}, "
        f"Ridge={ridge_val_mae:.3f} (saved to {ridge_path})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline PowerCast forecasting models.")
    parser.add_argument("--timeseries-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    parser.add_argument("--alpha", type=float, default=25.0)
    args = parser.parse_args()
    train_baselines(timeseries_path=args.timeseries_path, alpha=args.alpha)


if __name__ == "__main__":
    main()
