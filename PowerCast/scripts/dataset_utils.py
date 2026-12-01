"""Chronological feature engineering, windowing, and leakage-free scaling for PowerCast."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import polars as pl
from sklearn.preprocessing import StandardScaler

from scripts.config import (
    HORIZON_15M_MINUTES,
    HORIZON_30M_MINUTES,
    LOOKBACK_STEPS,
    MODEL_FEATURE_COLUMNS,
    MODELS_DIR,
    PROCESSED_DIR,
    TARGET_COLUMNS,
    TEST_FRACTION,
    TIMESERIES_FILENAME,
    TRAIN_FRACTION,
    VAL_FRACTION,
    ensure_directories,
)

MS_PER_DAY = 24 * 60 * 60 * 1000


@dataclass
class PreparedDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    last_train: np.ndarray
    ts_train: np.ndarray

    X_val: np.ndarray
    y_val: np.ndarray
    last_val: np.ndarray
    ts_val: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray
    last_test: np.ndarray
    ts_test: np.ndarray

    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    interval_minutes: int
    steps_15m: int
    steps_30m: int
    lookback_steps: int
    train_p90_cpu: float
    train_p95_cpu: float
    train_p90_mem: float
    train_p95_mem: float


def load_and_engineer_features(timeseries_path: Path) -> Tuple[pd.DataFrame, int, int, int]:
    """Load aggregated Parquet and construct strictly causal features & future targets."""
    if not timeseries_path.exists():
        raise FileNotFoundError(
            f"Aggregated time-series not found at {timeseries_path}. Run aggregate_data.py first."
        )

    df = pl.read_parquet(timeseries_path).sort("timestamp_ms").to_pandas()
    if len(df) < 40:
        raise ValueError(
            f"Time-series has only {len(df)} rows; need at least 40 intervals for train/val/test modeling."
        )

    diffs = np.diff(df["timestamp_ms"].values)
    interval_ms = int(np.median(diffs)) if len(diffs) > 0 else 300_000
    interval_minutes = max(1, round(interval_ms / 60_000))

    steps_15m = max(1, round(HORIZON_15M_MINUTES * 60_000 / interval_ms))
    steps_30m = max(steps_15m + 1, round(HORIZON_30M_MINUTES * 60_000 / interval_ms))

    # Strictly causal features (depend only on t and t-k, never t+k)
    df["cpu_diff_1"] = df["total_requested_cpu_cores"].diff().fillna(0.0)
    df["mem_diff_1"] = df["total_requested_memory_gib"].diff().fillna(0.0)
    df["cpu_roll_mean_6"] = df["total_requested_cpu_cores"].rolling(window=6, min_periods=1).mean()
    df["mem_roll_mean_6"] = df["total_requested_memory_gib"].rolling(window=6, min_periods=1).mean()
    df["net_container_churn"] = (
        df["new_container_count"].astype(float) - df["deleted_container_count"].astype(float)
    )

    phase = 2.0 * np.pi * ((df["timestamp_ms"].astype(np.float64) % MS_PER_DAY) / MS_PER_DAY)
    df["tod_sin"] = np.sin(phase)
    df["tod_cos"] = np.cos(phase)

    # Multi-horizon supervised targets
    df["target_cpu_15m"] = df["total_requested_cpu_cores"].shift(-steps_15m)
    df["target_cpu_30m"] = df["total_requested_cpu_cores"].shift(-steps_30m)
    df["target_mem_15m"] = df["total_requested_memory_gib"].shift(-steps_15m)
    df["target_mem_30m"] = df["total_requested_memory_gib"].shift(-steps_30m)

    return df, interval_minutes, steps_15m, steps_30m


def build_supervised_windows(
    df: pd.DataFrame,
    lookback_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create (N, lookback_steps, F) input windows and (N, 4) target arrays."""
    feat_matrix = df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target_matrix = df[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    timestamps = df["timestamp_ms"].to_numpy(dtype=np.int64)

    # Last observed [cpu, cpu, mem, mem] for persistence & residual skip connections
    cpu_col = df["total_requested_cpu_cores"].to_numpy(dtype=np.float32)
    mem_col = df["total_requested_memory_gib"].to_numpy(dtype=np.float32)

    X_list, y_list, last_list, ts_list = [], [], [], []
    n_rows = len(df)

    for end_idx in range(lookback_steps - 1, n_rows):
        y_row = target_matrix[end_idx]
        if np.isnan(y_row).any():
            continue
        start_idx = end_idx - lookback_steps + 1
        X_list.append(feat_matrix[start_idx : end_idx + 1])
        y_list.append(y_row)
        last_list.append(
            np.array([cpu_col[end_idx], cpu_col[end_idx], mem_col[end_idx], mem_col[end_idx]], dtype=np.float32)
        )
        ts_list.append(timestamps[end_idx])

    if not X_list:
        raise ValueError("No valid supervised windows could be constructed from the time-series.")

    return (
        np.stack(X_list, axis=0),
        np.stack(y_list, axis=0),
        np.stack(last_list, axis=0),
        np.array(ts_list, dtype=np.int64),
    )


def prepare_chronological_splits(
    timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME,
    lookback_steps: int = LOOKBACK_STEPS,
    save_artifacts: bool = True,
) -> PreparedDataset:
    """Build strictly chronological Train / Val / Test splits with train-only scaling."""
    ensure_directories()
    df, interval_minutes, steps_15m, steps_30m = load_and_engineer_features(timeseries_path)

    effective_lookback = min(lookback_steps, max(6, len(df) // 6))
    X, y, last_obs, ts = build_supervised_windows(df, effective_lookback)

    n = len(X)
    n_train = max(10, int(n * TRAIN_FRACTION))
    n_val = max(5, int(n * VAL_FRACTION))
    if n_train + n_val >= n - 4:
        n_train = int(n * 0.65)
        n_val = max(4, int(n * 0.15))

    X_train_raw, y_train_raw, last_train, ts_train = (
        X[:n_train],
        y[:n_train],
        last_obs[:n_train],
        ts[:n_train],
    )
    X_val_raw, y_val_raw, last_val, ts_val = (
        X[n_train : n_train + n_val],
        y[n_train : n_train + n_val],
        last_obs[n_train : n_train + n_val],
        ts[n_train : n_train + n_val],
    )
    X_test_raw, y_test_raw, last_test, ts_test = (
        X[n_train + n_val :],
        y[n_train + n_val :],
        last_obs[n_train + n_val :],
        ts[n_train + n_val :],
    )

    # Fit scalers ONLY on training split
    num_features = X_train_raw.shape[-1]
    feature_scaler = StandardScaler()
    feature_scaler.fit(X_train_raw.reshape(-1, num_features))

    target_scaler = StandardScaler()
    target_scaler.fit(y_train_raw)

    def scale_X(arr: np.ndarray) -> np.ndarray:
        shape = arr.shape
        return feature_scaler.transform(arr.reshape(-1, num_features)).reshape(shape).astype(np.float32)

    X_train = scale_X(X_train_raw)
    X_val = scale_X(X_val_raw)
    X_test = scale_X(X_test_raw)

    y_train = target_scaler.transform(y_train_raw).astype(np.float32)
    y_val = target_scaler.transform(y_val_raw).astype(np.float32)
    y_test = target_scaler.transform(y_test_raw).astype(np.float32)

    train_cpu_series = last_train[:, 0]
    train_mem_series = last_train[:, 2]
    p90_cpu = float(np.percentile(train_cpu_series, 90))
    p95_cpu = float(np.percentile(train_cpu_series, 95))
    p90_mem = float(np.percentile(train_mem_series, 90))
    p95_mem = float(np.percentile(train_mem_series, 95))

    if save_artifacts:
        with open(MODELS_DIR / "scalers.pkl", "wb") as fh:
            pickle.dump(
                {
                    "feature_scaler": feature_scaler,
                    "target_scaler": target_scaler,
                },
                fh,
            )

        meta: Dict[str, object] = {
            "timeseries_path": str(timeseries_path),
            "interval_minutes": interval_minutes,
            "steps_15m": steps_15m,
            "steps_30m": steps_30m,
            "lookback_steps": effective_lookback,
            "feature_columns": MODEL_FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "split_sizes": {
                "train": int(len(X_train)),
                "val": int(len(X_val)),
                "test": int(len(X_test)),
            },
            "thresholds": {
                "train_p90_cpu_cores": round(p90_cpu, 4),
                "train_p95_cpu_cores": round(p95_cpu, 4),
                "train_p90_mem_gib": round(p90_mem, 4),
                "train_p95_mem_gib": round(p95_mem, 4),
            },
        }
        with open(MODELS_DIR / "dataset_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

    return PreparedDataset(
        X_train=X_train,
        y_train=y_train,
        last_train=last_train,
        ts_train=ts_train,
        X_val=X_val,
        y_val=y_val,
        last_val=last_val,
        ts_val=ts_val,
        X_test=X_test,
        y_test=y_test,
        last_test=last_test,
        ts_test=ts_test,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        interval_minutes=interval_minutes,
        steps_15m=steps_15m,
        steps_30m=steps_30m,
        lookback_steps=effective_lookback,
        train_p90_cpu=p90_cpu,
        train_p95_cpu=p95_cpu,
        train_p90_mem=p90_mem,
        train_p95_mem=p95_mem,
    )
