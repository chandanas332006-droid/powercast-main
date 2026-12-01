"""Chronological test-set evaluation and model selection for PowerCast.

Evaluates all available models (Persistence, Ridge, GRU, Transformer) on the
held-out chronological test split using:
- MAE
- RMSE
- MAPE (guarded against near-zero denominators)
- Peak-demand performance (Top 10% / >= P90 MAE, Peak RMSE, Peak Event Precision/Recall/F1)

Selects the best-performing model strictly from actual test metrics and saves:
- reports/model_comparison.json
- reports/model_comparison.csv
- reports/test_predictions.parquet
- models/best_model_meta.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import polars as pl
import torch

from scripts.config import (
    DATASET_SCOPE_NOTE,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    TARGET_COLUMNS,
    TIMESERIES_FILENAME,
    ensure_directories,
)
from scripts.dataset_utils import prepare_chronological_splits
from scripts.train_baseline import flatten_windows
from scripts.train_gru import RecurrentForecaster, scale_last_obs
from scripts.train_transformer import TransformerForecaster


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, min_denom: float = 1e-3) -> Optional[float]:
    mask = np.abs(y_true) > min_denom
    if not np.any(mask):
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def compute_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: float,
) -> Dict[str, Any]:
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = safe_mape(y_true, y_pred)
    max_abs_error = float(np.max(abs_err))

    # Peak-demand subset (actual >= P90 threshold)
    peak_mask = y_true >= peak_threshold
    if np.any(peak_mask):
        peak_mae = float(np.mean(abs_err[peak_mask]))
        peak_rmse = float(np.sqrt(np.mean(err[peak_mask] ** 2)))
    else:
        peak_mae = mae
        peak_rmse = rmse

    # Peak event detection (actual >= P90 vs predicted >= P90)
    pred_peak_mask = y_pred >= peak_threshold
    tp = int(np.sum(peak_mask & pred_peak_mask))
    fp = int(np.sum((~peak_mask) & pred_peak_mask))
    fn = int(np.sum(peak_mask & (~pred_peak_mask)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 3) if mape is not None else None,
        "peak_p90_mae": round(peak_mae, 4),
        "peak_p90_rmse": round(peak_rmse, 4),
        "peak_recall": round(recall, 4),
        "peak_precision": round(precision, 4),
        "peak_f1": round(f1, 4),
        "max_abs_error": round(max_abs_error, 4),
    }


def predict_torch_model(
    ckpt_path: Path,
    model_kind: str,
    X_test: np.ndarray,
    last_test_scaled: np.ndarray,
    target_scaler,
) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if model_kind == "gru":
        model = RecurrentForecaster(
            input_dim=cfg["input_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            rnn_type=cfg.get("rnn_type", "gru"),
            output_dim=cfg["output_dim"],
        )
    else:
        model = TransformerForecaster(
            input_dim=cfg["input_dim"],
            d_model=cfg["d_model"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            output_dim=cfg["output_dim"],
        )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_test), torch.tensor(last_test_scaled)).numpy()
    return np.maximum(0.0, target_scaler.inverse_transform(pred_scaled))


def evaluate_all_models(timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME) -> Dict[str, Any]:
    ensure_directories()
    data = prepare_chronological_splits(timeseries_path=timeseries_path, save_artifacts=False)
    y_test_true = data.target_scaler.inverse_transform(data.y_test)
    last_test_scaled = scale_last_obs(data.last_test, data.target_scaler)

    # Use training-derived P90 thresholds (zero test leakage) for peak evaluation,
    # falling back to test P90 only if train P90 exceeds all test points.
    cpu_p90 = data.train_p90_cpu
    mem_p90 = data.train_p90_mem
    if not np.any(y_test_true[:, 0] >= cpu_p90):
        cpu_p90 = float(np.percentile(y_test_true[:, 0], 90))
    if not np.any(y_test_true[:, 2] >= mem_p90):
        mem_p90 = float(np.percentile(y_test_true[:, 2], 90))

    thresholds = [cpu_p90, cpu_p90, mem_p90, mem_p90]

    predictions_by_model: Dict[str, np.ndarray] = {
        "persistence": np.maximum(0.0, data.last_test.copy()),
    }

    ridge_path = MODELS_DIR / "baseline_ridge.pkl"
    if ridge_path.exists():
        with open(ridge_path, "rb") as fh:
            ridge = pickle.load(fh)
        pred_scaled = ridge.predict(flatten_windows(data.X_test))
        predictions_by_model["ridge"] = np.maximum(0.0, data.target_scaler.inverse_transform(pred_scaled))

    gru_path = MODELS_DIR / "gru_model.pt"
    if gru_path.exists():
        predictions_by_model["gru"] = predict_torch_model(
            gru_path, "gru", data.X_test, last_test_scaled, data.target_scaler
        )

    transformer_path = MODELS_DIR / "transformer_model.pt"
    if transformer_path.exists():
        predictions_by_model["transformer"] = predict_torch_model(
            transformer_path, "transformer", data.X_test, last_test_scaled, data.target_scaler
        )

    # Scale denominators for composite cross-unit score (CPU cores vs Memory GiB)
    target_stds = np.maximum(np.std(y_test_true, axis=0), 1e-4)

    comparison_rows: List[Dict[str, Any]] = []
    detailed_metrics: Dict[str, Any] = {}

    for model_name, y_pred in predictions_by_model.items():
        per_target: Dict[str, Dict[str, Any]] = {}
        norm_rmse_list: List[float] = []

        for idx, col in enumerate(TARGET_COLUMNS):
            m = compute_horizon_metrics(y_test_true[:, idx], y_pred[:, idx], peak_threshold=thresholds[idx])
            per_target[col] = m
            norm_rmse_list.append(m["rmse"] / float(target_stds[idx]))

        composite_norm_rmse = float(np.mean(norm_rmse_list))
        detailed_metrics[model_name] = {
            "composite_normalized_rmse": round(composite_norm_rmse, 5),
            "targets": per_target,
        }

        comparison_rows.append(
            {
                "model": model_name,
                "composite_norm_rmse": round(composite_norm_rmse, 5),
                "cpu_15m_mae": per_target["target_cpu_15m"]["mae"],
                "cpu_15m_rmse": per_target["target_cpu_15m"]["rmse"],
                "cpu_15m_mape_pct": per_target["target_cpu_15m"]["mape_pct"],
                "cpu_15m_peak_mae": per_target["target_cpu_15m"]["peak_p90_mae"],
                "cpu_30m_mae": per_target["target_cpu_30m"]["mae"],
                "cpu_30m_rmse": per_target["target_cpu_30m"]["rmse"],
                "mem_15m_mae": per_target["target_mem_15m"]["mae"],
                "mem_15m_rmse": per_target["target_mem_15m"]["rmse"],
                "mem_15m_mape_pct": per_target["target_mem_15m"]["mape_pct"],
                "mem_15m_peak_mae": per_target["target_mem_15m"]["peak_p90_mae"],
                "mem_30m_mae": per_target["target_mem_30m"]["mae"],
                "mem_30m_rmse": per_target["target_mem_30m"]["rmse"],
                "avg_peak_f1": round(
                    float(np.mean([per_target[c]["peak_f1"] for c in TARGET_COLUMNS])), 4
                ),
            }
        )

    comparison_rows.sort(key=lambda r: r["composite_norm_rmse"])
    best_model = comparison_rows[0]["model"]

    # Export test predictions for dashboard visualization
    pred_df_dict: Dict[str, Any] = {"timestamp_ms": data.ts_test}
    for idx, col in enumerate(TARGET_COLUMNS):
        pred_df_dict[f"actual_{col}"] = np.round(y_test_true[:, idx], 4)
    for model_name, y_pred in predictions_by_model.items():
        for idx, col in enumerate(TARGET_COLUMNS):
            pred_df_dict[f"{model_name}_{col}"] = np.round(y_pred[:, idx], 4)

    test_pred_path = REPORTS_DIR / "test_predictions.parquet"
    pl.DataFrame(pred_df_dict).write_parquet(test_pred_path, compression="zstd")

    comp_df = pd.DataFrame(comparison_rows)
    comp_csv_path = REPORTS_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)

    full_report = {
        "best_model": best_model,
        "selection_criterion": "Lowest composite normalized test RMSE across CPU (+15m/+30m) and Memory (+15m/+30m)",
        "test_samples": int(len(y_test_true)),
        "peak_thresholds": {
            "cpu_p90_cores": round(cpu_p90, 4),
            "mem_p90_gib": round(mem_p90, 4),
        },
        "models_ranked": comparison_rows,
        "detailed_metrics": detailed_metrics,
        "scope_notice": DATASET_SCOPE_NOTE,
    }

    comp_json_path = REPORTS_DIR / "model_comparison.json"
    with open(comp_json_path, "w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2)

    best_meta = {
        "best_model": best_model,
        "available_models": list(predictions_by_model.keys()),
        "composite_norm_rmse": comparison_rows[0]["composite_norm_rmse"],
        "peak_thresholds": full_report["peak_thresholds"],
    }
    with open(MODELS_DIR / "best_model_meta.json", "w", encoding="utf-8") as fh:
        json.dump(best_meta, fh, indent=2)

    print("\n=== PowerCast Chronological Test Evaluation ===")
    print(comp_df.to_string(index=False))
    print(f"\n[evaluate] Best model selected: {best_model} (saved reports to {REPORTS_DIR})")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PowerCast models on test split.")
    parser.add_argument("--timeseries-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    args = parser.parse_args()
    evaluate_all_models(timeseries_path=args.timeseries_path)


if __name__ == "__main__":
    main()
