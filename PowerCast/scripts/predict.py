"""Inference utility for PowerCast (loads saved models without retraining)."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from scripts.config import (
    DATASET_SCOPE_NOTE,
    LOOKBACK_STEPS,
    MODEL_FEATURE_COLUMNS,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    TIMESERIES_FILENAME,
)
from scripts.dataset_utils import load_and_engineer_features
from scripts.train_gru import RecurrentForecaster, scale_last_obs
from scripts.train_transformer import TransformerForecaster


def resolve_selected_model(requested_model: Optional[str] = None) -> str:
    if requested_model:
        return requested_model.lower()
    best_meta_path = MODELS_DIR / "best_model_meta.json"
    if best_meta_path.exists():
        with open(best_meta_path, "r", encoding="utf-8") as fh:
            return str(json.load(fh)["best_model"]).lower()
    if (MODELS_DIR / "gru_model.pt").exists():
        return "gru"
    if (MODELS_DIR / "transformer_model.pt").exists():
        return "transformer"
    if (MODELS_DIR / "baseline_ridge.pkl").exists():
        return "ridge"
    return "persistence"


def run_forecast(
    timeseries_path: Path = PROCESSED_DIR / TIMESERIES_FILENAME,
    model_name: Optional[str] = None,
    end_index: Optional[int] = None,
) -> Dict[str, Any]:
    df, interval_minutes, steps_15m, steps_30m = load_and_engineer_features(timeseries_path)

    meta_path = MODELS_DIR / "dataset_meta.json"
    scalers_path = MODELS_DIR / "scalers.pkl"
    lookback = LOOKBACK_STEPS
    thresholds = {
        "p90_cpu": float(np.percentile(df["total_requested_cpu_cores"], 90)),
        "p95_cpu": float(np.percentile(df["total_requested_cpu_cores"], 95)),
        "p90_mem": float(np.percentile(df["total_requested_memory_gib"], 90)),
        "p95_mem": float(np.percentile(df["total_requested_memory_gib"], 95)),
    }

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        lookback = int(meta.get("lookback_steps", lookback))
        t_meta = meta.get("thresholds", {})
        if "train_p90_cpu_cores" in t_meta:
            thresholds["p90_cpu"] = float(t_meta["train_p90_cpu_cores"])
            thresholds["p95_cpu"] = float(t_meta["train_p95_cpu_cores"])
            thresholds["p90_mem"] = float(t_meta["train_p90_mem_gib"])
            thresholds["p95_mem"] = float(t_meta["train_p95_mem_gib"])

    if end_index is None:
        end_index = len(df) - 1
    if end_index < lookback - 1 or end_index >= len(df):
        raise ValueError(f"end_index={end_index} out of valid range [{lookback - 1}, {len(df) - 1}]")

    window_df = df.iloc[end_index - lookback + 1 : end_index + 1]
    current_row = df.iloc[end_index]
    current_ts = int(current_row["timestamp_ms"])
    current_cpu = float(current_row["total_requested_cpu_cores"])
    current_mem = float(current_row["total_requested_memory_gib"])
    last_obs_raw = np.array([[current_cpu, current_cpu, current_mem, current_mem]], dtype=np.float32)

    chosen = resolve_selected_model(model_name)

    if chosen == "persistence" or not scalers_path.exists():
        chosen = "persistence"
        pred_raw = last_obs_raw[0]
    else:
        with open(scalers_path, "rb") as fh:
            scalers = pickle.load(fh)
        feature_scaler = scalers["feature_scaler"]
        target_scaler = scalers["target_scaler"]

        X_raw = window_df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        X_scaled = feature_scaler.transform(X_raw).reshape(1, lookback, len(MODEL_FEATURE_COLUMNS)).astype(np.float32)
        last_scaled = scale_last_obs(last_obs_raw, target_scaler)

        if chosen == "ridge" and (MODELS_DIR / "baseline_ridge.pkl").exists():
            with open(MODELS_DIR / "baseline_ridge.pkl", "rb") as fh:
                ridge = pickle.load(fh)
            pred_scaled = ridge.predict(X_scaled.reshape(1, -1))
            pred_raw = np.maximum(0.0, target_scaler.inverse_transform(pred_scaled)[0])
        elif chosen == "gru" and (MODELS_DIR / "gru_model.pt").exists():
            ckpt = torch.load(MODELS_DIR / "gru_model.pt", map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            net = RecurrentForecaster(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                rnn_type=cfg.get("rnn_type", "gru"),
                output_dim=cfg["output_dim"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            with torch.no_grad():
                pred_scaled = net(torch.tensor(X_scaled), torch.tensor(last_scaled)).numpy()
            pred_raw = np.maximum(0.0, target_scaler.inverse_transform(pred_scaled)[0])
        elif chosen == "transformer" and (MODELS_DIR / "transformer_model.pt").exists():
            ckpt = torch.load(MODELS_DIR / "transformer_model.pt", map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            net = TransformerForecaster(
                input_dim=cfg["input_dim"],
                d_model=cfg["d_model"],
                nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                output_dim=cfg["output_dim"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            with torch.no_grad():
                pred_scaled = net(torch.tensor(X_scaled), torch.tensor(last_scaled)).numpy()
            pred_raw = np.maximum(0.0, target_scaler.inverse_transform(pred_scaled)[0])
        else:
            chosen = "persistence"
            pred_raw = last_obs_raw[0]

    cpu_15m, cpu_30m, mem_15m, mem_30m = [float(x) for x in pred_raw]
    cpu_delta_15m_pct = ((cpu_15m - current_cpu) / current_cpu * 100.0) if current_cpu > 0 else 0.0
    cpu_delta_30m_pct = ((cpu_30m - current_cpu) / current_cpu * 100.0) if current_cpu > 0 else 0.0
    mem_delta_15m_pct = ((mem_15m - current_mem) / current_mem * 100.0) if current_mem > 0 else 0.0
    mem_delta_30m_pct = ((mem_30m - current_mem) / current_mem * 100.0) if current_mem > 0 else 0.0

    warnings = []
    if max(cpu_15m, cpu_30m) >= thresholds["p95_cpu"]:
        warnings.append(
            f"CRITICAL CPU PEAK WARNING: Forecasted requested CPU reaches {max(cpu_15m, cpu_30m):.1f} cores "
            f"(>= P95 threshold {thresholds['p95_cpu']:.1f} cores)."
        )
    elif max(cpu_15m, cpu_30m) >= thresholds["p90_cpu"]:
        warnings.append(
            f"ELEVATED CPU DEMAND: Forecasted requested CPU reaches {max(cpu_15m, cpu_30m):.1f} cores "
            f"(>= P90 threshold {thresholds['p90_cpu']:.1f} cores)."
        )

    if max(mem_15m, mem_30m) >= thresholds["p95_mem"]:
        warnings.append(
            f"CRITICAL MEMORY PEAK WARNING: Forecasted requested memory reaches {max(mem_15m, mem_30m):.1f} GiB "
            f"(>= P95 threshold {thresholds['p95_mem']:.1f} GiB)."
        )
    elif max(mem_15m, mem_30m) >= thresholds["p90_mem"]:
        warnings.append(
            f"ELEVATED MEMORY DEMAND: Forecasted requested memory reaches {max(mem_15m, mem_30m):.1f} GiB "
            f"(>= P90 threshold {thresholds['p90_mem']:.1f} GiB)."
        )

    result: Dict[str, Any] = {
        "model_used": chosen,
        "interval_minutes": interval_minutes,
        "origin_timestamp_ms": current_ts,
        "horizon_15m_timestamp_ms": current_ts + steps_15m * interval_minutes * 60_000,
        "horizon_30m_timestamp_ms": current_ts + steps_30m * interval_minutes * 60_000,
        "current": {
            "requested_cpu_cores": round(current_cpu, 2),
            "requested_memory_gib": round(current_mem, 2),
            "active_container_count": int(current_row["active_container_count"]),
            "new_container_count": int(current_row["new_container_count"]),
            "deleted_container_count": int(current_row["deleted_container_count"]),
            "cpu_limit_coverage": round(float(current_row["cpu_limit_coverage"]), 4),
            "mem_limit_coverage": round(float(current_row["mem_limit_coverage"]), 4),
        },
        "forecast": {
            "cpu_15m_cores": round(cpu_15m, 2),
            "cpu_30m_cores": round(cpu_30m, 2),
            "mem_15m_gib": round(mem_15m, 2),
            "mem_30m_gib": round(mem_30m, 2),
            "cpu_15m_change_pct": round(cpu_delta_15m_pct, 2),
            "cpu_30m_change_pct": round(cpu_delta_30m_pct, 2),
            "mem_15m_change_pct": round(mem_delta_15m_pct, 2),
            "mem_30m_change_pct": round(mem_delta_30m_pct, 2),
        },
        "thresholds": {k: round(v, 2) for k, v in thresholds.items()},
        "peak_warnings": warnings,
        "scope_notice": DATASET_SCOPE_NOTE,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PowerCast +15m and +30m forecast inference.")
    parser.add_argument("--timeseries-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    parser.add_argument("--model", default=None, choices=["gru", "transformer", "ridge", "persistence"])
    parser.add_argument("--end-index", type=int, default=None)
    args = parser.parse_args()

    res = run_forecast(
        timeseries_path=args.timeseries_path,
        model_name=args.model,
        end_index=args.end_index,
    )
    out_path = REPORTS_DIR / "latest_forecast.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
