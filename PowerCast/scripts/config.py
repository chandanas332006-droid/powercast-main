"""Central configuration and schema constants for PowerCast."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Resolve PowerCast/ root regardless of current working directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load .env if present
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_dir(env_var: str, default_subdir: str) -> Path:
    raw = os.getenv(env_var, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (PROJECT_ROOT / default_subdir).resolve()


DATASET_DIR: Path = _resolve_dir("POWERCAST_DATASET_DIR", "dataset")
PROCESSED_DIR: Path = _resolve_dir("POWERCAST_PROCESSED_DIR", "processed")
BATCHES_DIR: Path = PROCESSED_DIR / "batches"
REPORTS_DIR: Path = _resolve_dir("POWERCAST_REPORTS_DIR", "reports")
MODELS_DIR: Path = _resolve_dir("POWERCAST_MODELS_DIR", "models")

# Dataset expectation constants
EXPECTED_FILE_COUNT: int = 670

EXPECTED_COLUMNS: List[str] = [
    "invocation_id",
    "customer_id",
    "container_group_id",
    "created_time",
    "deleted_time",
    "requested_cpu",
    "requested_memory_mib",
    "limit_cpu",
    "limit_memory_mib",
    "num_containers",
    "has_all_cpu_limits",
    "has_all_mem_limits",
]

ID_COLUMNS: List[str] = [
    "invocation_id",
    "customer_id",
    "container_group_id",
]

# Time-series aggregation & forecasting constants
DEFAULT_INTERVAL_MINUTES: int = 5
DEFAULT_INTERVAL_MS: int = DEFAULT_INTERVAL_MINUTES * 60 * 1000  # 300,000 ms

LOOKBACK_STEPS: int = 24  # 24 * 5 min = 2 hours of historical context
HORIZON_15M_MINUTES: int = 15
HORIZON_30M_MINUTES: int = 30

# Chronological split fractions (no shuffling)
TRAIN_FRACTION: float = 0.70
VAL_FRACTION: float = 0.15
TEST_FRACTION: float = 0.15

# Default aggregated time-series output filename
TIMESERIES_FILENAME: str = "workload_timeseries.parquet"

# Strict domain scope statement (shared across evaluation, UI, and Gemini prompts)
DATASET_SCOPE_NOTE: str = (
    "Scope Notice: PowerCast models and forecasts container-level requested CPU "
    "(in CPU cores, converted from millicores) and requested memory (in GiB, converted "
    "from MiB). This dataset does NOT contain electrical power consumption (kW), "
    "actual CPU utilization, GPU utilization, or cooling measurements."
)

# Standard feature columns produced by dataset_utils.py (strictly causal; zero ID columns)
MODEL_FEATURE_COLUMNS: List[str] = [
    "total_requested_cpu_cores",
    "total_requested_memory_gib",
    "active_container_count",
    "new_container_count",
    "deleted_container_count",
    "cpu_limit_coverage",
    "mem_limit_coverage",
    "cpu_diff_1",
    "mem_diff_1",
    "cpu_roll_mean_6",
    "mem_roll_mean_6",
    "net_container_churn",
    "tod_sin",
    "tod_cos",
]

TARGET_COLUMNS: List[str] = [
    "target_cpu_15m",
    "target_cpu_30m",
    "target_mem_15m",
    "target_mem_30m",
]

TARGET_DISPLAY_NAMES: Dict[str, str] = {
    "target_cpu_15m": "Requested CPU +15 min (cores)",
    "target_cpu_30m": "Requested CPU +30 min (cores)",
    "target_mem_15m": "Requested Memory +15 min (GiB)",
    "target_mem_30m": "Requested Memory +30 min (GiB)",
}


def ensure_directories() -> None:
    """Create standard output directories if they do not exist."""
    for path in (PROCESSED_DIR, BATCHES_DIR, REPORTS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
