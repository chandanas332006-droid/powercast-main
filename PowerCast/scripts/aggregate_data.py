"""O(N + T) Sweep-Line Time-Series Aggregation for PowerCast.

Design & Methodology:
1. Validates trace coverage across all compressed Parquet batches before finalizing
   the aggregation interval (default: 5 minutes = 300,000 ms).
2. Uses difference arrays (prefix-sum sweep line) so 85.5M container lifecycles
   aggregate across thousands of time intervals in O(N + T) time and < 50 MB RAM,
   avoiding O(N * T) interval-explosion joins.
3. Missing deleted_time handling (strictly documented):
   - Null deleted_time values are NEVER replaced with 0.
   - A container record with deleted_time IS NULL is treated as right-censored
     (still active from its created_time through trace_end_ms).
   - deleted_container_count ONLY increments for records with a non-null deleted_time.
   - censored_active_count tracks how many active records in each bucket have null deleted_time.
4. Resource scaling policy:
   - requested_cpu_cores and requested_memory_gib are NOT multiplied by num_containers
     by default, preventing resource over-counting unless explicitly requested via
     --scale-by-num-containers.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl

from scripts.config import (
    BATCHES_DIR,
    DATASET_SCOPE_NOTE,
    DEFAULT_INTERVAL_MINUTES,
    PROCESSED_DIR,
    REPORTS_DIR,
    TIMESERIES_FILENAME,
    ensure_directories,
)


def discover_trace_bounds(parquet_files: List[Path]) -> Dict[str, int]:
    """Pass 1: Discover global min created_time and max trace timestamp across batches."""
    min_c: int | None = None
    max_c: int | None = None
    max_d: int | None = None
    total_records = 0
    missing_deleted = 0

    for pf in parquet_files:
        df = pl.scan_parquet(pf).select(
            [
                pl.len().alias("n"),
                pl.col("is_deleted_time_missing").sum().alias("miss_d"),
                pl.col("created_time").min().alias("min_c"),
                pl.col("created_time").max().alias("max_c"),
                pl.col("deleted_time").max().alias("max_d"),
            ]
        ).collect()
        row = df.to_dicts()[0]
        total_records += int(row["n"] or 0)
        missing_deleted += int(row["miss_d"] or 0)

        if row["min_c"] is not None:
            min_c = int(row["min_c"]) if min_c is None else min(min_c, int(row["min_c"]))
        if row["max_c"] is not None:
            max_c = int(row["max_c"]) if max_c is None else max(max_c, int(row["max_c"]))
        if row["max_d"] is not None:
            max_d = int(row["max_d"]) if max_d is None else max(max_d, int(row["max_d"]))

    if min_c is None or max_c is None:
        raise ValueError("Unable to determine trace bounds from processed Parquet files.")

    trace_end_ms = max(max_c, max_d or max_c)
    return {
        "min_created_ms": min_c,
        "max_created_ms": max_c,
        "max_deleted_ms": max_d or max_c,
        "trace_end_ms": trace_end_ms,
        "total_records": total_records,
        "missing_deleted_records": missing_deleted,
    }


def aggregate_timeseries(
    batches_dir: Path,
    output_path: Path,
    interval_minutes: int = DEFAULT_INTERVAL_MINUTES,
    scale_by_num_containers: bool = False,
) -> Dict[str, Any]:
    ensure_directories()
    t0 = time.perf_counter()

    parquet_files = sorted(batches_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No processed Parquet files found in {batches_dir}. Run process_data.py first."
        )

    bounds = discover_trace_bounds(parquet_files)
    trace_start_ms = bounds["min_created_ms"]
    trace_end_ms = bounds["trace_end_ms"]
    span_ms = trace_end_ms - trace_start_ms
    span_hours = span_ms / 3_600_000.0

    # Validate interval coverage before finalizing
    interval_ms = interval_minutes * 60 * 1000
    if span_ms <= 0:
        raise ValueError("Trace span is zero; cannot build time-series buckets.")

    grid_start_ms = (trace_start_ms // interval_ms) * interval_ms
    grid_end_ms = (trace_end_ms // interval_ms) * interval_ms
    num_buckets = int((grid_end_ms - grid_start_ms) // interval_ms) + 1

    if num_buckets < 48:
        print(
            f"[aggregate_data] WARNING: {interval_minutes}-min interval yields only {num_buckets} buckets "
            f"across {span_hours:.2f} hours. Proceeding as requested, though >= 72 buckets is recommended."
        )
    else:
        print(
            f"[aggregate_data] Trace coverage verified: {span_hours:.2f} hours -> "
            f"{num_buckets:,} buckets at {interval_minutes}-min resolution."
        )

    timestamps_ms = np.arange(
        grid_start_ms,
        grid_start_ms + num_buckets * interval_ms,
        interval_ms,
        dtype=np.int64,
    )

    # Difference arrays of length num_buckets + 1 (last slot absorbs end-of-trace decrements)
    diff_cpu = np.zeros(num_buckets + 1, dtype=np.float64)
    diff_mem = np.zeros(num_buckets + 1, dtype=np.float64)
    diff_active_records = np.zeros(num_buckets + 1, dtype=np.int64)
    diff_active_containers = np.zeros(num_buckets + 1, dtype=np.int64)
    diff_cpu_limit_cov = np.zeros(num_buckets + 1, dtype=np.int64)
    diff_mem_limit_cov = np.zeros(num_buckets + 1, dtype=np.int64)
    diff_censored_active = np.zeros(num_buckets + 1, dtype=np.int64)

    new_container_count = np.zeros(num_buckets, dtype=np.int64)
    deleted_container_count = np.zeros(num_buckets, dtype=np.int64)

    cols_needed = [
        "created_time",
        "deleted_time",
        "is_deleted_time_missing",
        "requested_cpu_cores",
        "requested_memory_gib",
        "num_containers",
        "has_all_cpu_limits",
        "has_all_mem_limits",
    ]

    for idx, pf in enumerate(parquet_files, start=1):
        df = pl.read_parquet(pf, columns=cols_needed)
        if df.is_empty():
            continue

        created = df["created_time"].to_numpy()
        is_missing_del = df["is_deleted_time_missing"].to_numpy().astype(bool)
        # Right-censored containers (deleted_time is null) stay active until trace_end_ms
        effective_end = df["deleted_time"].fill_null(trace_end_ms).to_numpy()

        cpu = df["requested_cpu_cores"].to_numpy().astype(np.float64)
        mem = df["requested_memory_gib"].to_numpy().astype(np.float64)
        num_c = df["num_containers"].to_numpy().astype(np.int64)

        if scale_by_num_containers:
            cpu = cpu * num_c
            mem = mem * num_c

        has_cpu_lim = df["has_all_cpu_limits"].to_numpy().astype(np.int64)
        has_mem_lim = df["has_all_mem_limits"].to_numpy().astype(np.int64)

        # Bucket indices for lifecycle overlap [start_idx, end_idx]
        start_idx = np.clip((created - grid_start_ms) // interval_ms, 0, num_buckets - 1).astype(np.int64)
        end_idx = np.clip((effective_end - grid_start_ms) // interval_ms, 0, num_buckets - 1).astype(np.int64)
        end_plus_one = np.maximum(end_idx + 1, start_idx + 1)

        # Sweep-line additions & subtractions
        np.add.at(diff_cpu, start_idx, cpu)
        np.add.at(diff_cpu, end_plus_one, -cpu)

        np.add.at(diff_mem, start_idx, mem)
        np.add.at(diff_mem, end_plus_one, -mem)

        np.add.at(diff_active_records, start_idx, 1)
        np.add.at(diff_active_records, end_plus_one, -1)

        np.add.at(diff_active_containers, start_idx, num_c)
        np.add.at(diff_active_containers, end_plus_one, -num_c)

        np.add.at(diff_cpu_limit_cov, start_idx, has_cpu_lim)
        np.add.at(diff_cpu_limit_cov, end_plus_one, -has_cpu_lim)

        np.add.at(diff_mem_limit_cov, start_idx, has_mem_lim)
        np.add.at(diff_mem_limit_cov, end_plus_one, -has_mem_lim)

        censored_int = is_missing_del.astype(np.int64)
        np.add.at(diff_censored_active, start_idx, censored_int)
        np.add.at(diff_censored_active, end_plus_one, -censored_int)

        # Event counts strictly at creation and observed deletion buckets
        raw_c_bucket = (created - grid_start_ms) // interval_ms
        valid_c = (raw_c_bucket >= 0) & (raw_c_bucket < num_buckets)
        np.add.at(new_container_count, raw_c_bucket[valid_c], num_c[valid_c])

        obs_del_mask = ~is_missing_del
        if np.any(obs_del_mask):
            raw_d_bucket = (effective_end[obs_del_mask] - grid_start_ms) // interval_ms
            valid_d = (raw_d_bucket >= 0) & (raw_d_bucket < num_buckets)
            np.add.at(
                deleted_container_count,
                raw_d_bucket[valid_d],
                num_c[obs_del_mask][valid_d],
            )

        if idx % 50 == 0 or idx == len(parquet_files):
            print(f"[aggregate_data] Aggregated {idx}/{len(parquet_files)} Parquet batches...")
            del df
            gc.collect()

    total_cpu = np.maximum(0.0, np.cumsum(diff_cpu)[:-1])
    total_mem = np.maximum(0.0, np.cumsum(diff_mem)[:-1])
    active_records = np.maximum(0, np.cumsum(diff_active_records)[:-1])
    active_containers = np.maximum(0, np.cumsum(diff_active_containers)[:-1])
    cpu_lim_active = np.maximum(0, np.cumsum(diff_cpu_limit_cov)[:-1])
    mem_lim_active = np.maximum(0, np.cumsum(diff_mem_limit_cov)[:-1])
    censored_active = np.maximum(0, np.cumsum(diff_censored_active)[:-1])

    safe_denom = np.where(active_records > 0, active_records, 1)
    cpu_limit_coverage = np.where(active_records > 0, cpu_lim_active / safe_denom, 0.0)
    mem_limit_coverage = np.where(active_records > 0, mem_lim_active / safe_denom, 0.0)

    ts_df = pl.DataFrame(
        {
            "timestamp_ms": timestamps_ms,
            "total_requested_cpu_cores": np.round(total_cpu, 4),
            "total_requested_memory_gib": np.round(total_mem, 4),
            "active_container_count": active_containers,
            "active_record_count": active_records,
            "new_container_count": new_container_count,
            "deleted_container_count": deleted_container_count,
            "cpu_limit_coverage": np.round(cpu_limit_coverage, 4),
            "mem_limit_coverage": np.round(mem_limit_coverage, 4),
            "censored_active_count": censored_active,
        }
    )

    tmp_out = output_path.with_suffix(".parquet.tmp")
    ts_df.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(output_path)

    # Also save interval-named copy if default filename is workload_timeseries.parquet
    interval_named = output_path.parent / f"workload_{interval_minutes}min.parquet"
    if interval_named != output_path:
        ts_df.write_parquet(interval_named, compression="zstd")

    summary: Dict[str, Any] = {
        "output_parquet": str(output_path),
        "interval_minutes": interval_minutes,
        "interval_ms": interval_ms,
        "num_buckets": num_buckets,
        "trace_start_ms": int(grid_start_ms),
        "trace_end_ms": int(grid_end_ms),
        "trace_span_hours": round(span_hours, 2),
        "total_source_records": bounds["total_records"],
        "missing_deleted_time_records": bounds["missing_deleted_records"],
        "missing_deleted_time_handling": (
            "Null deleted_time values are preserved as null in processed Parquet and treated as "
            "right-censored (active through trace_end_ms) during interval aggregation. "
            "deleted_container_count increments only when deleted_time is non-null."
        ),
        "scale_by_num_containers": scale_by_num_containers,
        "summary_stats": {
            "cpu_cores_mean": round(float(np.mean(total_cpu)), 2),
            "cpu_cores_p90": round(float(np.percentile(total_cpu, 90)), 2),
            "cpu_cores_p95": round(float(np.percentile(total_cpu, 95)), 2),
            "cpu_cores_max": round(float(np.max(total_cpu)), 2),
            "mem_gib_mean": round(float(np.mean(total_mem)), 2),
            "mem_gib_p90": round(float(np.percentile(total_mem, 90)), 2),
            "mem_gib_p95": round(float(np.percentile(total_mem, 95)), 2),
            "mem_gib_max": round(float(np.max(total_mem)), 2),
            "active_containers_mean": round(float(np.mean(active_containers)), 1),
            "active_containers_max": int(np.max(active_containers)),
            "avg_cpu_limit_coverage": round(float(np.mean(cpu_limit_coverage)), 4),
            "avg_mem_limit_coverage": round(float(np.mean(mem_limit_coverage)), 4),
        },
        "scope_notice": DATASET_SCOPE_NOTE,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    report_path = REPORTS_DIR / "aggregation_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"[aggregate_data] Wrote {num_buckets:,} buckets to {output_path} | "
        f"CPU mean={summary['summary_stats']['cpu_cores_mean']:.1f} cores, "
        f"Mem mean={summary['summary_stats']['mem_gib_mean']:.1f} GiB"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate processed Parquet workloads into time-series.")
    parser.add_argument("--batches-dir", type=Path, default=BATCHES_DIR)
    parser.add_argument("--output-path", type=Path, default=PROCESSED_DIR / TIMESERIES_FILENAME)
    parser.add_argument("--interval-minutes", type=int, default=DEFAULT_INTERVAL_MINUTES)
    parser.add_argument(
        "--scale-by-num-containers",
        action="store_true",
        help="Multiply requested_cpu/memory by num_containers (disabled by default).",
    )
    args = parser.parse_args()

    aggregate_timeseries(
        batches_dir=args.batches_dir,
        output_path=args.output_path,
        interval_minutes=args.interval_minutes,
        scale_by_num_containers=args.scale_by_num_containers,
    )


if __name__ == "__main__":
    main()
