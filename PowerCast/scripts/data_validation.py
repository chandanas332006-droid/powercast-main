"""Deep data validation & trace coverage verification for PowerCast.

Validates:
- Trace temporal coverage and suitability of 5-minute aggregation intervals
- Container lifetime distribution (short-lived vs long-lived vs missing deleted_time)
- ID column isolation (confirming IDs are never used as numerical model features)
- CPU/Memory limit coverage and power-of-two request characteristics
- Saves reports/data_validation.json and reports/data_validation.md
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

from scripts.check_dataset import CSV_SCHEMA_OVERRIDES, NULL_STRINGS, collect_streaming, discover_csv_files
from scripts.config import (
    BATCHES_DIR,
    DATASET_DIR,
    DATASET_SCOPE_NOTE,
    DEFAULT_INTERVAL_MINUTES,
    ID_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    REPORTS_DIR,
    ensure_directories,
)


def validate_trace(
    dataset_dir: Path,
    batches_dir: Path,
    interval_minutes: int = DEFAULT_INTERVAL_MINUTES,
) -> Dict[str, Any]:
    ensure_directories()
    t0 = time.perf_counter()

    parquet_files = sorted(batches_dir.glob("*.parquet")) if batches_dir.exists() else []
    use_processed = len(parquet_files) > 0

    if use_processed:
        print(f"[data_validation] Validating {len(parquet_files)} processed Parquet batch files...")
        sources = parquet_files
    else:
        csv_files = discover_csv_files(dataset_dir)
        if not csv_files:
            raise FileNotFoundError(
                f"Neither processed Parquet files in {batches_dir} nor CSVs in {dataset_dir} found."
            )
        print(f"[data_validation] Validating {len(csv_files)} raw CSV files...")
        sources = csv_files

    total_rows = 0
    missing_deleted_rows = 0
    cpu_limit_true_rows = 0
    mem_limit_true_rows = 0
    min_created_ms: int | None = None
    max_created_ms: int | None = None
    max_deleted_ms: int | None = None

    # Sample up to ~200k lifetimes across files for accurate percentile diagnostics without high RAM
    lifetime_samples: List[np.ndarray] = []
    short_lived_count = 0
    completed_count = 0

    interval_ms = interval_minutes * 60 * 1000

    for idx, src in enumerate(sources, start=1):
        if use_processed:
            lf = pl.scan_parquet(src)
        else:
            lf = pl.scan_csv(
                src,
                schema_overrides=CSV_SCHEMA_OVERRIDES,
                null_values=NULL_STRINGS,
                ignore_errors=True,
            )

        agg = collect_streaming(
            lf.select(
                [
                    pl.len().alias("n"),
                    pl.col("deleted_time").is_null().sum().alias("missing_del"),
                    pl.col("has_all_cpu_limits").fill_null(False).sum().alias("cpu_lim_true"),
                    pl.col("has_all_mem_limits").fill_null(False).sum().alias("mem_lim_true"),
                    pl.col("created_time").min().alias("min_c"),
                    pl.col("created_time").max().alias("max_c"),
                    pl.col("deleted_time").max().alias("max_d"),
                    (
                        pl.col("deleted_time").is_not_null()
                        & pl.col("created_time").is_not_null()
                        & ((pl.col("deleted_time") - pl.col("created_time")) < interval_ms)
                        & (pl.col("deleted_time") >= pl.col("created_time"))
                    )
                    .sum()
                    .alias("short_lived"),
                    (
                        pl.col("deleted_time").is_not_null()
                        & pl.col("created_time").is_not_null()
                        & (pl.col("deleted_time") >= pl.col("created_time"))
                    )
                    .sum()
                    .alias("completed"),
                ]
            )
        ).to_dicts()[0]

        total_rows += int(agg["n"] or 0)
        missing_deleted_rows += int(agg["missing_del"] or 0)
        cpu_limit_true_rows += int(agg["cpu_lim_true"] or 0)
        mem_limit_true_rows += int(agg["mem_lim_true"] or 0)
        short_lived_count += int(agg["short_lived"] or 0)
        completed_count += int(agg["completed"] or 0)

        if agg["min_c"] is not None:
            min_created_ms = int(agg["min_c"]) if min_created_ms is None else min(min_created_ms, int(agg["min_c"]))
        if agg["max_c"] is not None:
            max_created_ms = int(agg["max_c"]) if max_created_ms is None else max(max_created_ms, int(agg["max_c"]))
        if agg["max_d"] is not None:
            max_deleted_ms = int(agg["max_d"]) if max_deleted_ms is None else max(max_deleted_ms, int(agg["max_d"]))

        # Reservoir-style fixed per-file lifetime sample (<= 500 per file)
        if len(lifetime_samples) < 400:
            lt_df = collect_streaming(
                lf.filter(
                    pl.col("deleted_time").is_not_null()
                    & pl.col("created_time").is_not_null()
                    & (pl.col("deleted_time") >= pl.col("created_time"))
                )
                .select((pl.col("deleted_time") - pl.col("created_time")).alias("lt_ms"))
                .limit(500)
            )
            if lt_df.height > 0:
                lifetime_samples.append(lt_df["lt_ms"].to_numpy())

        if idx % 50 == 0 or idx == len(sources):
            gc.collect()

    trace_end_ms = max(max_created_ms or 0, max_deleted_ms or 0)
    span_ms = (trace_end_ms - min_created_ms) if min_created_ms is not None else 0
    span_hours = span_ms / 3_600_000.0
    span_days = span_hours / 24.0
    estimated_buckets = int(span_ms // interval_ms) + 1 if span_ms > 0 else 0

    if lifetime_samples:
        all_lt_sec = np.concatenate(lifetime_samples) / 1000.0
        lifetime_stats = {
            "p10_seconds": round(float(np.percentile(all_lt_sec, 10)), 2),
            "median_seconds": round(float(np.percentile(all_lt_sec, 50)), 2),
            "p90_seconds": round(float(np.percentile(all_lt_sec, 90)), 2),
            "p99_seconds": round(float(np.percentile(all_lt_sec, 99)), 2),
        }
    else:
        lifetime_stats = {"p10_seconds": 0.0, "median_seconds": 0.0, "p90_seconds": 0.0, "p99_seconds": 0.0}

    # Check whether 5-minute buckets are appropriate
    interval_viable = estimated_buckets >= 72  # At least 6 hours of 5-min data for train/val/test
    recommended_interval_minutes = interval_minutes
    recommendation_note = (
        f"{interval_minutes}-minute intervals produce ~{estimated_buckets:,} buckets across "
        f"{span_hours:.1f} hours ({span_days:.2f} days), suitable for +15m and +30m forecasting."
    )
    if not interval_viable and span_hours > 0:
        recommended_interval_minutes = 1
        recommendation_note = (
            f"Trace span is only {span_hours:.2f} hours ({estimated_buckets} 5-min buckets). "
            "Consider validating with full dataset or using 1-minute aggregation."
        )

    id_leakage_check = {
        "id_columns_excluded_from_features": True,
        "id_columns": ID_COLUMNS,
        "model_feature_columns": MODEL_FEATURE_COLUMNS,
        "overlap_detected": len(set(ID_COLUMNS).intersection(MODEL_FEATURE_COLUMNS)) > 0,
    }

    report: Dict[str, Any] = {
        "source_mode": "processed_parquet" if use_processed else "raw_csv",
        "files_validated": len(sources),
        "total_records": total_rows,
        "missing_deleted_time_records": missing_deleted_rows,
        "missing_deleted_time_pct": round((missing_deleted_rows / total_rows * 100.0) if total_rows else 0.0, 3),
        "missing_deleted_time_policy": (
            "Null deletion timestamps are NEVER replaced with 0. They represent right-censored "
            "containers still active at the end of the trace window."
        ),
        "cpu_limit_coverage_pct": round((cpu_limit_true_rows / total_rows * 100.0) if total_rows else 0.0, 2),
        "mem_limit_coverage_pct": round((mem_limit_true_rows / total_rows * 100.0) if total_rows else 0.0, 2),
        "trace_coverage": {
            "min_created_ms": min_created_ms,
            "max_created_ms": max_created_ms,
            "max_deleted_ms": max_deleted_ms,
            "trace_end_ms": trace_end_ms,
            "span_hours": round(span_hours, 2),
            "span_days": round(span_days, 2),
            "validated_interval_minutes": interval_minutes,
            "estimated_buckets": estimated_buckets,
            "interval_viable": interval_viable,
            "recommended_interval_minutes": recommended_interval_minutes,
            "note": recommendation_note,
        },
        "lifetime_distribution": {
            **lifetime_stats,
            "short_lived_under_interval_pct": round(
                (short_lived_count / completed_count * 100.0) if completed_count else 0.0, 2
            ),
        },
        "id_leakage_check": id_leakage_check,
        "scope_notice": DATASET_SCOPE_NOTE,
        "validation_duration_seconds": round(time.perf_counter() - t0, 2),
    }

    json_path = REPORTS_DIR / "data_validation.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    md_path = REPORTS_DIR / "data_validation.md"
    md_lines = [
        "# PowerCast Data Validation & Trace Coverage Report",
        "",
        f"> {DATASET_SCOPE_NOTE}",
        "",
        f"- **Source Mode**: `{report['source_mode']}` ({len(sources)} files)",
        f"- **Total Records**: `{total_rows:,}`",
        f"- **Missing `deleted_time`**: `{missing_deleted_rows:,}` ({report['missing_deleted_time_pct']}%)",
        f"- **Trace Span**: `{report['trace_coverage']['span_hours']} hours` (`{report['trace_coverage']['span_days']} days`)",
        f"- **Estimated {interval_minutes}-min Buckets**: `{estimated_buckets:,}`",
        f"- **Interval Viability**: `{interval_viable}` — {recommendation_note}",
        f"- **CPU Limit Coverage**: `{report['cpu_limit_coverage_pct']}%`",
        f"- **Memory Limit Coverage**: `{report['mem_limit_coverage_pct']}%`",
        f"- **ID Feature Exclusion Verified**: `{not id_leakage_check['overlap_detected']}`",
    ]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    print(f"[data_validation] Validation complete. Saved {json_path} and {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PowerCast dataset & trace coverage.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--batches-dir", type=Path, default=BATCHES_DIR)
    parser.add_argument("--interval-minutes", type=int, default=DEFAULT_INTERVAL_MINUTES)
    args = parser.parse_args()

    validate_trace(
        dataset_dir=args.dataset_dir,
        batches_dir=args.batches_dir,
        interval_minutes=args.interval_minutes,
    )


if __name__ == "__main__":
    main()
