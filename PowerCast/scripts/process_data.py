"""Memory-safe Polars lazy/streaming ETL pipeline for PowerCast.

Processes 670 CSV files (~85.5M records) without loading the dataset into Pandas:
- Converts requested_cpu (millicores) -> requested_cpu_cores (CPU cores)
- Converts requested_memory_mib (MiB) -> requested_memory_gib (GiB)
- Converts nullable limit_cpu / limit_memory_mib while preserving nulls
- NEVER replaces missing deleted_time with 0
- Writes zstd-compressed Parquet batches atomically
- Supports checkpointed resume after interruption
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import polars as pl

from scripts.check_dataset import CSV_SCHEMA_OVERRIDES, NULL_STRINGS, collect_streaming, discover_csv_files
from scripts.config import (
    BATCHES_DIR,
    DATASET_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ensure_directories,
)


def load_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"completed_files": {}, "failed_files": {}}


def save_checkpoint(checkpoint_path: Path, state: Dict[str, Any]) -> None:
    tmp_path = checkpoint_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
    tmp_path.replace(checkpoint_path)


def process_single_csv(
    csv_path: Path,
    out_parquet_path: Path,
    compression: str = "zstd",
) -> Dict[str, int]:
    """Stream-process one CSV into a compressed Parquet file atomically."""
    lf = pl.scan_csv(
        csv_path,
        schema_overrides=CSV_SCHEMA_OVERRIDES,
        null_values=NULL_STRINGS,
        ignore_errors=True,
    )

    # Count raw rows first for audit accuracy
    raw_count = int(collect_streaming(lf.select(pl.len().alias("n")))["n"][0])

    # Validity filter: keep valid timestamps and non-negative requests; preserve null deleted_time!
    valid_lf = lf.filter(
        pl.col("invocation_id").is_not_null()
        & pl.col("created_time").is_not_null()
        & pl.col("requested_cpu").is_not_null()
        & pl.col("requested_memory_mib").is_not_null()
        & (pl.col("requested_cpu") >= 0)
        & (pl.col("requested_memory_mib") >= 0)
        & (pl.col("num_containers").fill_null(1) > 0)
        & (
            pl.col("deleted_time").is_null()
            | (pl.col("deleted_time") >= pl.col("created_time"))
        )
    )

    transformed_lf = valid_lf.select(
        [
            pl.col("invocation_id").cast(pl.String),
            pl.col("customer_id").cast(pl.String),
            pl.col("container_group_id").cast(pl.String),
            pl.col("created_time").cast(pl.Int64),
            # Preserve nullable deleted_time strictly (never fillna(0))
            pl.col("deleted_time").cast(pl.Int64),
            pl.col("deleted_time").is_null().alias("is_deleted_time_missing"),
            # Unit conversions
            (pl.col("requested_cpu") / 1000.0).cast(pl.Float32).alias("requested_cpu_cores"),
            (pl.col("requested_memory_mib") / 1024.0).cast(pl.Float32).alias("requested_memory_gib"),
            # Nullable limits converted preserving nulls
            (pl.col("limit_cpu") / 1000.0).cast(pl.Float32).alias("limit_cpu_cores"),
            (pl.col("limit_memory_mib") / 1024.0).cast(pl.Float32).alias("limit_memory_gib"),
            pl.col("num_containers").fill_null(1).cast(pl.Int32).alias("num_containers"),
            pl.col("has_all_cpu_limits").fill_null(False).cast(pl.Boolean).alias("has_all_cpu_limits"),
            pl.col("has_all_mem_limits").fill_null(False).cast(pl.Boolean).alias("has_all_mem_limits"),
        ]
    )

    df = collect_streaming(transformed_lf)
    valid_count = df.height
    dropped_count = raw_count - valid_count

    tmp_parquet = out_parquet_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_parquet, compression=compression, statistics=True)
    tmp_parquet.replace(out_parquet_path)

    del df
    gc.collect()

    return {
        "raw_rows": raw_count,
        "valid_rows": valid_count,
        "dropped_rows": dropped_count,
    }


def run_processing(
    dataset_dir: Path,
    batches_dir: Path,
    resume: bool = True,
    force: bool = False,
    compression: str = "zstd",
) -> Dict[str, Any]:
    ensure_directories()
    batches_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = PROCESSED_DIR / "process_checkpoint.json"

    csv_files = discover_csv_files(dataset_dir)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")

    state = {"completed_files": {}, "failed_files": {}} if force else load_checkpoint(checkpoint_path)
    completed = state["completed_files"]

    total_files = len(csv_files)
    t0 = time.perf_counter()
    processed_this_run = 0
    skipped_this_run = 0

    print(f"[process_data] Found {total_files} CSV files. Resume={resume}, Force={force}")

    for idx, csv_path in enumerate(csv_files, start=1):
        key = str(csv_path.resolve())
        out_name = f"{idx - 1:04d}_{csv_path.stem}.parquet"
        out_path = batches_dir / out_name

        if resume and not force and key in completed and out_path.exists():
            skipped_this_run += 1
            continue

        try:
            stats = process_single_csv(csv_path, out_path, compression=compression)
            completed[key] = {
                "output_file": out_name,
                **stats,
                "parquet_bytes": out_path.stat().st_size,
            }
            state["failed_files"].pop(key, None)
            save_checkpoint(checkpoint_path, state)
            processed_this_run += 1

            elapsed = time.perf_counter() - t0
            rate = processed_this_run / elapsed if elapsed > 0 else 0.0
            remaining = total_files - idx
            eta_sec = remaining / rate if rate > 0 else 0.0

            if processed_this_run % 10 == 0 or idx == total_files:
                print(
                    f"[process_data] [{idx}/{total_files}] {csv_path.name} -> {out_name} | "
                    f"valid={stats['valid_rows']:,} dropped={stats['dropped_rows']:,} | "
                    f"ETA={eta_sec / 60:.1f} min"
                )
        except Exception as exc:
            state["failed_files"][key] = str(exc)
            save_checkpoint(checkpoint_path, state)
            print(f"[process_data] ERROR on {csv_path.name}: {exc}")

    total_raw = sum(v["raw_rows"] for v in completed.values())
    total_valid = sum(v["valid_rows"] for v in completed.values())
    total_dropped = sum(v["dropped_rows"] for v in completed.values())
    total_parquet_bytes = sum(v["parquet_bytes"] for v in completed.values())

    summary = {
        "dataset_dir": str(dataset_dir),
        "batches_dir": str(batches_dir),
        "total_csv_files": total_files,
        "completed_files_count": len(completed),
        "failed_files_count": len(state["failed_files"]),
        "processed_this_run": processed_this_run,
        "skipped_resumed": skipped_this_run,
        "total_raw_rows": total_raw,
        "total_valid_rows": total_valid,
        "total_dropped_rows": total_dropped,
        "total_parquet_size_gib": round(total_parquet_bytes / (1024**3), 4),
        "compression": compression,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    summary_path = REPORTS_DIR / "processing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"[process_data] Done: {len(completed)}/{total_files} files | "
        f"valid_rows={total_valid:,} | parquet_size={summary['total_parquet_size_gib']:.4f} GiB"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-process raw CSVs into compressed Parquet.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--batches-dir", type=Path, default=BATCHES_DIR)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--compression", default="zstd", choices=["zstd", "snappy", "lz4"])
    args = parser.parse_args()

    run_processing(
        dataset_dir=args.dataset_dir,
        batches_dir=args.batches_dir,
        resume=not args.no_resume,
        force=args.force,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()
