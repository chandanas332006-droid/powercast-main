"""Dataset inspection script for PowerCast (supports 670 CSVs / ~85.5M rows on 16 GB RAM).

Checks:
- Discovers all CSV files recursively or in DATASET_DIR
- Verifies expected file count (670) and calculates total file size
- Validates all 12 expected columns and detects schema/dtype differences across files
- Aggregates row counts, null counts, invalid values, and power-of-two request audits
- Performs memory-bounded duplicate detection on invocation_id via hash sharding
- Saves reports/dataset_inspection.json, reports/dataset_inspection.md, reports/file_inventory.csv
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl

from scripts.config import (
    DATASET_DIR,
    EXPECTED_COLUMNS,
    EXPECTED_FILE_COUNT,
    REPORTS_DIR,
    ensure_directories,
)

# Explicit safe schema overrides for CSV scanning (IDs always remain String/Utf8)
CSV_SCHEMA_OVERRIDES: Dict[str, pl.DataType] = {
    "invocation_id": pl.String,
    "customer_id": pl.String,
    "container_group_id": pl.String,
    "created_time": pl.Int64,
    "deleted_time": pl.Int64,
    "requested_cpu": pl.Float64,
    "requested_memory_mib": pl.Float64,
    "limit_cpu": pl.Float64,
    "limit_memory_mib": pl.Float64,
    "num_containers": pl.Int64,
    "has_all_cpu_limits": pl.Boolean,
    "has_all_mem_limits": pl.Boolean,
}

NULL_STRINGS = ["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"]


def collect_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect a Polars LazyFrame using streaming engine across Polars versions."""
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect(streaming=True)  # type: ignore[call-arg]


def discover_csv_files(dataset_dir: Path) -> List[Path]:
    """Find all CSV files sorted naturally."""
    if not dataset_dir.exists():
        return []
    files = sorted(dataset_dir.rglob("*.csv"))
    return [f for f in files if f.is_file()]


def inspect_single_file(
    csv_path: Path,
    dup_shard_dir: Optional[Path],
    num_shards: int = 16,
) -> Dict[str, Any]:
    """Inspect schema, nulls, invalid values, and hash shards for one CSV file."""
    file_size = csv_path.stat().st_size

    # 1. Inspect raw inferred schema on a small sample to catch schema drift
    sample_df = pl.read_csv(
        csv_path,
        n_rows=1000,
        infer_schema_length=1000,
        null_values=NULL_STRINGS,
        ignore_errors=True,
    )
    raw_columns = list(sample_df.columns)
    raw_dtypes = {col: str(dtype) for col, dtype in sample_df.schema.items()}

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in raw_columns]
    extra_cols = [c for c in raw_columns if c not in EXPECTED_COLUMNS]
    order_matches = raw_columns == EXPECTED_COLUMNS

    if missing_cols:
        return {
            "file": csv_path.name,
            "path": str(csv_path),
            "size_bytes": file_size,
            "row_count": 0,
            "missing_columns": missing_cols,
            "extra_columns": extra_cols,
            "column_order_matches": order_matches,
            "raw_dtypes": raw_dtypes,
            "schema_valid": False,
            "error": f"Missing expected columns: {missing_cols}",
        }

    # 2. Streaming scan with enforced schema overrides
    lf = pl.scan_csv(
        csv_path,
        schema_overrides=CSV_SCHEMA_OVERRIDES,
        null_values=NULL_STRINGS,
        ignore_errors=True,
    )

    # Build single-pass aggregation expressions
    null_exprs = [pl.col(c).null_count().alias(f"null__{c}") for c in EXPECTED_COLUMNS]
    invalid_exprs = [
        pl.len().alias("row_count"),
        (pl.col("requested_cpu") < 0).sum().alias("neg_requested_cpu"),
        (pl.col("requested_cpu") == 0).sum().alias("zero_requested_cpu"),
        (pl.col("requested_memory_mib") < 0).sum().alias("neg_requested_mem"),
        (pl.col("requested_memory_mib") == 0).sum().alias("zero_requested_mem"),
        (pl.col("limit_cpu") < 0).sum().alias("neg_limit_cpu"),
        (pl.col("limit_memory_mib") < 0).sum().alias("neg_limit_mem"),
        (pl.col("num_containers") <= 0).sum().alias("non_pos_num_containers"),
        (
            pl.col("deleted_time").is_not_null()
            & pl.col("created_time").is_not_null()
            & (pl.col("deleted_time") < pl.col("created_time"))
        )
        .sum()
        .alias("deleted_before_created"),
        # Power-of-two audit on positive integer values
        (
            (pl.col("requested_cpu") > 0)
            & (pl.col("requested_cpu") == pl.col("requested_cpu").floor())
            & (
                (
                    pl.col("requested_cpu").cast(pl.Int64)
                    & (pl.col("requested_cpu").cast(pl.Int64) - 1)
                )
                != 0
            )
        )
        .sum()
        .alias("non_pow2_cpu"),
        (
            (pl.col("requested_memory_mib") > 0)
            & (pl.col("requested_memory_mib") == pl.col("requested_memory_mib").floor())
            & (
                (
                    pl.col("requested_memory_mib").cast(pl.Int64)
                    & (pl.col("requested_memory_mib").cast(pl.Int64) - 1)
                )
                != 0
            )
        )
        .sum()
        .alias("non_pow2_mem"),
        pl.col("created_time").min().alias("min_created_time"),
        pl.col("created_time").max().alias("max_created_time"),
        pl.col("deleted_time").max().alias("max_deleted_time"),
    ]

    stats_df = collect_streaming(lf.select(null_exprs + invalid_exprs))
    stats = stats_df.to_dicts()[0]

    # 3. Memory-bounded duplicate check via 64-bit hash sharding
    intra_file_dups = 0
    if dup_shard_dir is not None and stats["row_count"] > 0:
        hashes_df = collect_streaming(
            lf.select(pl.col("invocation_id").drop_nulls().hash(seed=2025).alias("h"))
        )
        hashes = hashes_df["h"].to_numpy()
        unique_in_file = np.unique(hashes)
        intra_file_dups = int(len(hashes) - len(unique_in_file))

        # Append unique hashes per shard to binary shard files (8 bytes per row)
        shard_ids = unique_in_file % num_shards
        for s in range(num_shards):
            shard_vals = unique_in_file[shard_ids == s]
            if len(shard_vals) > 0:
                shard_file = dup_shard_dir / f"shard_{s:02d}.bin"
                with open(shard_file, "ab") as fh:
                    shard_vals.astype(np.uint64).tofile(fh)
        del hashes_df, hashes, unique_in_file

    null_counts = {c: int(stats.get(f"null__{c}") or 0) for c in EXPECTED_COLUMNS}

    return {
        "file": csv_path.name,
        "path": str(csv_path),
        "size_bytes": file_size,
        "row_count": int(stats["row_count"] or 0),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "column_order_matches": order_matches,
        "raw_dtypes": raw_dtypes,
        "schema_valid": True,
        "null_counts": null_counts,
        "invalid_counts": {
            "neg_requested_cpu": int(stats["neg_requested_cpu"] or 0),
            "zero_requested_cpu": int(stats["zero_requested_cpu"] or 0),
            "neg_requested_mem": int(stats["neg_requested_mem"] or 0),
            "zero_requested_mem": int(stats["zero_requested_mem"] or 0),
            "neg_limit_cpu": int(stats["neg_limit_cpu"] or 0),
            "neg_limit_mem": int(stats["neg_limit_mem"] or 0),
            "non_pos_num_containers": int(stats["non_pos_num_containers"] or 0),
            "deleted_before_created": int(stats["deleted_before_created"] or 0),
            "non_pow2_cpu": int(stats["non_pow2_cpu"] or 0),
            "non_pow2_mem": int(stats["non_pow2_mem"] or 0),
            "intra_file_duplicate_invocation_ids": intra_file_dups,
        },
        "min_created_time": stats["min_created_time"],
        "max_created_time": stats["max_created_time"],
        "max_deleted_time": stats["max_deleted_time"],
        "error": None,
    }


def count_global_hash_duplicates(dup_shard_dir: Path, num_shards: int = 16) -> int:
    """Count cross-file duplicate invocation_id hashes from binary shard files."""
    cross_file_dups = 0
    for s in range(num_shards):
        shard_file = dup_shard_dir / f"shard_{s:02d}.bin"
        if not shard_file.exists():
            continue
        arr = np.fromfile(shard_file, dtype=np.uint64)
        if len(arr) > 0:
            cross_file_dups += int(len(arr) - len(np.unique(arr)))
        del arr
        gc.collect()
    return cross_file_dups


def run_inspection(
    dataset_dir: Path,
    expected_files: int = EXPECTED_FILE_COUNT,
    check_duplicates: bool = True,
) -> Dict[str, Any]:
    ensure_directories()
    t0 = time.perf_counter()

    csv_files = discover_csv_files(dataset_dir)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {dataset_dir}. "
            "Set POWERCAST_DATASET_DIR in .env or pass --dataset-dir."
        )

    print(f"[check_dataset] Discovered {len(csv_files)} CSV files in {dataset_dir}")

    dup_tmp_dir: Optional[Path] = None
    if check_duplicates:
        dup_tmp_dir = Path(tempfile.mkdtemp(prefix="powercast_dups_"))

    file_reports: List[Dict[str, Any]] = []
    total_rows = 0
    total_bytes = 0
    agg_nulls: Counter[str] = Counter()
    agg_invalids: Counter[str] = Counter()
    dtype_variants: Dict[str, Counter[str]] = {c: Counter() for c in EXPECTED_COLUMNS}
    schema_errors: List[str] = []
    min_created: Optional[int] = None
    max_created: Optional[int] = None
    max_deleted: Optional[int] = None

    try:
        for idx, csv_path in enumerate(csv_files, start=1):
            rep = inspect_single_file(csv_path, dup_shard_dir=dup_tmp_dir)
            file_reports.append(rep)
            total_bytes += rep["size_bytes"]
            total_rows += rep["row_count"]

            if not rep["schema_valid"]:
                schema_errors.append(f"{rep['file']}: {rep['error']}")
            else:
                for col, count in rep["null_counts"].items():
                    agg_nulls[col] += count
                for k, count in rep["invalid_counts"].items():
                    agg_invalids[k] += count
                for col in EXPECTED_COLUMNS:
                    dtype_variants[col][rep["raw_dtypes"].get(col, "MISSING")] += 1

                if rep["min_created_time"] is not None:
                    min_created = (
                        rep["min_created_time"]
                        if min_created is None
                        else min(min_created, int(rep["min_created_time"]))
                    )
                if rep["max_created_time"] is not None:
                    max_created = (
                        rep["max_created_time"]
                        if max_created is None
                        else max(max_created, int(rep["max_created_time"]))
                    )
                if rep["max_deleted_time"] is not None:
                    max_deleted = (
                        rep["max_deleted_time"]
                        if max_deleted is None
                        else max(max_deleted, int(rep["max_deleted_time"]))
                    )

            if idx % 25 == 0 or idx == len(csv_files):
                elapsed = time.perf_counter() - t0
                print(
                    f"[check_dataset] {idx}/{len(csv_files)} files inspected | "
                    f"rows={total_rows:,} | size={total_bytes / (1024**3):.2f} GiB | "
                    f"elapsed={elapsed:.1f}s"
                )
                gc.collect()

        cross_file_dups = 0
        if check_duplicates and dup_tmp_dir is not None:
            print("[check_dataset] Checking cross-file duplicate invocation_id hashes...")
            cross_file_dups = count_global_hash_duplicates(dup_tmp_dir)
    finally:
        if dup_tmp_dir is not None and dup_tmp_dir.exists():
            shutil.rmtree(dup_tmp_dir, ignore_errors=True)

    # Summarize dtype consistency
    schema_drift = {
        col: dict(counts)
        for col, counts in dtype_variants.items()
        if len(counts) > 1
    }

    sizes = [r["size_bytes"] for r in file_reports]
    report: Dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "expected_file_count": expected_files,
        "found_file_count": len(csv_files),
        "all_expected_files_present": len(csv_files) == expected_files,
        "missing_file_count": max(0, expected_files - len(csv_files)),
        "total_size_bytes": total_bytes,
        "total_size_mib": round(total_bytes / (1024**2), 2),
        "total_size_gib": round(total_bytes / (1024**3), 4),
        "file_size_stats_mib": {
            "min": round(min(sizes) / (1024**2), 2),
            "median": round(float(np.median(sizes)) / (1024**2), 2),
            "max": round(max(sizes) / (1024**2), 2),
        },
        "total_records": total_rows,
        "expected_columns": EXPECTED_COLUMNS,
        "schema_error_count": len(schema_errors),
        "schema_errors": schema_errors[:50],
        "schema_dtype_drift_across_files": schema_drift,
        "null_counts": {c: int(agg_nulls[c]) for c in EXPECTED_COLUMNS},
        "null_percentages": {
            c: round((agg_nulls[c] / total_rows * 100.0) if total_rows else 0.0, 4)
            for c in EXPECTED_COLUMNS
        },
        "invalid_value_counts": {
            **{k: int(v) for k, v in agg_invalids.items()},
            "cross_file_duplicate_invocation_ids": cross_file_dups,
            "total_duplicate_invocation_ids": int(
                agg_invalids["intra_file_duplicate_invocation_ids"] + cross_file_dups
            ),
        },
        "time_range_ms": {
            "min_created_time": min_created,
            "max_created_time": max_created,
            "max_deleted_time": max_deleted,
            "span_hours": (
                round((max(max_created or 0, max_deleted or 0) - min_created) / 3_600_000, 2)
                if min_created is not None
                else 0.0
            ),
        },
        "inspection_duration_seconds": round(time.perf_counter() - t0, 2),
    }

    # Save JSON report
    json_path = REPORTS_DIR / "dataset_inspection.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # Save per-file CSV inventory
    inv_path = REPORTS_DIR / "file_inventory.csv"
    with open(inv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "size_bytes", "row_count", "schema_valid", "deleted_time_nulls", "error"])
        for r in file_reports:
            writer.writerow([
                r["file"],
                r["size_bytes"],
                r["row_count"],
                r["schema_valid"],
                r.get("null_counts", {}).get("deleted_time", 0),
                r.get("error") or "",
            ])

    # Save Markdown summary
    md_path = REPORTS_DIR / "dataset_inspection.md"
    md_lines = [
        "# PowerCast Dataset Quality & Inspection Report",
        "",
        f"- **Dataset Directory**: `{dataset_dir}`",
        f"- **Files Found / Expected**: `{len(csv_files)} / {expected_files}`",
        f"- **Total Size**: `{report['total_size_gib']:.4f} GiB` ({total_bytes:,} bytes)",
        f"- **Total Records**: `{total_rows:,}`",
        f"- **Schema Errors**: `{len(schema_errors)}`",
        f"- **Time Span**: `{report['time_range_ms']['span_hours']} hours`",
        "",
        "## Missing Values by Column",
        "",
        "| Column | Null Count | Null % |",
        "|---|---:|---:|",
    ]
    for col in EXPECTED_COLUMNS:
        md_lines.append(
            f"| `{col}` | {report['null_counts'][col]:,} | {report['null_percentages'][col]:.4f}% |"
        )
    md_lines.extend(
        [
            "",
            "## Invalid Values & Duplicates",
            "",
            "| Check | Count |",
            "|---|---:|",
        ]
    )
    for k, v in report["invalid_value_counts"].items():
        md_lines.append(f"| `{k}` | {v:,} |")

    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    print(f"[check_dataset] Reports saved to {json_path}, {md_path}, {inv_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw container workload CSV dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--expected-files", type=int, default=EXPECTED_FILE_COUNT)
    parser.add_argument(
        "--skip-duplicates",
        action="store_true",
        help="Skip cross-file invocation_id hash duplicate check for faster inspection.",
    )
    args = parser.parse_args()

    run_inspection(
        dataset_dir=args.dataset_dir,
        expected_files=args.expected_files,
        check_duplicates=not args.skip_duplicates,
    )


if __name__ == "__main__":
    main()
