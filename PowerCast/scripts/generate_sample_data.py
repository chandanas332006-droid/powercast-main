"""Optional synthetic 12-column CSV generator for smoke-testing PowerCast locally.

This script is ONLY for validating the pipeline end-to-end on a small sample
before running against the full 670-file, 85.5M-record dataset on your D: drive.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.config import DATASET_DIR


def generate_synthetic_csvs(
    output_dir: Path,
    num_files: int = 5,
    rows_per_file: int = 20_000,
    span_hours: int = 48,
    seed: int = 42,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    total_span_ms = span_hours * 3600 * 1000
    cpu_powers = np.array([128, 256, 512, 1024, 2048, 4096], dtype=np.int64)
    mem_powers = np.array([128, 256, 512, 1024, 2048, 4096, 8192], dtype=np.int64)

    for file_idx in range(num_files):
        n = rows_per_file
        # Non-uniform arrival rate with diurnal + bursty waves
        base_t = rng.uniform(0, total_span_ms, size=n)
        diurnal_prob = 0.55 + 0.45 * np.sin(2 * np.pi * base_t / (24 * 3600 * 1000))
        keep_mask = rng.uniform(0, 1, size=n) < diurnal_prob
        created_ms = np.where(
            keep_mask,
            base_t,
            rng.uniform(0.35 * total_span_ms, 0.75 * total_span_ms, size=n),
        ).astype(np.int64)

        # Lifetime between 1 minute and 3 hours; ~8% right-censored (null deleted_time)
        lifetimes_ms = rng.exponential(scale=45 * 60 * 1000, size=n).astype(np.int64)
        lifetimes_ms = np.clip(lifetimes_ms, 30_000, 6 * 3600 * 1000)
        deleted_raw = created_ms + lifetimes_ms
        is_missing_del = rng.uniform(0, 1, size=n) < 0.08
        deleted_series = pd.Series(deleted_raw, dtype="Int64")
        deleted_series[is_missing_del] = pd.NA

        req_cpu = rng.choice(cpu_powers, size=n, p=[0.25, 0.30, 0.22, 0.13, 0.07, 0.03])
        req_mem = rng.choice(mem_powers, size=n, p=[0.15, 0.25, 0.25, 0.18, 0.10, 0.05, 0.02])

        has_cpu_lim = rng.uniform(0, 1, size=n) < 0.78
        has_mem_lim = rng.uniform(0, 1, size=n) < 0.84

        lim_cpu = pd.Series(req_cpu * rng.choice([1, 2], size=n), dtype="Int64")
        lim_cpu[~has_cpu_lim] = pd.NA

        lim_mem = pd.Series(req_mem * rng.choice([1, 2], size=n), dtype="Int64")
        lim_mem[~has_mem_lim] = pd.NA

        num_containers = rng.choice([1, 2, 4], size=n, p=[0.80, 0.15, 0.05])

        df = pd.DataFrame(
            {
                "invocation_id": [f"inv_{file_idx:03d}_{i:07d}" for i in range(n)],
                "customer_id": [f"cust_{c:04d}" for c in rng.integers(0, 450, size=n)],
                "container_group_id": [f"cg_{g:05d}" for g in rng.integers(0, 2500, size=n)],
                "created_time": created_ms,
                "deleted_time": deleted_series,
                "requested_cpu": req_cpu,
                "requested_memory_mib": req_mem,
                "limit_cpu": lim_cpu,
                "limit_memory_mib": lim_mem,
                "num_containers": num_containers,
                "has_all_cpu_limits": has_cpu_lim,
                "has_all_mem_limits": has_mem_lim,
            }
        )

        out_path = output_dir / f"workload_part_{file_idx:04d}.csv"
        df.to_csv(out_path, index=False)
        print(f"Generated {out_path} ({n:,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 12-col CSVs for smoke testing.")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--num-files", type=int, default=5)
    parser.add_argument("--rows-per-file", type=int, default=20_000)
    parser.add_argument("--span-hours", type=int, default=72)
    args = parser.parse_args()

    generate_synthetic_csvs(
        output_dir=args.output_dir,
        num_files=args.num_files,
        rows_per_file=args.rows_per_file,
        span_hours=args.span_hours,
    )


if __name__ == "__main__":
    main()
