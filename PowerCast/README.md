# PowerCast — Short-Term Data Center Workload Forecasting System

PowerCast is an end-to-end data engineering, deep-learning time-series forecasting, and AI operational advisory platform designed to process **85.5 million container workload records across 670 CSV files** on a **16 GB RAM Windows laptop** with SSD storage.

> **Important Scope Notice**  
> This dataset contains **requested CPU** (millicores → CPU cores) and **requested memory** (MiB → GiB). It does **NOT** contain electrical power consumption (kW), actual CPU utilization, GPU utilization, or cooling measurements. PowerCast never claims to forecast those unobserved measurements.

---

## Project Structure

```text
PowerCast/
├── dataset/                # Place 670 CSV files here (or set POWERCAST_DATASET_DIR in .env)
├── processed/              # Compressed zstd Parquet batches + aggregated workload_timeseries.parquet
├── reports/                # Inspection, validation, aggregation, and test evaluation reports
├── models/                 # Trained Baseline, PyTorch GRU, Transformer weights & scalers
├── scripts/
│   ├── config.py           # Paths, schema constants, and feature/target definitions
│   ├── generate_sample_data.py  # Optional synthetic 12-col CSV generator for quick smoke tests
│   ├── check_dataset.py    # 670-file discovery, schema/dtype audit, nulls, memory-safe dup check
│   ├── data_validation.py  # Trace coverage, interval validation, ID isolation check
│   ├── process_data.py     # Polars lazy/streaming CSV -> compressed Parquet with resume checkpoint
│   ├── aggregate_data.py   # O(N + T) difference-array sweep-line aggregation (5-min intervals)
│   ├── dataset_utils.py    # Chronological 70/15/15 splits, causal features, train-only scalers
│   ├── train_baseline.py   # Persistence + Multi-Output Ridge Regression baseline
│   ├── train_gru.py        # PyTorch 2-layer GRU (+ optional LSTM) multi-horizon forecaster
│   ├── train_transformer.py# PyTorch Transformer Encoder multi-horizon forecaster
│   ├── evaluate.py         # MAE, RMSE, MAPE & Peak-Demand (P90) evaluation + best-model selection
│   ├── predict.py          # Saved-model inference (+15 min and +30 min CPU & Memory)
│   └── gemini_advisor.py   # Google Gemini API operational advisor + deterministic fallback
├── app.py                  # 4-page Streamlit + Plotly interactive dashboard
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup on Windows (16 GB RAM, D: Drive Dataset)

1. **Create and activate a Python virtual environment** inside `PowerCast\`:

   ```powershell
   cd PowerCast
   python -m venv .venv
   .venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:

   ```powershell
   copy .env.example .env
   ```

   Edit `.env` to point directly to your D: drive CSV directory and set your Gemini API key:

   ```ini
   GEMINI_API_KEY=your_gemini_api_key_here
   POWERCAST_DATASET_DIR=D:\path\to\your\670_csv_files
   ```

   *(Leave `GEMINI_API_KEY` blank if you want to run Page 4 in deterministic offline fallback mode.)*

---

## End-to-End Execution Pipeline

Run all commands from inside `PowerCast/` using `python -m scripts.<module>`:

### 1. Inspect Raw 670 CSV Files
```powershell
python -m scripts.check_dataset
```
- Discovers all CSVs, checks against 670 expected files, sums total GiB size, audits all 12 columns and schema drift, counts nulls/invalid records, and performs memory-bounded `invocation_id` hash-shard duplicate detection.
- Outputs: `reports/dataset_inspection.json`, `reports/dataset_inspection.md`, `reports/file_inventory.csv`.

### 2. Stream-Process CSVs to Compressed Parquet (Resumable)
```powershell
python -m scripts.process_data
```
- Uses Polars lazy/streaming file-by-file so RAM stays flat well under 16 GB.
- Converts `requested_cpu` (millicores → CPU cores) and `requested_memory_mib` (MiB → GiB).
- Preserves nullable `deleted_time` (`null` is **never** replaced with `0`), `limit_cpu`, and `limit_memory_mib`.
- Writes `zstd`-compressed Parquet batches atomically and checkpoints progress in `processed/process_checkpoint.json`—if interrupted (`Ctrl+C`), simply re-run `python -m scripts.process_data` to resume seamlessly.

### 3. Validate Trace Coverage & 5-Minute Interval Suitability
```powershell
python -m scripts.data_validation
```
- Audits trace span (`created_time` to `deleted_time`), container lifetime distribution, limit coverage, and confirms ID columns (`invocation_id`, `customer_id`, `container_group_id`) are strictly excluded from ML features.

### 4. Time-Series Aggregation (5-Minute Intervals)
```powershell
python -m scripts.aggregate_data
```
- **O(N + T) Sweep-Line Difference Arrays:** Aggregates all 85.5M container lifecycles in seconds and < 50 MB RAM without expensive interval-explosion joins.
- **Missing `deleted_time` Handling:** Records with `deleted_time IS NULL` are treated as **right-censored active containers** (active from `created_time` through `trace_end_ms`), while `deleted_container_count` only increments when `deleted_time` is non-null.
- **`num_containers` Policy:** Resource requests are **not** multiplied by `num_containers` by default (`--scale-by-num-containers` is opt-in only if dataset documentation confirms per-container scaling).

### 5. Train Forecasting Models (Chronological 70 / 15 / 15 Splits)
```powershell
python -m scripts.train_baseline
python -m scripts.train_gru
python -m scripts.train_transformer
```
*(Optional LSTM variant: `python -m scripts.train_gru --rnn-type lstm`)*

### 6. Evaluate & Select Best Model on Held-Out Test Split
```powershell
python -m scripts.evaluate
```
Computes **MAE**, **RMSE**, **MAPE**, and **Peak-Demand Performance (Top-10% P90 MAE, Peak RMSE, Peak Recall/Precision/F1)** across Persistence, Ridge, GRU, and Transformer, and saves `models/best_model_meta.json` and `reports/model_comparison.csv`.

### 7. Run Standalone Forecast Inference
```powershell
python -m scripts.predict
```

### 8. Launch Streamlit + Plotly Dashboard
```powershell
streamlit run app.py
```

---

## Optional Quick Smoke Test (Before Running All 670 CSVs)
If you want to verify your Python environment on 100,000 synthetic rows first:
```powershell
python -m scripts.generate_sample_data --num-files 5 --rows-per-file 20000
python -m scripts.check_dataset --expected-files 5
python -m scripts.process_data
python -m scripts.data_validation
python -m scripts.aggregate_data
python -m scripts.train_baseline
python -m scripts.train_gru --epochs 15
python -m scripts.train_transformer --epochs 15
python -m scripts.evaluate
streamlit run app.py
```
