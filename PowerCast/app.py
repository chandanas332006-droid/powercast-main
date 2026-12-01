"""PowerCast — Short-Term Data Center Workload Forecasting Dashboard (Streamlit + Plotly).

Pages:
1. Overview: Processed records, processed files, dataset time coverage, data quality statistics
2. Resource Monitoring: CPU & memory demand time-series, active containers, limit coverage, workload trends
3. Forecasting: +15m and +30m CPU/memory forecasts, historical vs predicted comparison, peak warnings
4. AI Recommendations: Gemini-powered operational guidance (with offline deterministic fallback)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import streamlit as st

# Ensure PowerCast/ root is on sys.path when launched via `streamlit run app.py`
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.config import (  # noqa: E402
    DATASET_SCOPE_NOTE,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    TIMESERIES_FILENAME,
)
from scripts.gemini_advisor import get_operational_recommendations  # noqa: E402
from scripts.predict import run_forecast  # noqa: E402

st.set_page_config(
    page_title="PowerCast — Workload Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_timeseries_df(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    if not p.exists():
        return None
    df = pl.read_parquet(p).sort("timestamp_ms").to_pandas()
    df["relative_hour"] = (df["timestamp_ms"] - df["timestamp_ms"].iloc[0]) / 3_600_000.0
    df["time_label"] = df["relative_hour"].map(lambda h: f"T+{h:.2f}h")
    return df


@st.cache_data(show_spinner=False)
def load_test_predictions_df(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    if not p.exists():
        return None
    return pl.read_parquet(p).sort("timestamp_ms").to_pandas()


def render_scope_banner() -> None:
    st.info(DATASET_SCOPE_NOTE)


def page_overview(
    inspection: Optional[Dict[str, Any]],
    validation: Optional[Dict[str, Any]],
    processing: Optional[Dict[str, Any]],
    aggregation: Optional[Dict[str, Any]],
    ts_df: Optional[pd.DataFrame],
) -> None:
    st.title("Overview — Dataset Coverage & Data Quality")
    render_scope_banner()

    if not any([inspection, validation, processing, aggregation]) and ts_df is None:
        st.warning(
            "No pipeline reports or processed Parquet data found yet. Run "
            "`python -m scripts.check_dataset`, `process_data`, and `aggregate_data` first."
        )
        return

    records_count = (
        (processing or {}).get("total_valid_rows")
        or (inspection or {}).get("total_records")
        or (aggregation or {}).get("total_source_records")
        or 0
    )
    files_count = (
        (processing or {}).get("completed_files_count")
        or (inspection or {}).get("found_file_count")
        or 0
    )
    expected_files = (inspection or {}).get("expected_file_count", 670)
    span_hours = (
        (aggregation or {}).get("trace_span_hours")
        or (validation or {}).get("trace_coverage", {}).get("span_hours")
        or (inspection or {}).get("time_range_ms", {}).get("span_hours")
        or 0.0
    )
    missing_del_pct = (
        (validation or {}).get("missing_deleted_time_pct")
        or (inspection or {}).get("null_percentages", {}).get("deleted_time")
        or 0.0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Records", f"{records_count:,}")
    c2.metric("Processed CSV Files", f"{files_count:,} / {expected_files:,}")
    c3.metric("Dataset Time Coverage", f"{span_hours:,.1f} hrs ({span_hours / 24:.2f} days)")
    c4.metric("Missing deleted_time", f"{missing_del_pct:.2f}%")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Data Quality & Schema Audit")
        if inspection:
            st.write(
                f"**Dataset Size:** {inspection.get('total_size_gib', 0):.3f} GiB raw CSV  |  "
                f"**Schema Errors:** {inspection.get('schema_error_count', 0)}"
            )
            nulls = inspection.get("null_counts", {})
            null_pcts = inspection.get("null_percentages", {})
            null_df = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Null Count": nulls.get(col, 0),
                        "Null %": null_pcts.get(col, 0.0),
                    }
                    for col in inspection.get("expected_columns", [])
                ]
            )
            st.dataframe(null_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `python -m scripts.check_dataset` to generate raw schema & null audit stats.")

    with col_right:
        st.subheader("Invalid Values, Duplicates & Missing Deletion Policy")
        if inspection:
            inv = inspection.get("invalid_value_counts", {})
            inv_df = pd.DataFrame(
                [{"Check": k.replace("_", " ").title(), "Count": v} for k, v in inv.items()]
            )
            st.dataframe(inv_df, use_container_width=True, hide_index=True)

        if validation:
            st.markdown("**Trace Coverage & Interval Validation**")
            tc = validation.get("trace_coverage", {})
            st.write(tc.get("note", ""))
            st.write(
                f"- **CPU Limit Coverage:** {validation.get('cpu_limit_coverage_pct', 0):.2f}%\n"
                f"- **Memory Limit Coverage:** {validation.get('mem_limit_coverage_pct', 0):.2f}%\n"
                f"- **ID Columns Excluded from Features:** {not validation.get('id_leakage_check', {}).get('overlap_detected', False)}"
            )
        if aggregation:
            st.caption(aggregation.get("missing_deleted_time_handling", ""))


def page_monitoring(ts_df: Optional[pd.DataFrame], aggregation: Optional[Dict[str, Any]]) -> None:
    st.title("Resource Monitoring — Historical Container Demand")
    render_scope_banner()

    if ts_df is None or ts_df.empty:
        st.warning("Aggregated time-series Parquet not found. Run `python -m scripts.aggregate_data`.")
        return

    max_hours = float(ts_df["relative_hour"].max())
    hour_range = st.slider(
        "Select Trace Window (Relative Hours)",
        min_value=0.0,
        max_value=max(0.5, max_hours),
        value=(0.0, max(0.5, max_hours)),
        step=0.5,
    )
    view_df = ts_df[(ts_df["relative_hour"] >= hour_range[0]) & (ts_df["relative_hour"] <= hour_range[1])].copy()
    if view_df.empty:
        st.warning("No intervals in selected range.")
        return

    rolling_win = st.selectbox("Trend Rolling Average Window", options=[1, 6, 12, 24], index=1, format_func=lambda w: f"{w * 5} min ({w} intervals)")
    view_df["cpu_trend"] = view_df["total_requested_cpu_cores"].rolling(rolling_win, min_periods=1).mean()
    view_df["mem_trend"] = view_df["total_requested_memory_gib"].rolling(rolling_win, min_periods=1).mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Peak Requested CPU", f"{view_df['total_requested_cpu_cores'].max():,.1f} cores")
    k2.metric("Peak Requested Memory", f"{view_df['total_requested_memory_gib'].max():,.1f} GiB")
    k3.metric("Mean Active Containers", f"{view_df['active_container_count'].mean():,.0f}")
    k4.metric("Mean CPU / Mem Limit Cov.", f"{view_df['cpu_limit_coverage'].mean()*100:.1f}% / {view_df['mem_limit_coverage'].mean()*100:.1f}%")

    # Chart 1: CPU Demand
    fig_cpu = go.Figure()
    fig_cpu.add_trace(
        go.Scatter(
            x=view_df["relative_hour"],
            y=view_df["total_requested_cpu_cores"],
            name="Requested CPU (cores)",
            mode="lines",
            line=dict(color="#2563EB", width=1.6),
        )
    )
    fig_cpu.add_trace(
        go.Scatter(
            x=view_df["relative_hour"],
            y=view_df["cpu_trend"],
            name=f"Rolling Trend ({rolling_win * 5}m)",
            mode="lines",
            line=dict(color="#0F172A", width=2.0, dash="dash"),
        )
    )
    fig_cpu.update_layout(
        title="Total Requested CPU Demand (CPU Cores)",
        xaxis_title="Relative Trace Time (Hours)",
        yaxis_title="Requested CPU (Cores)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_cpu, use_container_width=True)

    # Chart 2: Memory Demand
    fig_mem = go.Figure()
    fig_mem.add_trace(
        go.Scatter(
            x=view_df["relative_hour"],
            y=view_df["total_requested_memory_gib"],
            name="Requested Memory (GiB)",
            mode="lines",
            line=dict(color="#0D9488", width=1.6),
        )
    )
    fig_mem.add_trace(
        go.Scatter(
            x=view_df["relative_hour"],
            y=view_df["mem_trend"],
            name=f"Rolling Trend ({rolling_win * 5}m)",
            mode="lines",
            line=dict(color="#0F172A", width=2.0, dash="dash"),
        )
    )
    fig_mem.update_layout(
        title="Total Requested Memory Demand (GiB)",
        xaxis_title="Relative Trace Time (Hours)",
        yaxis_title="Requested Memory (GiB)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_mem, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        fig_act = go.Figure()
        fig_act.add_trace(
            go.Scatter(
                x=view_df["relative_hour"],
                y=view_df["active_container_count"],
                name="Active Containers",
                fill="tozeroy",
                line=dict(color="#4F46E5", width=1.5),
            )
        )
        fig_act.update_layout(
            title="Active Container Count",
            xaxis_title="Relative Trace Time (Hours)",
            yaxis_title="Active Containers",
            height=320,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_act, use_container_width=True)

    with c_right:
        fig_cov = go.Figure()
        fig_cov.add_trace(
            go.Scatter(
                x=view_df["relative_hour"],
                y=view_df["cpu_limit_coverage"] * 100.0,
                name="CPU Limit Coverage %",
                line=dict(color="#2563EB", width=1.8),
            )
        )
        fig_cov.add_trace(
            go.Scatter(
                x=view_df["relative_hour"],
                y=view_df["mem_limit_coverage"] * 100.0,
                name="Memory Limit Coverage %",
                line=dict(color="#D97706", width=1.8),
            )
        )
        fig_cov.update_layout(
            title="Resource-Limit Coverage (%)",
            xaxis_title="Relative Trace Time (Hours)",
            yaxis_title="Coverage (%)",
            yaxis_range=[0, 105],
            height=320,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_cov, use_container_width=True)


def page_forecasting(
    ts_df: Optional[pd.DataFrame],
    model_comparison: Optional[Dict[str, Any]],
    test_preds_df: Optional[pd.DataFrame],
) -> Optional[Dict[str, Any]]:
    st.title("Forecasting — +15 Min & +30 Min Workload Predictions")
    render_scope_banner()

    if ts_df is None or ts_df.empty:
        st.warning("Processed time-series not found. Run `aggregate_data.py` and train models first.")
        return None

    available_models = ["persistence"]
    if (MODELS_DIR / "baseline_ridge.pkl").exists():
        available_models.append("ridge")
    if (MODELS_DIR / "gru_model.pt").exists():
        available_models.append("gru")
    if (MODELS_DIR / "transformer_model.pt").exists():
        available_models.append("transformer")

    best_default = (model_comparison or {}).get("best_model")
    default_idx = available_models.index(best_default) if best_default in available_models else len(available_models) - 1

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.0, 1.4])
    with ctrl1:
        selected_model = st.selectbox("Forecasting Model", options=available_models, index=default_idx)
    with ctrl2:
        horizon_choice = st.radio("Primary Horizon", options=["15 minutes", "30 minutes", "Both"], horizontal=True, index=2)
    with ctrl3:
        min_idx = min(len(ts_df) - 1, 24)
        origin_idx = st.slider(
            "Forecast Origin Index (5-min interval)",
            min_value=min_idx,
            max_value=len(ts_df) - 1,
            value=len(ts_df) - 1,
        )

    forecast_res = run_forecast(
        timeseries_path=PROCESSED_DIR / TIMESERIES_FILENAME,
        model_name=selected_model,
        end_index=origin_idx,
    )
    st.session_state["latest_forecast_result"] = forecast_res

    curr = forecast_res["current"]
    fc = forecast_res["forecast"]
    thresh = forecast_res["thresholds"]

    # Peak-demand warnings
    if forecast_res["peak_warnings"]:
        for w in forecast_res["peak_warnings"]:
            st.error(w)
    else:
        st.success("No P90/P95 peak-demand threshold breach predicted within the next 30 minutes.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Current Requested CPU",
        f"{curr['requested_cpu_cores']:,.1f} cores",
    )
    if horizon_choice in ("15 minutes", "Both"):
        m2.metric(
            "CPU Forecast (+15 min)",
            f"{fc['cpu_15m_cores']:,.1f} cores",
            delta=f"{fc['cpu_15m_change_pct']:+.2f}%",
        )
    else:
        m2.metric(
            "CPU Forecast (+30 min)",
            f"{fc['cpu_30m_cores']:,.1f} cores",
            delta=f"{fc['cpu_30m_change_pct']:+.2f}%",
        )

    m3.metric(
        "Current Requested Memory",
        f"{curr['requested_memory_gib']:,.1f} GiB",
    )
    if horizon_choice in ("30 minutes", "Both"):
        m4.metric(
            "Memory Forecast (+30 min)" if horizon_choice == "30 minutes" else "CPU / Mem (+30 min)",
            f"{fc['mem_30m_gib']:,.1f} GiB" if horizon_choice == "30 minutes" else f"{fc['cpu_30m_cores']:,.1f}c / {fc['mem_30m_gib']:,.1f} GiB",
            delta=f"{fc['mem_30m_change_pct']:+.2f}% mem",
        )
    else:
        m4.metric(
            "Memory Forecast (+15 min)",
            f"{fc['mem_15m_gib']:,.1f} GiB",
            delta=f"{fc['mem_15m_change_pct']:+.2f}%",
        )

    # Interactive Context + Horizon Trajectory Plot
    ctx_start = max(0, origin_idx - 48)
    hist_slice = ts_df.iloc[ctx_start : origin_idx + 1]
    t0_hr = float(hist_slice["relative_hour"].iloc[-1])
    t15_hr = t0_hr + 0.25
    t30_hr = t0_hr + 0.50

    c_left, c_right = st.columns(2)
    with c_left:
        fig_fc_cpu = go.Figure()
        fig_fc_cpu.add_trace(
            go.Scatter(
                x=hist_slice["relative_hour"],
                y=hist_slice["total_requested_cpu_cores"],
                name="Historical CPU",
                line=dict(color="#2563EB", width=2),
            )
        )
        fc_x = [t0_hr]
        fc_y = [curr["requested_cpu_cores"]]
        if horizon_choice in ("15 minutes", "Both"):
            fc_x.append(t15_hr)
            fc_y.append(fc["cpu_15m_cores"])
        if horizon_choice in ("30 minutes", "Both"):
            fc_x.append(t30_hr)
            fc_y.append(fc["cpu_30m_cores"])
        fig_fc_cpu.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_y,
                name=f"Forecast ({selected_model.upper()})",
                mode="lines+markers",
                line=dict(color="#DC2626", width=2.5, dash="dot"),
                marker=dict(size=8),
            )
        )
        fig_fc_cpu.add_hline(y=thresh["p90_cpu"], line_dash="dash", line_color="#D97706", annotation_text="P90")
        fig_fc_cpu.add_hline(y=thresh["p95_cpu"], line_dash="dash", line_color="#DC2626", annotation_text="P95")
        fig_fc_cpu.update_layout(
            title="CPU Demand Trajectory & Short-Term Forecast",
            xaxis_title="Relative Trace Time (Hours)",
            yaxis_title="Requested CPU (Cores)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_fc_cpu, use_container_width=True)

    with c_right:
        fig_fc_mem = go.Figure()
        fig_fc_mem.add_trace(
            go.Scatter(
                x=hist_slice["relative_hour"],
                y=hist_slice["total_requested_memory_gib"],
                name="Historical Memory",
                line=dict(color="#0D9488", width=2),
            )
        )
        fm_x = [t0_hr]
        fm_y = [curr["requested_memory_gib"]]
        if horizon_choice in ("15 minutes", "Both"):
            fm_x.append(t15_hr)
            fm_y.append(fc["mem_15m_gib"])
        if horizon_choice in ("30 minutes", "Both"):
            fm_x.append(t30_hr)
            fm_y.append(fc["mem_30m_gib"])
        fig_fc_mem.add_trace(
            go.Scatter(
                x=fm_x,
                y=fm_y,
                name=f"Forecast ({selected_model.upper()})",
                mode="lines+markers",
                line=dict(color="#DC2626", width=2.5, dash="dot"),
                marker=dict(size=8),
            )
        )
        fig_fc_mem.add_hline(y=thresh["p90_mem"], line_dash="dash", line_color="#D97706", annotation_text="P90")
        fig_fc_mem.add_hline(y=thresh["p95_mem"], line_dash="dash", line_color="#DC2626", annotation_text="P95")
        fig_fc_mem.update_layout(
            title="Memory Demand Trajectory & Short-Term Forecast",
            xaxis_title="Relative Trace Time (Hours)",
            yaxis_title="Requested Memory (GiB)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_fc_mem, use_container_width=True)

    # Historical vs Predicted on Test Set + Model Comparison Table
    st.divider()
    st.subheader("Chronological Test Set Performance & Model Comparison")

    if model_comparison:
        st.caption(
            f"Best Performing Model: **{model_comparison.get('best_model', '').upper()}** "
            f"(Criterion: {model_comparison.get('selection_criterion', '')})"
        )
        st.dataframe(pd.DataFrame(model_comparison.get("models_ranked", [])), use_container_width=True, hide_index=True)

    if test_preds_df is not None and not test_preds_df.empty:
        col_key = "target_cpu_15m" if horizon_choice != "30 minutes" else "target_cpu_30m"
        pred_col = f"{selected_model}_{col_key}"
        actual_col = f"actual_{col_key}"
        if pred_col in test_preds_df.columns and actual_col in test_preds_df.columns:
            t_hours = (test_preds_df["timestamp_ms"] - ts_df["timestamp_ms"].iloc[0]) / 3_600_000.0
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Scatter(x=t_hours, y=test_preds_df[actual_col], name="Actual Test CPU", line=dict(color="#0F172A", width=2)))
            fig_cmp.add_trace(go.Scatter(x=t_hours, y=test_preds_df[pred_col], name=f"Predicted ({selected_model.upper()})", line=dict(color="#2563EB", width=1.8, dash="dash")))
            fig_cmp.update_layout(
                title=f"Held-Out Test Split: Actual vs Predicted ({col_key})",
                xaxis_title="Relative Trace Time (Hours)",
                yaxis_title="Requested CPU (Cores)",
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        st.info("Run `python -m scripts.evaluate` to populate held-out test set comparison charts.")

    return forecast_res


def page_ai_recommendations(ts_df: Optional[pd.DataFrame]) -> None:
    st.title("AI Recommendations — Gemini Operational Advisor")
    render_scope_banner()

    if ts_df is None or ts_df.empty:
        st.warning("Processed time-series not found. Run the data and modeling pipeline first.")
        return

    forecast_res = st.session_state.get("latest_forecast_result")
    if forecast_res is None:
        forecast_res = run_forecast(timeseries_path=PROCESSED_DIR / TIMESERIES_FILENAME)

    st.subheader("Aggregated Forecast Summary Sent to Advisor")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Model", str(forecast_res["model_used"]).upper())
    c2.metric("CPU +15m / +30m", f"{forecast_res['forecast']['cpu_15m_cores']:,.1f} / {forecast_res['forecast']['cpu_30m_cores']:,.1f} c")
    c3.metric("Mem +15m / +30m", f"{forecast_res['forecast']['mem_15m_gib']:,.1f} / {forecast_res['forecast']['mem_30m_gib']:,.1f} GiB")
    c4.metric(
        "CPU / Mem Limit Cov.",
        f"{forecast_res['current']['cpu_limit_coverage']*100:.1f}% / {forecast_res['current']['mem_limit_coverage']*100:.1f}%",
    )

    if st.button("Generate Operational Recommendations", type="primary"):
        with st.spinner("Generating operational analysis..."):
            st.session_state["ai_advice_result"] = get_operational_recommendations(forecast_res)

    advice = st.session_state.get("ai_advice_result")
    if advice is None:
        advice = get_operational_recommendations(forecast_res)
        st.session_state["ai_advice_result"] = advice

    if advice["source"] == "gemini_api":
        st.success(f"Generated via Google Gemini API ({advice.get('model')}) using aggregated metrics only.")
    else:
        st.warning(f"Running deterministic offline fallback advisor — {advice.get('fallback_reason')}")

    st.markdown(advice["advice_markdown"])

    with st.expander("Inspect Aggregated JSON Payload (Zero Raw Rows or IDs)"):
        st.json(advice["payload_sent"])


def main() -> None:
    inspection = load_json_if_exists(REPORTS_DIR / "dataset_inspection.json")
    validation = load_json_if_exists(REPORTS_DIR / "data_validation.json")
    processing = load_json_if_exists(REPORTS_DIR / "processing_summary.json")
    aggregation = load_json_if_exists(REPORTS_DIR / "aggregation_report.json")
    model_comparison = load_json_if_exists(REPORTS_DIR / "model_comparison.json")

    ts_df = load_timeseries_df(str(PROCESSED_DIR / TIMESERIES_FILENAME))
    test_preds_df = load_test_predictions_df(str(REPORTS_DIR / "test_predictions.parquet"))

    with st.sidebar:
        st.header("PowerCast")
        st.caption("Short-Term Data Center Workload Forecasting")
        page = st.radio(
            "Navigation",
            options=[
                "1. Overview",
                "2. Resource Monitoring",
                "3. Forecasting",
                "4. AI Recommendations",
            ],
        )
        st.divider()
        if model_comparison:
            st.write(f"**Best Model:** {model_comparison.get('best_model', 'N/A').upper()}")
        if aggregation:
            st.write(f"**Interval:** {aggregation.get('interval_minutes', 5)} min")
            st.write(f"**Buckets:** {aggregation.get('num_buckets', 0):,}")

    if page == "1. Overview":
        page_overview(inspection, validation, processing, aggregation, ts_df)
    elif page == "2. Resource Monitoring":
        page_monitoring(ts_df, aggregation)
    elif page == "3. Forecasting":
        page_forecasting(ts_df, model_comparison, test_preds_df)
    else:
        page_ai_recommendations(ts_df)


if __name__ == "__main__":
    main()
