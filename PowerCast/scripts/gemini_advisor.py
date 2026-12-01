"""Google Gemini operational advisor with strict factual grounding and offline fallback.

Requirements satisfied:
- Reads GEMINI_API_KEY exclusively from environment variables (never hardcoded).
- Sends ONLY aggregated forecast summaries & coverage metrics (never raw rows or IDs).
- Explicitly forbids Gemini from claiming electrical power (kW), actual CPU utilization,
  GPU utilization, or cooling measurements.
- Provides a complete deterministic operational fallback if Gemini is unavailable.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from scripts.config import DATASET_SCOPE_NOTE

SYSTEM_INSTRUCTION = (
    "You are PowerCast's Cloud Capacity & Container Workload Operations Advisor. "
    "You analyze short-term forecasts (+15 min and +30 min) derived strictly from "
    "container resource requests (requested CPU in cores and requested memory in GiB), "
    "active container counts, container churn, and resource limit coverage.\n\n"
    "STRICT FACTUAL BOUNDARIES (NON-NEGOTIABLE):\n"
    "1. NEVER claim, estimate, or invent electrical power consumption (kW/MW/kWh), "
    "actual CPU utilization %, GPU utilization %, or data-center cooling/thermal metrics. "
    "Those measurements do not exist in this dataset.\n"
    "2. Base every statement strictly on the aggregated metrics provided in the prompt.\n"
    "3. Structure your response cleanly with these 4 sections:\n"
    "   - Forecast Trend Explanation\n"
    "   - Peak & Spike Risk Assessment\n"
    "   - Resource Allocation & Limit Coverage Review\n"
    "   - Non-Critical Workload Scheduling & Operational Actions"
)


def build_aggregated_payload(forecast_result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip any non-aggregated fields and return purely summary telemetry."""
    return {
        "model_used": forecast_result.get("model_used"),
        "interval_minutes": forecast_result.get("interval_minutes", 5),
        "current_aggregated_state": forecast_result.get("current", {}),
        "short_term_forecast": forecast_result.get("forecast", {}),
        "historical_thresholds": forecast_result.get("thresholds", {}),
        "triggered_peak_warnings": forecast_result.get("peak_warnings", []),
        "dataset_scope": DATASET_SCOPE_NOTE,
    }


def generate_deterministic_fallback(
    summary_payload: Dict[str, Any],
    reason: str = "Offline deterministic rule engine",
) -> Dict[str, Any]:
    """Produce structured operational recommendations without calling external APIs."""
    curr = summary_payload["current_aggregated_state"]
    fc = summary_payload["short_term_forecast"]
    thresh = summary_payload["historical_thresholds"]

    curr_cpu = float(curr.get("requested_cpu_cores", 0.0))
    curr_mem = float(curr.get("requested_memory_gib", 0.0))
    cpu_15 = float(fc.get("cpu_15m_cores", curr_cpu))
    cpu_30 = float(fc.get("cpu_30m_cores", curr_cpu))
    mem_15 = float(fc.get("mem_15m_gib", curr_mem))
    mem_30 = float(fc.get("mem_30m_gib", curr_mem))

    cpu_chg_30 = float(fc.get("cpu_30m_change_pct", 0.0))
    mem_chg_30 = float(fc.get("mem_30m_change_pct", 0.0))
    cpu_cov = float(curr.get("cpu_limit_coverage", 0.0)) * 100.0
    mem_cov = float(curr.get("mem_limit_coverage", 0.0)) * 100.0
    net_churn = int(curr.get("new_container_count", 0)) - int(curr.get("deleted_container_count", 0))

    p90_cpu = float(thresh.get("p90_cpu", curr_cpu * 1.2))
    p95_cpu = float(thresh.get("p95_cpu", curr_cpu * 1.35))
    p90_mem = float(thresh.get("p90_mem", curr_mem * 1.2))

    peak_cpu = max(cpu_15, cpu_30)
    peak_mem = max(mem_15, mem_30)

    trend_dir = "upward" if (cpu_chg_30 > 2.0 or mem_chg_30 > 2.0) else ("downward" if (cpu_chg_30 < -2.0 and mem_chg_30 < -2.0) else "steady")

    lines = [
        "### 1. Forecast Trend Explanation",
        (
            f"Over the next 30 minutes, total requested resources show a **{trend_dir}** trajectory "
            f"based on {summary_payload.get('model_used', 'the active')} model. "
            f"Requested CPU moves from **{curr_cpu:,.1f} cores** to **{cpu_15:,.1f} cores (+15 min)** "
            f"and **{cpu_30:,.1f} cores (+30 min)** ({cpu_chg_30:+.1f}%). "
            f"Requested memory moves from **{curr_mem:,.1f} GiB** to **{mem_15:,.1f} GiB (+15 min)** "
            f"and **{mem_30:,.1f} GiB (+30 min)** ({mem_chg_30:+.1f}%). "
            f"Current net container churn is **{net_churn:+d} containers** in the latest interval."
        ),
        "",
        "### 2. Peak & Spike Risk Assessment",
    ]

    if peak_cpu >= p95_cpu:
        lines.append(
            f"- **High Spike Risk (CPU):** Forecasted CPU ({peak_cpu:,.1f} cores) crosses the historical "
            f"P95 threshold ({p95_cpu:,.1f} cores). Pre-stage cluster headroom and pause non-urgent scale-outs."
        )
    elif peak_cpu >= p90_cpu:
        lines.append(
            f"- **Elevated Demand (CPU):** Forecasted CPU ({peak_cpu:,.1f} cores) exceeds the P90 level "
            f"({p90_cpu:,.1f} cores). Monitor admission queues closely over the next 30 minutes."
        )
    else:
        lines.append(
            f"- **Nominal CPU Envelope:** Forecasted CPU ({peak_cpu:,.1f} cores) remains below the P90 "
            f"threshold ({p90_cpu:,.1f} cores)."
        )

    if peak_mem >= p90_mem:
        lines.append(
            f"- **Elevated Memory Request:** Forecasted memory ({peak_mem:,.1f} GiB) exceeds P90 "
            f"({p90_mem:,.1f} GiB). Verify node memory reservation buffers."
        )
    else:
        lines.append(
            f"- **Nominal Memory Envelope:** Forecasted memory ({peak_mem:,.1f} GiB) remains below P90 ({p90_mem:,.1f} GiB)."
        )

    lines.extend(
        [
            "",
            "### 3. Resource Allocation & Limit Coverage Review",
            (
                f"- Current resource-limit coverage stands at **{cpu_cov:.1f}% for CPU limits** and "
                f"**{mem_cov:.1f}% for memory limits**. "
                + (
                    "Because a meaningful share of active containers lack explicit CPU/memory limits, "
                    "review LimitRange defaults and audit power-of-two request over-provisioning."
                    if (cpu_cov < 90.0 or mem_cov < 90.0)
                    else "Limit coverage is high (>90%); focus on auditing power-of-two request rounding slack."
                )
            ),
            "",
            "### 4. Non-Critical Workload Scheduling & Operational Actions",
            (
                "- **Defer Batch / Low-Priority Jobs:** "
                + (
                    "Defer non-critical batch, compaction, and CI jobs beyond the +30 minute window while requested demand exceeds P90."
                    if (peak_cpu >= p90_cpu or peak_mem >= p90_mem or cpu_chg_30 > 8.0)
                    else "Current headroom allows scheduling deferred maintenance or batch workloads safely within the next 30 minutes."
                )
            ),
            "- **Scope Reminder:** All insights reflect *requested* CPU cores and *requested* memory GiB only (not measured kW power or actual hardware utilization).",
        ]
    )

    return {
        "source": "deterministic_fallback",
        "fallback_reason": reason,
        "advice_markdown": "\n".join(lines),
        "payload_sent": summary_payload,
    }


def get_operational_recommendations(forecast_result: Dict[str, Any]) -> Dict[str, Any]:
    """Call Gemini API using aggregated forecast metrics, with safe deterministic fallback."""
    summary_payload = build_aggregated_payload(forecast_result)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    if not api_key:
        return generate_deterministic_fallback(
            summary_payload,
            reason="GEMINI_API_KEY environment variable is not set.",
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prompt = (
            "Analyze the following aggregated short-term container workload forecast JSON and provide "
            "clear, actionable operational recommendations strictly grounded in these figures:\n\n"
            f"```json\n{json.dumps(summary_payload, indent=2)}\n```"
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            return generate_deterministic_fallback(summary_payload, reason="Gemini returned an empty response.")

        return {
            "source": "gemini_api",
            "model": model_name,
            "advice_markdown": text,
            "payload_sent": summary_payload,
        }
    except Exception as exc:
        return generate_deterministic_fallback(
            summary_payload,
            reason=f"Gemini API unavailable ({type(exc).__name__}: {exc})",
        )
