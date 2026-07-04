"""Key Metrics & Score Breakdown section.

Merges the former score breakdown, global metrics, and diagnostic
interpretation sections into a single compact view: gauge row, radar
chart, and one consolidated metric table.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
    fmt,
    short_name,
    render_grid,
    render_df,
    render_gauge_row,
    render_radar,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_FLAG_IS_PROBLEM = {"critical", "warning"}

_METRIC_RANGES = {
    "mas_combined_score": (">0.70", "Weighted blend of intra and inter-agent quality"),
    "reasoning_quality_score": (">0.70", "PVI, InfoGain, groundedness, consistency composite"),
    "intra_agent_quality": (">0.60", "Mean per-agent reasoning quality"),
    "inter_agent_quality": (">0.60", "Inter-agent coherence, flow, echo chamber, global reasoning"),
    "inter_agent_coherence": (">0.80", "Cross-agent contradiction rate via FAISS+NLI"),
    "entailment_global_score": (">0.50", "NLI-based entailment chain score"),
    "global_reasoning": (">0.50", "Cross-agent entailment DAG score"),
    "global_pvi": (">1.00", "Pipeline-wide pointwise V-information"),
    "echo_chamber_score": (">0.50", "Absence of cross-agent output copying"),
    "information_flow": (">0.60", "How much each agent builds on prior work"),
    "overall_compliance_rate": (">0.80", "Format directive compliance across MAS"),
    "consistency": (">0.60", "Claim alignment with context facts"),
    "compliance": (">0.70", "Non-violation of system prompt directives"),
    "feasibility": (">0.60", "Tool outputs consistent with system constraints"),
    "conclusion_groundedness": (">0.70", "Final answer supported by prior reasoning"),
    "graph_coherence": (">0.50", "Entailment-DAG longest-path through reasoning"),
    "cognitive_depth": (">0.50", "Reasoning depth mapped from PVI"),
    "pvi_mean": (">1.00", "Mean per-agent PVI"),
    "infogain_mean": (">0.10", "Mean information gain per step"),
    "claim_diversity": (">0.40", "Semantic diversity within agent claims"),
}


def _status_from_flag(flag: str) -> str:
    if flag == "critical":
        return "critical"
    if flag in ("warning", "moderate"):
        return "moderate"
    return "healthy"


def build_key_metrics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the key metrics & score breakdown section."""
    story.append(Paragraph("Key Metrics & Score Breakdown", styles["section"]))
    story.append(Paragraph(
        "All metrics below are produced by MASEF evaluation layers. "
        "Each row shows the current value, expected range, status, and a short explanation.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    mas_report = store.load("artifact_mas_scoring")
    latency = store.load("performance_latency")
    cost = store.load("performance_cost_analysis")
    compliance = store.load("format_compliance")

    # ── Gauge row for headline scores ────────────────────────────────────
    gauge_data = []
    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        for key in ("mas_combined_score", "reasoning_quality_score", "intra_agent_quality"):
            entry = headline.get(key, {})
            if isinstance(entry, dict) and entry.get("score") is not None:
                label = key.replace("mas_", "").replace("_", " ").title()
                gauge_data.append((entry["score"], label[:18], 1.0))
    if gauge_data:
        story.extend(render_gauge_row(gauge_data[:3], styles))
        story.append(Spacer(1, 8))

    # ── Radar chart of headline components ───────────────────────────────
    radar_labels = []
    radar_values = []
    if isinstance(mas_report, dict):
        all_entries = {}
        all_entries.update(mas_report.get("headline", {}))
        all_entries.update(mas_report.get("metrics", {}))
        all_entries.update(mas_report.get("aggregates", {}))
        for key, entry in all_entries.items():
            if not isinstance(entry, dict):
                continue
            score = entry.get("score")
            if score is not None and 0 <= score <= 1.0:
                radar_labels.append(key.replace("mas_", "").replace("_", " ").title()[:20])
                radar_values.append(score)

    if len(radar_labels) >= 3:
        img = render_radar(radar_labels, radar_values, title="Metric Profile")
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

    # ── Consolidated metric table ────────────────────────────────────────
    story.append(Paragraph("Metric Detail", styles["subsection"]))
    rows = []

    if isinstance(mas_report, dict):
        all_entries = {}
        all_entries.update(mas_report.get("headline", {}))
        all_entries.update(mas_report.get("metrics", {}))
        all_entries.update(mas_report.get("aggregates", {}))
        for key, entry in all_entries.items():
            if not isinstance(entry, dict):
                continue
            score = entry.get("score")
            flag = entry.get("flag", "")
            label = key.replace("mas_", "").replace("_", " ").title()
            expected, explanation = _METRIC_RANGES.get(key, (">0.50", entry.get("summary", "—")))
            status = _status_from_flag(flag)
            rows.append({
                "Metric": label,
                "Value": fmt(score, 3) if score is not None else "—",
                "Expected": expected,
                "Status": status.upper(),
                "Explanation": explanation[:60],
            })

    # Performance metrics
    if isinstance(latency, dict):
        rows.append({
            "Metric": "E2E Latency",
            "Value": f"{fmt(latency.get('e2e_latency_ms'), 0)} ms",
            "Expected": "<30,000ms",
            "Status": "OK",
            "Explanation": "Total wall-clock execution time",
        })
        rows.append({
            "Metric": "Parallelism Ratio",
            "Value": fmt(latency.get("parallelism_ratio")),
            "Expected": ">1.0",
            "Status": "OK" if (latency.get("parallelism_ratio") or 0) >= 1.0 else "LOW",
            "Explanation": "Degree of concurrent agent execution",
        })
    if isinstance(cost, dict):
        total = cost.get("total_tokens", {})
        if total.get("total") is not None:
            rows.append({
                "Metric": "Total Tokens",
                "Value": fmt(total["total"]),
                "Expected": "—",
                "Status": "OK",
                "Explanation": "Sum of prompt + completion tokens",
            })

    # Compliance
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate")
        if rate is not None:
            rows.append({
                "Metric": "Format Compliance",
                "Value": f"{fmt(rate * 100, 1)}%",
                "Expected": ">80%",
                "Status": "OK" if rate >= 0.8 else "LOW",
                "Explanation": "Directive adherence rate",
            })

    if rows:
        story.extend(render_df(rows, styles))
    else:
        story.append(Paragraph("No metric data available.", styles["body"]))

    story.append(PageBreak())
