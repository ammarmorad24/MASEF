"""Global Metric Analysis section.

Reuses all existing MASEF metrics — no invented metrics. Presents a
holistic view of performance, artifact quality, and agent metrics in
a single section with supporting visualisations.

Supports both new-format (artifact_mas_scoring.json) and legacy
(roscoe.json) data sources.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_fig,
    render_gauge_row,
    render_radar,
    render_metric_card,
    CHART_ORANGE,
    CHART_BLUE,
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_metrics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> int:
    """Build global metric analysis. Returns count of metrics reported."""
    story.append(Paragraph("Global Metric Analysis", styles["section"]))
    story.append(Paragraph(
        "All metrics below are produced by MASEF evaluation layers. "
        "No additional scores are introduced.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    metrics_count = 0

    # ── Performance metrics ────────────────────────────────────────────
    latency = store.load("performance_latency")
    cost = store.load("performance_cost_analysis")
    throughput = store.load("performance_throughput")

    if any(isinstance(d, dict) for d in [latency, cost, throughput]):
        story.append(Paragraph("Performance Metrics", styles["subsection"]))

        # Gauge row for key performance metrics
        perf_gauges = []
        if isinstance(latency, dict) and latency.get("parallelism_ratio") is not None:
            perf_gauges.append((latency["parallelism_ratio"], "Parallelism", 10.0))
        if isinstance(throughput, dict) and throughput.get("tokens_per_second") is not None:
            perf_gauges.append((throughput["tokens_per_second"], "Tokens/sec", max(1000, throughput["tokens_per_second"] * 1.5)))
        if perf_gauges:
            story.extend(render_gauge_row(perf_gauges, styles))

        items = []
        if isinstance(latency, dict):
            items.append(("E2E Latency", f"{fmt(latency.get('e2e_latency_ms'), 0)} ms"))
            items.append(("Parallelism Ratio", fmt(latency.get("parallelism_ratio"))))
            items.append(("Critical Path", f"{fmt(latency.get('critical_path_ms'), 0)} ms"))
            metrics_count += 3
        if isinstance(cost, dict):
            total = cost.get("total_tokens", {})
            items.append(("Total Tokens", fmt(total.get("total"))))
            est = cost.get("estimated_cost_usd", {})
            if isinstance(est, dict) and est.get("total") is not None:
                items.append(("Estimated Cost", f"${fmt(est.get('total'), 4)}"))
                metrics_count += 1
            metrics_count += 1
        if isinstance(throughput, dict):
            items.append(("Requests/sec", fmt(throughput.get("requests_per_second"), 3)))
            items.append(("Tokens/sec", fmt(throughput.get("tokens_per_second"), 1)))
            metrics_count += 2
        if items:
            story.extend(render_grid(items, styles))

    # ── Artifact quality metrics (new format OR roscoe) ────────────────
    mas_report = store.load("artifact_mas_scoring")
    roscoe = store.load("roscoe")

    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        if headline:
            story.append(Paragraph("Artifact Quality Metrics", styles["subsection"]))

            # Gauge row for headline scores
            art_gauges = []
            for key, entry in headline.items():
                if isinstance(entry, dict) and entry.get("score") is not None:
                    score = entry["score"]
                    label = key.replace("mas_", "").replace("_", " ").title()
                    if 0 <= score <= 1.0:
                        art_gauges.append((score, label[:18], 1.0))
            if art_gauges:
                story.extend(render_gauge_row(art_gauges[:3], styles))

            items = []
            for key, entry in headline.items():
                if not isinstance(entry, dict):
                    continue
                label = key.replace("_", " ").replace("mas ", "").title()
                score = entry.get("score")
                flag = entry.get("flag", "")
                items.append((label, f"{fmt(score, 4)} ({flag})"))
                metrics_count += 1
            if items:
                story.extend(render_grid(items, styles))
    elif isinstance(roscoe, dict):
        scores = roscoe.get("scores", {})
        flags = roscoe.get("mas_scores_flags", {})
        if scores:
            story.append(Paragraph("Artifact Quality Metrics (ROSCOE)", styles["subsection"]))
            items = []
            for key, score in scores.items():
                if not isinstance(score, (int, float)):
                    continue
                label = key.replace("mas_", "").replace("_", " ").title()
                flag_key = key.replace("mas_", "")
                flag = flags.get(flag_key, "")
                items.append((label, f"{fmt(score, 4)} ({flag})"))
                metrics_count += 1
            if items:
                story.extend(render_grid(items, styles))

            # Radar chart of key ROSCOE scores
            radar_keys = [
                "mas_consistency", "mas_compliance", "mas_feasibility",
                "mas_graph_coherence", "mas_inter_agent_coherence",
                "mas_cognitive_depth",
            ]
            radar_labels = [k.replace("mas_", "").replace("_", " ").title() for k in radar_keys]
            radar_vals = [scores.get(k, 0) for k in radar_keys]

            if any(v > 0 for v in radar_vals):
                img = render_radar(radar_labels, radar_vals, title="ROSCOE Score Profile")
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

    # ── Agent-level metrics ────────────────────────────────────────────
    per_agent = store.load("artifact_per_agent_scoring")
    if isinstance(per_agent, dict):
        agents_data = per_agent.get("agents", {})
        if agents_data:
            story.append(Paragraph("Agent-Level Metrics", styles["subsection"]))
            items = []
            for agent_name, adata in agents_data.items():
                if not isinstance(adata, dict):
                    continue
                ars = adata.get("agent_reasoning_score", {})
                score = ars.get("score")
                sn = short_name(agent_name)
                items.append((sn, f"{fmt(score, 4)} ({ars.get('flag', '')})"))
                metrics_count += 1
            if items:
                story.extend(render_grid(items, styles))

    # ── Compliance ─────────────────────────────────────────────────────
    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate")
        if rate is not None:
            story.append(Paragraph("Format Compliance", styles["subsection"]))
            story.extend(render_grid([
                ("Compliance Rate", f"{fmt(rate * 100, 1)}%"),
                ("Directives Found", str(compliance.get("directives_found", 0))),
            ], styles))
            metrics_count += 2

    # ── Fact extraction ────────────────────────────────────────────────
    fact_table = store.load("fact_table")
    if isinstance(fact_table, dict):
        summary = fact_table.get("summary", {})
        total = summary.get("total_facts", len(fact_table.get("all_facts", [])))
        story.append(Paragraph("Fact Extraction", styles["subsection"]))
        story.extend(render_grid([
            ("Total Facts", str(total)),
            ("Agent Facts", str(summary.get("agent_facts_count", len(fact_table.get("agent_facts", []))))),
            ("Tool Facts", str(summary.get("tool_facts_count", len(fact_table.get("tool_facts", []))))),
        ], styles))
        metrics_count += 3

    if metrics_count == 0:
        story.append(Paragraph("No metrics data available.", styles["body"]))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return metrics_count
