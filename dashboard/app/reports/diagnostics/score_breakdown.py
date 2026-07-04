"""Score Breakdown section.

For every final score, shows contribution, weight, raw metric, and
normalized metric so users understand exactly how the composite
scores were computed.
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
    render_waterfall,
    render_radar,
    render_metric_card,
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


def build_score_breakdown(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the score breakdown section."""
    story.append(Paragraph("Score Breakdown", styles["section"]))
    story.append(Paragraph(
        "Decomposition of every composite score showing the raw metric value, "
        "expected range, status, and contribution to the final pipeline score.",
        styles["body"],
    ))
    story.append(Spacer(1, 10))

    mas_report = store.load("artifact_mas_scoring")
    per_agent = store.load("artifact_per_agent_scoring")

    if not isinstance(mas_report, dict):
        story.append(Paragraph(
            "No MAS scoring data available. Score breakdown requires artifact layer evaluation.",
            styles["body"],
        ))
        story.append(PageBreak())
        return

    headline = mas_report.get("headline", {})
    metrics = mas_report.get("metrics", {})
    aggregates = mas_report.get("aggregates", {})

    # ── Headline Scores with Metric Interpretation ────────────────────
    story.append(Paragraph("Headline Scores", styles["subsection"]))

    for key, entry in headline.items():
        if not isinstance(entry, dict):
            continue
        score = entry.get("score")
        flag = entry.get("flag", "")
        label = key.replace("mas_", "").replace("_", " ").title()
        expected, explanation = _METRIC_RANGES.get(key, (">0.50", entry.get("summary", "—")))
        status = thresholds.traffic_light(score) if score is not None and score <= 1.0 else "healthy"
        if flag in _FLAG_IS_PROBLEM:
            status = "critical" if flag == "critical" else "moderate"

        story.extend(render_metric_card(label, score, expected, status, explanation, styles))

    # ── Waterfall: Score Decomposition ────────────────────────────────
    waterfall_labels = []
    waterfall_values = []

    if "intra_agent_quality" in headline and "inter_agent_quality" in headline:
        intra = headline["intra_agent_quality"].get("score", 0) or 0
        inter = headline["inter_agent_quality"].get("score", 0) or 0
        combined = headline.get("mas_combined_score", {}).get("score", 0) or 0

        waterfall_labels = ["Intra-Agent", "Inter-Agent", "Combined"]
        waterfall_values = [intra, inter - intra, combined]

    # Also break down from detailed metrics
    if aggregates:
        agg_labels = []
        agg_values = []
        for key, entry in aggregates.items():
            if isinstance(entry, dict) and entry.get("score") is not None:
                label = key.replace("_", " ").title()
                agg_labels.append(label)
                agg_values.append(entry["score"])
        if agg_labels:
            waterfall_labels = agg_labels
            waterfall_values = agg_values

    if waterfall_labels and waterfall_values:
        story.append(Paragraph("Score Composition (Waterfall)", styles["subsection"]))
        img = render_waterfall(
            waterfall_labels, waterfall_values,
            title="Score Component Contributions",
        )
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

    # ── Detailed Metrics with Interpretation ──────────────────────────
    story.append(Paragraph("Detailed Metrics", styles["subsection"]))

    all_metric_entries = {}
    all_metric_entries.update(metrics)
    all_metric_entries.update(aggregates)

    radar_labels = []
    radar_values = []

    for key, entry in all_metric_entries.items():
        if not isinstance(entry, dict):
            continue
        score = entry.get("score")
        flag = entry.get("flag", "")
        label = key.replace("mas_", "").replace("_", " ").title()
        expected, explanation = _METRIC_RANGES.get(key, (">0.50", entry.get("summary", "—")))

        status = "healthy"
        if flag in _FLAG_IS_PROBLEM:
            status = "critical" if flag == "critical" else "moderate"
        elif flag == "good":
            status = "healthy"

        story.extend(render_metric_card(label, score, expected, status, explanation, styles))

        # Collect for radar chart (only 0-1 scores)
        if score is not None and 0 <= score <= 1.0:
            radar_labels.append(label[:20])
            radar_values.append(score)

    # ── Radar Chart ───────────────────────────────────────────────────
    if len(radar_labels) >= 3:
        story.append(Paragraph("Metric Profile (Radar)", styles["subsection"]))
        img = render_radar(radar_labels, radar_values, title="Metric Profile")
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

    # ── Per-Agent Score Decomposition ─────────────────────────────────
    if isinstance(per_agent, dict):
        agents_data = per_agent.get("agents", {})
        if agents_data:
            story.append(Paragraph("Per-Agent Score Decomposition", styles["subsection"]))

            agent_rows = []
            for agent_name, adata in agents_data.items():
                if not isinstance(adata, dict):
                    continue
                ars = adata.get("agent_reasoning_score", {})
                score = ars.get("score")
                flag = ars.get("flag", "")
                sn = short_name(agent_name)

                metric_details = []
                for mk, mv in adata.get("metrics", {}).items():
                    if isinstance(mv, dict) and mv.get("score") is not None:
                        metric_details.append(f"{mk.replace('_', ' ').title()}: {fmt(mv['score'], 3)}")

                agent_rows.append({
                    "Agent": sn,
                    "Score": fmt(score, 4),
                    "Flag": flag,
                    "Components": "; ".join(metric_details[:4]) if metric_details else "—",
                })

            if agent_rows:
                story.extend(render_df(agent_rows, styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
