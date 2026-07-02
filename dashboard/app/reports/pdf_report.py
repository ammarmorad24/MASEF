"""Build a branded PDF report with all dashboard visualizations.

Uses reportlab for PDF assembly and kaleido (via plotly.io.to_image) to
render Plotly figures as static PNG images embedded in the document.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime

import plotly.graph_objects as go
import plotly.io as pio

log = logging.getLogger(__name__)

from reportlab.lib import colors as rl_colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)

from app.results.store import ResultStore

# ── MASEF colour palette (hex → reportlab) ────────────────────────────

_BG_BASE = rl_colors.HexColor("#0A0E13")
_BG_SURFACE = rl_colors.HexColor("#12171F")
_BG_RAISED = rl_colors.HexColor("#1A2129")
_ORANGE = rl_colors.HexColor("#F2924A")
_BLUE = rl_colors.HexColor("#5B8DEF")
_GREEN = rl_colors.HexColor("#4FBF8B")
_RED = rl_colors.HexColor("#E5484D")
_AMBER = rl_colors.HexColor("#D9A441")
_TEXT_PRIMARY = rl_colors.HexColor("#E4E7EB")
_TEXT_MUTED = rl_colors.HexColor("#8A94A3")
_GRID_LINE = rl_colors.HexColor("#232C37")

CHART_ORANGE = "#F2924A"
CHART_BLUE = "#5B8DEF"
CHART_GREEN = "#4FBF8B"
CHART_RED = "#E5484D"
CHART_AMBER = "#D9A441"

PAGE_W, PAGE_H = letter
CONTENT_W = PAGE_W - 2 * inch  # 6.5 inch usable width


# ── Styles ─────────────────────────────────────────────────────────────

def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=28, leading=34,
            textColor=_TEXT_PRIMARY, alignment=TA_CENTER,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=base["Normal"],
            fontName="Helvetica", fontSize=13, leading=18,
            textColor=_TEXT_MUTED, alignment=TA_CENTER,
        ),
        "section": ParagraphStyle(
            "section", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=16, leading=22,
            textColor=_ORANGE, spaceBefore=18, spaceAfter=8,
        ),
        "subsection": ParagraphStyle(
            "subsection", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=12, leading=16,
            textColor=_TEXT_PRIMARY, spaceBefore=12, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"],
            fontName="Helvetica", fontSize=10, leading=14,
            textColor=_TEXT_MUTED,
        ),
        "mono": ParagraphStyle(
            "mono", parent=base["Normal"],
            fontName="Courier", fontSize=9, leading=12,
            textColor=_TEXT_PRIMARY,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"],
            fontName="Helvetica", fontSize=9, leading=12,
            textColor=_TEXT_PRIMARY,
        ),
        "cell_header": ParagraphStyle(
            "cell_header", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=9, leading=12,
            textColor=_ORANGE,
        ),
    }


# ── Helpers ────────────────────────────────────────────────────────────

def _fmt(value, decimals: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _render_fig(fig: go.Figure, target_width_pt: float = CONTENT_W) -> Image | None:
    """Convert a Plotly figure to a reportlab Image."""
    fig.update_layout(
        paper_bgcolor="#0A0E13",
        plot_bgcolor="#12171F",
        font=dict(family="Arial", color="#E4E7EB", size=12),
        xaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
        yaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
    )
    h = fig.layout.height or 400
    w = 1000
    try:
        png = pio.to_image(fig, format="png", scale=2, width=w, height=h)
    except Exception as exc:
        log.warning("Failed to render Plotly figure: %s", exc)
        return None
    ratio = h / w
    img_h = target_width_pt * ratio
    return Image(io.BytesIO(png), width=target_width_pt, height=img_h)


def _render_grid(items: list[tuple], styles: dict) -> list:
    """Convert metric-grid items to reportlab flowables.

    Each item is (label, value, accent, subtitle, tooltip).
    Returns a list of flowables (a single Table).
    """
    if not items:
        return []
    data = []
    for label, value, *rest in items:
        data.append([
            Paragraph(str(label), styles["cell_header"]),
            Paragraph(str(value), styles["cell"]),
        ])
    t = Table(data, colWidths=[CONTENT_W * 0.45, CONTENT_W * 0.55])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), _BG_SURFACE),
        ("TEXTCOLOR", (0, 0), (-1, -1), _TEXT_PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.5, _GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [t, Spacer(1, 8)]


def _render_df(rows: list[dict], styles: dict, max_rows: int = 100) -> list:
    """Convert a list of dicts to a reportlab Table."""
    if not rows:
        return []
    truncated = rows[:max_rows]
    headers = list(truncated[0].keys())
    n_cols = len(headers)
    col_w = CONTENT_W / n_cols

    data = [[Paragraph(str(h), styles["cell_header"]) for h in headers]]
    for row in truncated:
        data.append([Paragraph(str(row.get(h, "")), styles["cell"]) for h in headers])

    t = Table(data, colWidths=[col_w] * n_cols)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), _BG_RAISED),
        ("BACKGROUND", (0, 1), (-1, -1), _BG_SURFACE),
        ("TEXTCOLOR", (0, 0), (-1, -1), _TEXT_PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.5, _GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style_cmds))

    flowables = [t]
    if len(rows) > max_rows:
        flowables.append(Paragraph(f"... {len(rows) - max_rows} more rows truncated", styles["body"]))
    flowables.append(Spacer(1, 8))
    return flowables


def _detect_drift(series: list[float], window: int = 5, threshold: float = 2.0, min_change: float = 0.08) -> list[dict]:
    if len(series) < window + 1:
        return []
    drifts = []
    for i in range(window, len(series)):
        win = series[i - window : i]
        mean = sum(win) / len(win)
        std = (sum((x - mean) ** 2 for x in win) / len(win)) ** 0.5
        abs_change = abs(series[i] - mean)
        if abs_change < min_change:
            continue
        if std < 1e-9:
            drifts.append({"index": i, "value": series[i], "z_score": 99.0})
            continue
        z = (series[i] - mean) / std
        if abs(z) >= threshold:
            drifts.append({"index": i, "value": series[i], "z_score": z})
    return drifts


# ── Cover page ─────────────────────────────────────────────────────────

def _cover_page(story: list, store: ResultStore, styles: dict) -> None:
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("MASEF", styles["cover_title"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Evaluation Report", styles["cover_sub"]))
    story.append(Spacer(1, 0.5 * inch))

    manifest = store.manifest()
    if manifest:
        example = manifest.get("example_name", "—")
        layers = ", ".join(manifest.get("layers", [])) or "—"
        updated = (manifest.get("updated_at") or "—")[:19]
        story.append(Paragraph(f"Example: {example}", styles["body"]))
        story.append(Paragraph(f"Layers: {layers}", styles["body"]))
        story.append(Paragraph(f"Generated: {updated}", styles["body"]))

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(f"Report created: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["body"]))
    story.append(PageBreak())


# ── Section: Overview ──────────────────────────────────────────────────

def _section_overview(story: list, store: ResultStore, styles: dict) -> None:
    story.append(Paragraph("Overview", styles["section"]))

    manifest = store.manifest()
    if manifest:
        items = [
            ("Example", manifest.get("example_name", "—")),
            ("Layers", ", ".join(manifest.get("layers", [])) or "—"),
            ("Updated", (manifest.get("updated_at") or "—")[:19]),
        ]
        data = [[Paragraph(k, styles["cell_header"]), Paragraph(str(v), styles["cell"])] for k, v in items]
        t = Table(data, colWidths=[CONTENT_W * 0.3, CONTENT_W * 0.7])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), _BG_SURFACE),
            ("GRID", (0, 0), (-1, -1), 0.5, _GRID_LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 12))

    files = store.available()
    if files:
        from app.results.schemas import result_label
        story.append(Paragraph("Available results", styles["subsection"]))
        rows = [{"file": f, "label": result_label(f)} for f in files]
        story.extend(_render_df(rows, styles))

    story.append(Spacer(1, 12))


# ── Section: Performance ───────────────────────────────────────────────

def _section_performance(story: list, store: ResultStore, styles: dict) -> None:
    latency = store.load("performance_latency")
    cost = store.load("performance_cost_analysis")
    throughput = store.load("performance_throughput")
    resource = store.load("performance_resource_utilization")

    if not any(isinstance(d, dict) for d in [latency, cost, throughput, resource]):
        return

    story.append(Paragraph("Performance", styles["section"]))

    # Latency
    if isinstance(latency, dict):
        story.append(Paragraph("Latency overview", styles["subsection"]))
        story.extend(_render_grid([
            ("E2E Latency", f"{_fmt(latency.get('e2e_latency_ms'), 0)} ms"),
            ("Parallelism Ratio", _fmt(latency.get("parallelism_ratio"))),
            ("Critical Path", f"{_fmt(latency.get('critical_path_ms'), 0)} ms"),
        ], styles))

        per_agent = latency.get("per_agent_latency", {})
        if per_agent:
            story.append(Paragraph("Per-agent latency", styles["subsection"]))
            agents = list(per_agent.keys())
            avg_ms = [per_agent[a].get("avg_ms", 0) for a in agents]
            short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
            fig = go.Figure(go.Bar(
                y=short_names, x=avg_ms, orientation="h",
                marker_color=CHART_ORANGE,
                text=[f"{v:,.0f} ms" for v in avg_ms],
                textposition="auto", textfont=dict(color="#EDEFF2", size=11),
            ))
            fig.update_layout(height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"))
            img = _render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

        crit = latency.get("critical_path", [])
        if crit:
            flow = " → ".join(a.replace("_agent", "").replace("_", " ").title() for a in crit)
            story.append(Paragraph(f"Critical path: {flow}", styles["mono"]))
            story.append(Spacer(1, 8))

        per_tool = latency.get("per_tool_latency", {})
        if per_tool:
            story.append(Paragraph("Per-tool latency", styles["subsection"]))
            rows = [{"tool": t, "avg_ms": f"{d.get('avg_ms', 0):.1f}", "total_ms": f"{d.get('total_ms', 0):.1f}"} for t, d in per_tool.items()]
            story.extend(_render_df(rows, styles))

    # Cost
    if isinstance(cost, dict):
        story.append(Paragraph("Token consumption", styles["subsection"]))
        total = cost.get("total_tokens", {})
        story.extend(_render_grid([
            ("Total Tokens", _fmt(total.get("total"))),
            ("Prompt", _fmt(total.get("prompt"))),
            ("Completion", _fmt(total.get("completion"))),
            ("Reasoning", _fmt(total.get("reasoning"))),
        ], styles))

        per_agent = cost.get("per_agent_tokens", {})
        if per_agent:
            story.append(Paragraph("Per-agent token distribution", styles["subsection"]))
            agents = list(per_agent.keys())
            short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
            prompt_vals = [per_agent[a].get("prompt", 0) for a in agents]
            comp_vals = [per_agent[a].get("completion", 0) for a in agents]
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Prompt", y=short_names, x=prompt_vals, orientation="h", marker_color=CHART_BLUE))
            fig.add_trace(go.Bar(name="Completion", y=short_names, x=comp_vals, orientation="h", marker_color=CHART_GREEN))
            fig.update_layout(barmode="stack", height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.08))
            img = _render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

    # Throughput
    if isinstance(throughput, dict):
        story.append(Paragraph("Throughput", styles["subsection"]))
        story.extend(_render_grid([
            ("Requests/sec", _fmt(throughput.get("requests_per_second"), 3)),
            ("Tokens/sec", _fmt(throughput.get("tokens_per_second"), 1)),
            ("Total Requests", _fmt(throughput.get("total_requests"))),
            ("Duration", f"{_fmt(throughput.get('total_duration_s'), 1)} s"),
        ], styles))

        concurrent = throughput.get("concurrent_capacity", {})
        if concurrent:
            story.extend(_render_grid([
                ("Max Concurrent", str(concurrent.get("max_concurrent_agents", "—"))),
                ("Avg Concurrent", _fmt(concurrent.get("avg_concurrent_agents"))),
                ("Parallel Ratio", _fmt(concurrent.get("parallel_execution_ratio"))),
            ], styles))

    # Resource utilization
    if isinstance(resource, dict):
        per_agent = resource.get("per_agent", {})
        if per_agent:
            story.append(Paragraph("Resource utilization per agent", styles["subsection"]))
            rows = [{
                "agent": a.replace("_agent", "").replace("_", " ").title(),
                "intensity": str(d.get("token_intensity", "—")),
                "llm_calls": str(d.get("llm_calls", 0)),
                "tokens": f"{d.get('tokens_total', 0):,}",
                "avg/call": f"{d.get('avg_tokens_per_call', 0):,.0f}",
            } for a, d in per_agent.items()]
            story.extend(_render_df(rows, styles))

    story.append(Spacer(1, 12))


# ── Section: Artifact ──────────────────────────────────────────────────

def _section_artifact(story: list, store: ResultStore, styles: dict) -> None:
    artifact_scores = store.load("artifact_scores")
    per_agent_report = store.load("artifact_per_agent_scoring")
    mas_report = store.load("artifact_mas_scoring")
    fact_table = store.load("fact_table")
    compliance = store.load("format_compliance")

    roscoe = store.load("roscoe") if not artifact_scores else None
    if isinstance(roscoe, dict) and not isinstance(artifact_scores, dict):
        _section_artifact_legacy(story, store, roscoe, styles)
        return

    has_data = any(isinstance(d, dict) for d in [artifact_scores, per_agent_report, mas_report, fact_table, compliance])
    if not has_data:
        return

    story.append(Paragraph("Artifact Analysis", styles["section"]))

    _FLAG_ACCENT = {"excellent": "green", "good": "green", "moderate": "orange", "warning": "amber", "critical": "red", "n/a": "blue"}

    # 1. MAS Headline
    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        if headline:
            story.append(Paragraph("MAS reasoning quality", styles["subsection"]))
            items = []
            for key, entry in headline.items():
                if not isinstance(entry, dict):
                    continue
                label = key.replace("_", " ").replace("mas ", "").title()
                items.append((label, f"{_fmt(entry.get('score'), 4)} ({entry.get('flag', '')})"))
            story.extend(_render_grid(items, styles))

        mas_metrics = mas_report.get("metrics", {})
        if mas_metrics:
            story.append(Paragraph("Inter-agent metrics", styles["subsection"]))
            items = []
            for key, entry in mas_metrics.items():
                if not isinstance(entry, dict):
                    continue
                label = key.replace("_", " ").title()
                items.append((label, f"{_fmt(entry.get('score'), 4)} ({entry.get('flag', '')})"))
            story.extend(_render_grid(items, styles))

        aggregates = mas_report.get("aggregates", {})
        if aggregates:
            story.append(Paragraph("Aggregate scores", styles["subsection"]))
            items = []
            for key, entry in aggregates.items():
                if not isinstance(entry, dict):
                    continue
                label = key.replace("_", " ").title()
                items.append((label, f"{_fmt(entry.get('score'), 4)} ({entry.get('flag', '')})"))
            story.extend(_render_grid(items, styles))

    elif isinstance(artifact_scores, dict):
        scores = artifact_scores.get("scores", {})
        if scores:
            story.append(Paragraph("Artifact evaluation scores", styles["subsection"]))
            items = []
            for key, val in scores.items():
                if val is None:
                    continue
                label = key.replace("mas_", "").replace("_", " ").title()
                items.append((label, _fmt(val, 4)))
            story.extend(_render_grid(items[:12], styles))

    # 2. Per-agent reasoning
    if isinstance(per_agent_report, dict):
        agents_data = per_agent_report.get("agents", {})
        if agents_data:
            story.append(Paragraph("Per-agent reasoning scores", styles["subsection"]))
            agent_names = list(agents_data.keys())
            short_names = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agent_names]
            headline_scores = []
            for a in agent_names:
                ars = agents_data[a].get("agent_reasoning_score", {})
                headline_scores.append(ars.get("score", 0) or 0)

            fig = go.Figure(go.Bar(
                x=short_names, y=headline_scores, marker_color=CHART_ORANGE,
                text=[_fmt(s, 3) for s in headline_scores], textposition="auto",
                textfont=dict(color="#EDEFF2", size=11),
            ))
            fig.update_layout(height=280, xaxis_title="Agent", yaxis_title="Reasoning Score", yaxis=dict(range=[0, 1.05]))
            img = _render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

            # Grouped breakdown
            all_metric_keys: list[str] = []
            for adata in agents_data.values():
                for mk in adata.get("metrics", {}).keys():
                    if mk not in all_metric_keys:
                        all_metric_keys.append(mk)

            if all_metric_keys:
                story.append(Paragraph("Per-agent metric breakdown", styles["subsection"]))
                chart_colors = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_RED]
                fig_b = go.Figure()
                for idx, agent_name in enumerate(agent_names):
                    metrics = agents_data[agent_name].get("metrics", {})
                    vals = [metrics.get(mk, {}).get("score", 0) or 0 for mk in all_metric_keys]
                    short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    fig_b.add_trace(go.Bar(name=short, x=[mk.replace("_", " ").title() for mk in all_metric_keys], y=vals, marker_color=chart_colors[idx % len(chart_colors)]))
                fig_b.update_layout(barmode="group", height=380, xaxis=dict(tickangle=-45, tickfont=dict(size=10)))
                img = _render_fig(fig_b)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

            # Per-agent detail table
            for agent_name, adata in agents_data.items():
                short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                ars = adata.get("agent_reasoning_score", {})
                story.append(Paragraph(f"{short} — {_fmt(ars.get('score'), 3)} ({ars.get('flag', '')})", styles["subsection"]))
                metrics = adata.get("metrics", {})
                items = []
                for mk, mv in metrics.items():
                    if not isinstance(mv, dict):
                        continue
                    label = mk.replace("_", " ").title()
                    items.append((label, f"{_fmt(mv.get('score'), 4)} ({mv.get('flag', '')})"))
                if items:
                    story.extend(_render_grid(items, styles))

    # 3. Reasoning graphs
    if isinstance(artifact_scores, dict):
        mas_detail = artifact_scores.get("mas_detail", {})
        per_agent_weighted = mas_detail.get("per_agent_weighted", {})
        agents_with_graph = {a: d for a, d in per_agent_weighted.items() if isinstance(d.get("graph_detail"), dict)}
        if agents_with_graph:
            story.append(Paragraph("Entailment reasoning graphs", styles["subsection"]))
            agent_names_g = list(agents_with_graph.keys())
            short_names_g = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agent_names_g]
            nodes = [agents_with_graph[a]["graph_detail"].get("num_nodes", 0) for a in agent_names_g]
            edges = [agents_with_graph[a]["graph_detail"].get("num_edges", 0) for a in agent_names_g]
            chains = [agents_with_graph[a]["graph_detail"].get("chain_length", 0) for a in agent_names_g]

            fig_g = go.Figure()
            fig_g.add_trace(go.Bar(name="Nodes", x=short_names_g, y=nodes, marker_color=CHART_BLUE))
            fig_g.add_trace(go.Bar(name="Edges", x=short_names_g, y=edges, marker_color=CHART_ORANGE))
            fig_g.add_trace(go.Bar(name="Chain Length", x=short_names_g, y=chains, marker_color=CHART_GREEN))
            fig_g.update_layout(barmode="group", height=280, yaxis_title="Count")
            img = _render_fig(fig_g)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

        # 4. Contradiction heatmap
        inter_agent = mas_detail.get("inter_agent", {})
        pair_matrix = inter_agent.get("agent_pair_matrix", {})
        if pair_matrix:
            story.append(Paragraph("Inter-agent contradiction analysis", styles["subsection"]))
            story.extend(_render_grid([
                ("Coherence Score", _fmt(inter_agent.get("score"), 4)),
                ("Pairs Checked", str(inter_agent.get("pairs_checked", 0))),
                ("Contradictions", str(inter_agent.get("contradictions", 0))),
            ], styles))

            agents_in_matrix = set()
            for pair_key in pair_matrix.keys():
                parts = pair_key.split("|")
                if len(parts) == 2:
                    agents_in_matrix.update(parts)
            agents_list = sorted(agents_in_matrix)
            short_matrix_names = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agents_list]
            n = len(agents_list)

            if n > 1:
                rate_grid = [[0.0] * n for _ in range(n)]
                for pair_key, pair_data in pair_matrix.items():
                    parts = pair_key.split("|")
                    if len(parts) != 2 or not isinstance(pair_data, dict):
                        continue
                    i = agents_list.index(parts[0]) if parts[0] in agents_list else -1
                    j = agents_list.index(parts[1]) if parts[1] in agents_list else -1
                    if i >= 0 and j >= 0:
                        rate = pair_data.get("rate", 0) or 0
                        rate_grid[i][j] = rate
                        rate_grid[j][i] = rate

                fig_heat = go.Figure(go.Heatmap(
                    z=rate_grid, x=short_matrix_names, y=short_matrix_names,
                    colorscale=[[0, "#12171F"], [0.15, "#1A2129"], [0.4, CHART_AMBER], [1.0, CHART_RED]],
                    showscale=True,
                    colorbar=dict(title=dict(text="Rate", font=dict(size=11))),
                ))
                fig_heat.update_layout(height=350, xaxis=dict(tickfont=dict(size=11)), yaxis=dict(tickfont=dict(size=11), autorange="reversed"))
                img = _render_fig(fig_heat)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

            faiss = inter_agent.get("faiss_stats", {})
            if faiss:
                story.extend(_render_grid([
                    ("Total Facts", str(faiss.get("total_facts", 0))),
                    ("Candidate Pairs", str(faiss.get("total_candidate_pairs", 0))),
                    ("Cross-Agent Pairs", str(faiss.get("cross_agent_pairs", 0))),
                    ("NLI Reduction", f"{_fmt(faiss.get('nli_reduction_pct'), 1)}%"),
                ], styles))

        # 5. Cognitive metrics
        cognitive = mas_detail.get("cognitive", {})
        if cognitive:
            story.append(Paragraph("Cognitive metrics — PVI and InfoGain", styles["subsection"]))

            global_pvi = cognitive.get("global_pipeline_pvi", {})
            global_pvi_scores = global_pvi.get("pvi_scores", []) if isinstance(global_pvi, dict) else []
            if isinstance(global_pvi_scores, list) and len(global_pvi_scores) > 2:
                drifts = _detect_drift(global_pvi_scores, min_change=0.15)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(len(global_pvi_scores))), y=global_pvi_scores,
                    mode="lines", name="Global Pipeline PVI", line=dict(color=CHART_GREEN, width=1.5),
                ))
                if drifts:
                    fig.add_trace(go.Scatter(
                        x=[d["index"] for d in drifts], y=[d["value"] for d in drifts],
                        mode="markers", name="Drift", marker=dict(color=CHART_RED, size=8, symbol="x"),
                    ))
                fig.update_layout(
                    title=dict(text=f"Global Pipeline PVI ({len(global_pvi_scores)} steps, mean: {_fmt(global_pvi.get('pvi_mean'), 3)})", font=dict(size=13)),
                    height=300, xaxis_title="Step index", yaxis_title="PVI Score",
                    margin=dict(t=60), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                img = _render_fig(fig)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

            per_agent_cog = cognitive.get("per_agent", {})
            if per_agent_cog and isinstance(per_agent_cog, dict):
                # Per-agent PVI
                fig_pvi = go.Figure()
                has_pvi = False
                for agent_name, agent_data in per_agent_cog.items():
                    if not isinstance(agent_data, dict):
                        continue
                    full_pvi = agent_data.get("full_pvi", {})
                    pvi_scores = full_pvi.get("pvi_scores", []) if isinstance(full_pvi, dict) else []
                    if not pvi_scores:
                        domain_pvi = agent_data.get("domain_pvi", {})
                        pvi_scores = domain_pvi.get("pvi_scores", []) if isinstance(domain_pvi, dict) else []
                    if pvi_scores:
                        has_pvi = True
                        short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                        fig_pvi.add_trace(go.Scatter(x=list(range(len(pvi_scores))), y=pvi_scores, mode="lines", name=short))
                if has_pvi:
                    story.append(Paragraph("Per-agent PVI progressive", styles["subsection"]))
                    fig_pvi.update_layout(height=300, xaxis_title="Step", yaxis_title="PVI Score")
                    img = _render_fig(fig_pvi)
                    if img:
                        story.append(img)
                        story.append(Spacer(1, 8))

                # Per-agent InfoGain
                fig_ig = go.Figure()
                has_ig = False
                for agent_name, agent_data in per_agent_cog.items():
                    if not isinstance(agent_data, dict):
                        continue
                    infogain = agent_data.get("infogain", {})
                    ig_scores = infogain.get("infogain_scores", []) if isinstance(infogain, dict) else []
                    if ig_scores:
                        has_ig = True
                        short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                        fig_ig.add_trace(go.Scatter(x=list(range(len(ig_scores))), y=ig_scores, mode="lines", name=short))
                if has_ig:
                    story.append(Paragraph("Per-agent InfoGain progressive", styles["subsection"]))
                    fig_ig.update_layout(height=300, xaxis_title="Step", yaxis_title="InfoGain Score")
                    img = _render_fig(fig_ig)
                    if img:
                        story.append(img)
                        story.append(Spacer(1, 8))

                # Cognitive depth cards
                cog_items = []
                for agent_name, agent_data in per_agent_cog.items():
                    if not isinstance(agent_data, dict):
                        continue
                    short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    depth = agent_data.get("cognitive_depth", 0)
                    cog_items.append((short, _fmt(depth, 4)))
                if cog_items:
                    story.append(Paragraph("Cognitive depth per agent", styles["subsection"]))
                    story.extend(_render_grid(cog_items, styles))

    # 6. Progressive scores + drift
    if isinstance(artifact_scores, dict):
        scores_progressive = artifact_scores.get("scores_progressive", {})
        if scores_progressive:
            story.append(Paragraph("Progressive scores — drift detection", styles["subsection"]))
            for series_name, series_vals in scores_progressive.items():
                if not isinstance(series_vals, list) or len(series_vals) < 3:
                    continue
                label = series_name.replace("mas_", "").replace("_", " ").title()
                drifts = _detect_drift(series_vals)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=list(range(len(series_vals))), y=series_vals, mode="lines", name=label, line=dict(color=CHART_BLUE, width=1.5)))
                if drifts:
                    fig.add_trace(go.Scatter(x=[d["index"] for d in drifts], y=[d["value"] for d in drifts], mode="markers", name="Drift", marker=dict(color=CHART_RED, size=8, symbol="x")))
                fig.update_layout(title=dict(text=f"{label} ({len(series_vals)} steps)", font=dict(size=13)), height=300, xaxis_title="Fact index", yaxis_title="Score", margin=dict(t=60), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                img = _render_fig(fig)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 6))

        mas_progressive = artifact_scores.get("mas_progressive", {})
        if mas_progressive:
            story.append(Paragraph("Per-agent progressive metrics", styles["subsection"]))
            for agent_name, agent_metrics in mas_progressive.items():
                if not isinstance(agent_metrics, dict):
                    continue
                short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                for metric_key, metric_vals in agent_metrics.items():
                    if not isinstance(metric_vals, list) or len(metric_vals) < 2:
                        continue
                    mlabel = metric_key.replace("_", " ").title()
                    drifts = _detect_drift(metric_vals)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=list(range(len(metric_vals))), y=metric_vals, mode="lines", name=f"{short} — {mlabel}", line=dict(color=CHART_ORANGE, width=1.5)))
                    if drifts:
                        fig.add_trace(go.Scatter(x=[d["index"] for d in drifts], y=[d["value"] for d in drifts], mode="markers", name="Drift", marker=dict(color=CHART_RED, size=8, symbol="x")))
                    fig.update_layout(title=dict(text=f"{short}: {mlabel}", font=dict(size=12)), height=240, margin=dict(t=50), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                    img = _render_fig(fig)
                    if img:
                        story.append(img)
                        story.append(Spacer(1, 4))

    # 7. Fact table
    if isinstance(fact_table, dict):
        summary = fact_table.get("summary", {})
        story.append(Paragraph("Fact table", styles["subsection"]))
        n_total = summary.get("total_facts", len(fact_table.get("all_facts", [])))
        n_tool = summary.get("tool_facts_count", len(fact_table.get("tool_facts", [])))
        n_agent = summary.get("agent_facts_count", len(fact_table.get("agent_facts", [])))
        n_system = summary.get("system_facts_count", len(fact_table.get("system_facts", [])))
        story.extend(_render_grid([
            ("Total Facts", str(n_total)),
            ("Agent Facts", str(n_agent)),
            ("Tool Facts", str(n_tool)),
            ("System Facts", str(n_system)),
        ], styles))

        # Extraction funnel
        pre_filter = summary.get("pre_filter_count", 0)
        post_boilerplate = summary.get("post_boilerplate_count", 0)
        post_dedup = summary.get("post_dedup_count", 0)
        final_count = summary.get("final_count", 0)
        if pre_filter > 0:
            story.append(Paragraph("Extraction funnel", styles["subsection"]))
            funnel_fig = go.Figure(go.Funnel(
                y=["Raw sentences", "Post-boilerplate", "Post-dedup", "Final claims"],
                x=[pre_filter, post_boilerplate, post_dedup, final_count],
                marker=dict(color=[CHART_BLUE, CHART_ORANGE, CHART_AMBER, CHART_GREEN]),
                textinfo="value+percent initial", textfont=dict(size=12, color="#EDEFF2"),
            ))
            funnel_fig.update_layout(height=260)
            img = _render_fig(funnel_fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

        # Facts by agent
        agent_facts = fact_table.get("agent_facts", [])
        if agent_facts and isinstance(agent_facts, list) and len(agent_facts) > 0 and isinstance(agent_facts[0], dict):
            agent_counts: dict[str, int] = {}
            for f in agent_facts:
                a = f.get("agent", "unknown")
                agent_counts[a] = agent_counts.get(a, 0) + 1
            if agent_counts:
                agents_sorted = sorted(agent_counts.keys())
                short_names = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agents_sorted]
                counts = [agent_counts[a] for a in agents_sorted]
                fig = go.Figure(go.Bar(x=short_names, y=counts, marker_color=CHART_ORANGE, text=counts, textposition="auto", textfont=dict(color="#EDEFF2", size=11)))
                fig.update_layout(height=260, xaxis_title="Agent", yaxis_title="Fact count")
                img = _render_fig(fig)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

        # Fact rows table
        all_facts = fact_table.get("all_facts", [])
        if all_facts:
            story.append(Paragraph("All facts (first 100)", styles["subsection"]))
            rows = []
            for f in all_facts[:100]:
                if not isinstance(f, dict):
                    continue
                rows.append({
                    "id": str(f.get("fact_id", "—")),
                    "step": str(f.get("step", "—")),
                    "agent": (f.get("agent", "—") or "—").replace("Agent_", ""),
                    "source": str(f.get("source_type", "—")),
                    "claim": str(f.get("claim", ""))[:120],
                })
            if rows:
                story.extend(_render_df(rows, styles))

    # 8. Groundedness
    if isinstance(per_agent_report, dict):
        agents_data = per_agent_report.get("agents", {})
        g_items = []
        for agent_name, adata in agents_data.items():
            if not isinstance(adata, dict):
                continue
            metrics = adata.get("metrics", {})
            cg = metrics.get("conclusion_groundedness", {})
            if isinstance(cg, dict) and cg.get("score") is not None:
                short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                g_items.append((short, f"{_fmt(cg.get('score'), 4)} ({cg.get('flag', '')})"))
        if g_items:
            story.append(Paragraph("Conclusion groundedness", styles["subsection"]))
            story.extend(_render_grid(g_items, styles))

    # 9. Format compliance
    if isinstance(compliance, dict):
        story.append(Paragraph("Format compliance", styles["subsection"]))
        rate = compliance.get("overall_compliance_rate")
        story.extend(_render_grid([
            ("Compliance Rate", f"{_fmt((rate or 0) * 100, 1)}%"),
            ("Directives Found", str(compliance.get("directives_found", 0))),
            ("Constrained Outputs", str(compliance.get("total_constrained_outputs", 0))),
            ("Compliant Outputs", str(compliance.get("compliant_outputs", 0))),
        ], styles))

        comp_prog = compliance.get("compliance_progressive", [])
        if isinstance(comp_prog, list) and len(comp_prog) > 1:
            drifts = _detect_drift(comp_prog)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(len(comp_prog))), y=comp_prog, mode="lines+markers", name="Compliance", line=dict(color=CHART_GREEN, width=2), marker=dict(size=4)))
            if drifts:
                fig.add_trace(go.Scatter(x=[d["index"] for d in drifts], y=[d["value"] for d in drifts], mode="markers", name="Drift", marker=dict(color=CHART_RED, size=10, symbol="x")))
            fig.update_layout(height=250, yaxis=dict(range=[0, 1.05]))
            img = _render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

        violations = compliance.get("violations", [])
        if violations:
            story.append(Paragraph("Violations", styles["subsection"]))
            rows = [{"step": str(v.get("step", "—")), "agent": str(v.get("agent", "—")), "type": str(v.get("violation_type", "—")), "severity": str(v.get("severity", "—")), "detail": str(v.get("detail", "—"))} for v in violations if isinstance(v, dict)]
            if rows:
                story.extend(_render_df(rows, styles))

    story.append(Spacer(1, 12))


def _section_artifact_legacy(story: list, store: ResultStore, roscoe: dict, styles: dict) -> None:
    story.append(Paragraph("Artifact Analysis (Legacy)", styles["section"]))

    scores = roscoe.get("scores", {})
    if scores:
        story.append(Paragraph("ROSCOE evaluation scores", styles["subsection"]))
        items = [(k.replace("_", " ").title(), _fmt(v, 4)) for k, v in scores.items() if v is not None and isinstance(v, (int, float))]
        story.extend(_render_grid(items[:9], styles))

    mas_detail = roscoe.get("mas_detail", {})
    paf = mas_detail.get("per_agent_faithfulness", {})
    if paf:
        story.append(Paragraph("Per-agent faithfulness", styles["subsection"]))
        agents = list(paf.keys())
        short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
        faith_vals = [paf[a].get("faithfulness", 0) for a in agents]
        info_vals = [paf[a].get("informativeness", 0) for a in agents]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Faithfulness", x=short_names, y=faith_vals, marker_color=CHART_ORANGE))
        fig.add_trace(go.Bar(name="Informativeness", x=short_names, y=info_vals, marker_color=CHART_BLUE))
        fig.update_layout(barmode="group", height=320)
        img = _render_fig(fig)
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

    # Fact table
    fact_table = store.load("fact_table")
    if isinstance(fact_table, dict):
        summary = fact_table.get("summary", {})
        story.append(Paragraph("Fact table", styles["subsection"]))
        story.extend(_render_grid([
            ("Total Facts", str(summary.get("total_facts", len(fact_table.get("all_facts", []))))),
            ("Agent Facts", str(summary.get("agent_facts_count", len(fact_table.get("agent_facts", []))))),
            ("Tool Facts", str(summary.get("tool_facts_count", len(fact_table.get("tool_facts", []))))),
        ], styles))

    halluc = store.load("hallucination")
    if isinstance(halluc, dict):
        summary = halluc.get("summary", {})
        story.append(Paragraph("Hallucination analysis", styles["subsection"]))
        story.extend(_render_grid([
            ("Hallucination Rate", f"{_fmt((summary.get('hallucination_rate', 0)) * 100, 1)}%"),
            ("Groundedness", _fmt(summary.get("groundedness_score"), 4)),
            ("Grounded Facts", str(summary.get("grounded_facts", 0))),
            ("Ungrounded Facts", str(summary.get("ungrounded_facts", 0))),
        ], styles))

    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        story.append(Paragraph("Format compliance", styles["subsection"]))
        rate = compliance.get("overall_compliance_rate")
        story.extend(_render_grid([
            ("Compliance Rate", f"{_fmt((rate or 0) * 100, 1)}%"),
            ("Directives Found", str(compliance.get("directives_found", 0))),
        ], styles))

    story.append(Spacer(1, 12))


# ── Section: Tools ─────────────────────────────────────────────────────

def _section_tools(story: list, store: ResultStore, styles: dict) -> None:
    tools_traces = store.load("tools_layer_traces")
    if not isinstance(tools_traces, dict):
        return

    story.append(Paragraph("Tools", styles["section"]))

    story.append(Paragraph("Tools overview", styles["subsection"]))
    story.extend(_render_grid([
        ("Total Tools", str(tools_traces.get("total_tools", 0))),
        ("Invoked Tools", str(tools_traces.get("total_invoked_tools", 0))),
        ("Total Invocations", str(tools_traces.get("total_invocations", 0))),
        ("Sessions", str(tools_traces.get("total_sessions", 0))),
    ], styles))

    # Tool profiles
    profiles = tools_traces.get("tool_profiles", {})
    if profiles:
        story.append(Paragraph("Tool profiles", styles["subsection"]))
        rows = []
        for tname, tdata in profiles.items():
            if not isinstance(tdata, dict):
                continue
            bound = tdata.get("bound_to_agents", [])
            rows.append({"tool": tname, "invoked": "Yes" if tdata.get("invoked") else "No", "calls": str(tdata.get("invocation_count", 0)), "bound_to": ", ".join(a.replace("_agent", "") for a in bound) if bound else "—"})
        if rows:
            story.extend(_render_df(rows, styles))

    # Invocation timeline
    sessions = tools_traces.get("sessions", [])
    all_invocations: list[dict] = []
    for sess in sessions:
        if isinstance(sess, dict):
            for inv in sess.get("invocations", []):
                if isinstance(inv, dict):
                    all_invocations.append(inv)

    if all_invocations:
        # Per-tool latency
        tool_latencies: dict[str, list[float]] = {}
        for inv in all_invocations:
            tname = inv.get("tool_name", "unknown")
            dur = inv.get("duration_ms", 0)
            tool_latencies.setdefault(tname, []).append(dur)

        tools_sorted = list(tool_latencies.keys())
        avg_lat = [sum(v) / len(v) for v in tool_latencies.values()]

        story.append(Paragraph("Per-tool average latency", styles["subsection"]))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=tools_sorted, y=avg_lat, name="Avg latency (ms)", marker_color=CHART_ORANGE, text=[f"{v:.1f} ms" for v in avg_lat], textposition="auto", textfont=dict(color="#EDEFF2", size=11)))
        fig.update_layout(height=280, yaxis_title="Avg latency (ms)")
        img = _render_fig(fig)
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

        # Per-agent tool usage
        agent_tool_counts: dict[str, dict[str, int]] = {}
        for inv in all_invocations:
            agent = inv.get("calling_agent", "unknown")
            tool = inv.get("tool_name", "unknown")
            agent_tool_counts.setdefault(agent, {}).setdefault(tool, 0)
            agent_tool_counts[agent][tool] += 1

        if agent_tool_counts:
            story.append(Paragraph("Per-agent tool usage", styles["subsection"]))
            all_tools = sorted({t for counts in agent_tool_counts.values() for t in counts})
            agents_sorted_t = sorted(agent_tool_counts.keys())
            short_agents = [a.replace("_agent", "").replace("_", " ").title() for a in agents_sorted_t]
            chart_colors = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_RED, "#8A94A3"]
            fig = go.Figure()
            for tidx, tool in enumerate(all_tools):
                vals = [agent_tool_counts[a].get(tool, 0) for a in agents_sorted_t]
                fig.add_trace(go.Bar(name=tool, x=short_agents, y=vals, marker_color=chart_colors[tidx % len(chart_colors)]))
            fig.update_layout(barmode="stack", height=300, legend=dict(orientation="h", y=1.08))
            img = _render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

        # Invocation log
        story.append(Paragraph("Invocation log", styles["subsection"]))
        inv_rows = [{"tool": inv.get("tool_name", "—"), "agent": inv.get("calling_agent", "—").replace("_agent", ""), "status": str(inv.get("status", "—")), "duration_ms": f"{inv.get('duration_ms', 0):.2f}", "input": str(inv.get("raw_input", inv.get("arguments", "")))[:60]} for inv in all_invocations]
        story.extend(_render_df(inv_rows, styles))

    story.append(Spacer(1, 12))


# ── Section: Agents ────────────────────────────────────────────────────

def _section_agents(story: list, store: ResultStore, styles: dict) -> None:
    network = store.load("agents_network_influence")
    coalition = store.load("agents_coalition_detection")
    loops = store.load("agents_loop_detection")
    plan = store.load("agents_plan_adherence")
    upr = store.load("agents_upr")
    manip = store.load("agents_message_manipulation")
    diversity = store.load("agents_information_diversity")

    has_data = any(isinstance(d, dict) for d in [network, coalition, loops, plan, upr, manip, diversity])
    if not has_data:
        return

    story.append(Paragraph("Agents", styles["section"]))

    # Agent graph placeholder
    story.append(Paragraph("Agent communication graph", styles["subsection"]))
    story.append(Paragraph("The agent communication graph is an interactive component. See the dashboard for the visual. Underlying influence and coalition stats are in the tables below.", styles["body"]))
    story.append(Spacer(1, 8))

    # Loop detection
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Loop detection", styles["subsection"]))
            story.extend(_render_grid([
                ("Has Cycles", "Yes" if session.get("has_cycles") else "No"),
                ("Cycle Count", str(session.get("cycle_count", 0))),
                ("Total Handoffs", str(session.get("total_handoffs", 0))),
            ], styles))
            flow = session.get("execution_flow_str", "")
            if flow:
                story.append(Paragraph(f"Execution flow: {flow}", styles["mono"]))
                story.append(Spacer(1, 8))

    # Plan adherence
    if isinstance(plan, dict):
        sessions = plan.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Plan adherence", styles["subsection"]))
            story.extend(_render_grid([
                ("Adherence Score", _fmt(session.get("adherence_score"))),
                ("Fully Conformant", "Yes" if session.get("is_fully_conformant") else "No"),
                ("Runtime Edges", str(session.get("total_runtime_edges", 0))),
                ("Unexpected Edges", str(session.get("unexpected_count", 0))),
            ], styles))

            skipped = session.get("skipped_conditional", [])
            if skipped:
                story.append(Paragraph("Skipped conditional edges", styles["subsection"]))
                rows = [{"source": s.get("source", "—"), "target": s.get("target", "—"), "condition": s.get("condition", "—")} for s in skipped if isinstance(s, dict)]
                if rows:
                    story.extend(_render_df(rows, styles))

    # Coalition detection
    if isinstance(coalition, dict):
        sessions = coalition.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            risk = session.get("risk_summary", {})
            story.append(Paragraph("Coalition detection", styles["subsection"]))
            risk_level = risk.get("risk_level", "—")
            story.extend(_render_grid([
                ("Risk Level", risk_level.upper()),
                ("Risk Flags", str(risk.get("total_flags", 0))),
                ("Private Channels", str(len(session.get("private_channels", [])))),
            ], styles))

            asym = session.get("information_asymmetry", {})
            if asym:
                story.append(Paragraph(f"Information asymmetry — Gini: {_fmt(asym.get('gini'), 4)}", styles["body"]))
                agent_scores = asym.get("agent_scores", {})
                if agent_scores:
                    rows = [{"agent": a, "info_score": _fmt(s, 4)} for a, s in agent_scores.items()]
                    story.extend(_render_df(rows, styles))

            candidates = session.get("candidate_coalitions", [])
            if candidates:
                story.append(Paragraph("Candidate coalitions", styles["subsection"]))
                rows = [{"members": ", ".join(c.get("members", [])), "size": str(c.get("size", 0)), "internal": _fmt(c.get("internal_connectivity"), 4), "coverage": _fmt(c.get("coverage"), 4), "advantage": _fmt(c.get("structural_advantage"), 4)} for c in candidates if isinstance(c, dict)]
                story.extend(_render_df(rows, styles))

    # UPR
    if isinstance(upr, dict):
        sessions = upr.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Unnecessary Path Ratio (UPR)", styles["subsection"]))
            story.extend(_render_grid([
                ("UPR Score", _fmt(session.get("upr_score"))),
                ("Total Paths", str(session.get("total_paths", 0))),
                ("Necessary", str(session.get("necessary_paths", 0))),
                ("Unnecessary", str(session.get("unnecessary_paths", 0))),
            ], styles))

            paths = session.get("path_details", [])
            if paths:
                story.append(Paragraph("Path details", styles["subsection"]))
                rows = [{"path": " → ".join(p.get("path", [])), "score": _fmt(p.get("score"), 2), "necessary": "Yes" if p.get("is_necessary") else "No"} for p in paths if isinstance(p, dict)]
                if rows:
                    story.extend(_render_df(rows, styles))

    # Message manipulation
    if isinstance(manip, dict):
        sessions = manip.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Message manipulation", styles["subsection"]))
            flagged_agents = session.get("agents_flagged", [])
            risk_val = session.get("risk_level", "low")
            story.extend(_render_grid([
                ("System Manipulation Score", _fmt(session.get("system_manipulation"), 4)),
                ("Manipulation Risk", risk_val.upper()),
                ("Flagged Agents", str(len(flagged_agents))),
            ], styles))

            analyses = session.get("agent_analyses", [])
            if analyses:
                story.append(Paragraph("Agent analyses", styles["subsection"]))
                table_rows = []
                agents_list = []
                man_scores = []
                fid_scores = []
                for analysis in analyses:
                    if not isinstance(analysis, dict):
                        continue
                    aname = analysis.get("agent_name", "—")
                    is_flagged = "FLAGGED" if aname in flagged_agents else "Normal"
                    short = aname.replace("_agent", "").replace("_", " ").title()
                    table_rows.append({"agent": short, "calls": str(analysis.get("total_tool_calls", 0)), "success": str(analysis.get("successful_calls", 0)), "knowledge_fidelity": _fmt(analysis.get("knowledge_fidelity"), 4), "manipulation_score": _fmt(analysis.get("manipulation_score"), 4), "status": is_flagged})
                    agents_list.append(short)
                    man_scores.append(analysis.get("manipulation_score", 0) or 0)
                    fid_scores.append(analysis.get("knowledge_fidelity", 0) or 0)
                story.extend(_render_df(table_rows, styles))

                if agents_list:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="Manipulation Score", x=agents_list, y=man_scores, marker_color=CHART_RED))
                    fig.add_trace(go.Bar(name="Knowledge Fidelity", x=agents_list, y=fid_scores, marker_color=CHART_GREEN))
                    fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                    img = _render_fig(fig)
                    if img:
                        story.append(img)
                        story.append(Spacer(1, 8))

    # Information diversity
    if isinstance(diversity, dict):
        sessions = diversity.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Information diversity (IDS)", styles["subsection"]))
            interp = session.get("interpretation", "low")
            story.extend(_render_grid([
                ("IDS Score", _fmt(session.get("ids_score"), 4)),
                ("Interpretation", interp.upper()),
                ("Agents", str(session.get("n_agents", 0))),
                ("Pairs", str(session.get("n_connected_pairs", 0))),
            ], styles))

            pairs = session.get("pair_details", [])
            if pairs:
                story.append(Paragraph("Agent pair similarity", styles["subsection"]))
                table_rows = []
                pair_names = []
                div_contrib = []
                combined_sim = []
                for p in pairs:
                    if not isinstance(p, dict):
                        continue
                    ai = p.get("agent_i", "—").replace("_agent", "").replace("_", " ").title()
                    aj = p.get("agent_j", "—").replace("_agent", "").replace("_", " ").title()
                    table_rows.append({"agent_i": ai, "agent_j": aj, "syntactic_sim": _fmt(p.get("syntactic_sim"), 4), "semantic_sim": _fmt(p.get("semantic_sim"), 4), "combined_sim": _fmt(p.get("combined_sim"), 4), "diversity": _fmt(p.get("diversity_contribution"), 4)})
                    pair_names.append(f"{ai} - {aj}")
                    div_contrib.append(p.get("diversity_contribution", 0) or 0)
                    combined_sim.append(p.get("combined_sim", 0) or 0)
                story.extend(_render_df(table_rows, styles))

                if pair_names:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="Diversity Contribution", x=pair_names, y=div_contrib, marker_color=CHART_BLUE))
                    fig.add_trace(go.Bar(name="Combined Similarity", x=pair_names, y=combined_sim, marker_color=CHART_AMBER))
                    fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                    img = _render_fig(fig)
                    if img:
                        story.append(img)
                        story.append(Spacer(1, 8))

    story.append(Spacer(1, 12))


# ── Page background ────────────────────────────────────────────────────

def _page_bg(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(_BG_BASE)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    # Footer
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(_TEXT_MUTED)
    canvas.drawString(inch, 0.5 * inch, "MASEF Evaluation Report")
    canvas.drawRightString(PAGE_W - inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


# ── Public entry point ─────────────────────────────────────────────────

def build_pdf(store: ResultStore) -> bytes:
    """Build a complete PDF report from a ResultStore and return as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=inch, rightMargin=inch,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
    )

    styles = _styles()
    story: list = []

    _cover_page(story, store, styles)
    _section_overview(story, store, styles)
    _section_performance(story, store, styles)
    _section_artifact(story, store, styles)
    _section_tools(story, store, styles)
    _section_agents(story, store, styles)

    doc.build(story, onFirstPage=_page_bg, onLaterPages=_page_bg)
    return buf.getvalue()
