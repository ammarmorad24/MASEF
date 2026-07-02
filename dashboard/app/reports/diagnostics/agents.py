"""Agent Diagnostics section.

For every agent found in the evaluation outputs, report:
  - Overall status
  - Strengths and weaknesses (based on metric scores)
  - Contribution to issues (evidence-backed)
  - Dependencies

Supports both new-format (artifact_per_agent_scoring.json) and legacy
(roscoe.json → mas_detail → per_agent_faithfulness) data sources.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

import plotly.graph_objects as go

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_fig,
    evidence_block,
    CHART_ORANGE,
    CHART_BLUE,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_agent_diagnostics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Build agent diagnostics. Returns list of per-agent findings."""
    story.append(Paragraph("Agent Diagnostics", styles["section"]))

    per_agent_report = store.load("artifact_per_agent_scoring")
    roscoe = store.load("roscoe")
    manip = store.load("agents_message_manipulation")
    diversity = store.load("agents_information_diversity")
    agents_traces = store.load("agents_layer_traces")

    findings: list[dict] = []
    has_agent_data = False

    # ── New-format per-agent scoring ───────────────────────────────────
    if isinstance(per_agent_report, dict):
        agents_data = per_agent_report.get("agents", {})
        if agents_data:
            has_agent_data = True
            # Bar chart
            agent_names = list(agents_data.keys())
            short_names = [short_name(a) for a in agent_names]
            scores = []
            for a in agent_names:
                ars = agents_data[a].get("agent_reasoning_score", {})
                scores.append(ars.get("score", 0) or 0)

            if scores:
                fig = go.Figure(go.Bar(
                    x=short_names, y=scores,
                    marker_color=CHART_ORANGE,
                    text=[fmt(s, 3) for s in scores],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.update_layout(
                    height=280, xaxis_title="Agent",
                    yaxis_title="Reasoning Score",
                    yaxis=dict(range=[0, 1.05]),
                )
                img = render_fig(fig)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

            for agent_name, adata in agents_data.items():
                if not isinstance(adata, dict):
                    continue
                sn = short_name(agent_name)
                ars = adata.get("agent_reasoning_score", {})
                score = ars.get("score")
                flag = ars.get("flag", "")
                status = thresholds.traffic_light(score)

                story.append(Paragraph(f"{sn}", styles["subsection"]))
                colour_hex = {
                    "healthy": "#4FBF8B", "moderate": "#D9A441",
                    "critical": "#E5484D", "unknown": "#8A94A3"
                }.get(status, "#8A94A3")
                story.append(Paragraph(
                    f'Reasoning Quality: <font color="{colour_hex}"><b>{fmt(score, 4)} ({flag})</b></font>',
                    styles["body_bold"],
                ))

                metrics = adata.get("metrics", {})
                strengths = []
                weaknesses = []
                for mk, mv in metrics.items():
                    if not isinstance(mv, dict):
                        continue
                    mscore = mv.get("score")
                    mflag = mv.get("flag", "")
                    label = mk.replace("_", " ").title()
                    if mscore is not None:
                        if mflag in ("excellent", "good"):
                            strengths.append(f"{label}: {fmt(mscore, 4)} ({mflag})")
                        elif mflag in ("critical", "warning"):
                            weaknesses.append(f"{label}: {fmt(mscore, 4)} ({mflag})")

                if strengths:
                    story.extend(render_grid([("Strengths", "; ".join(strengths))], styles))
                if weaknesses:
                    story.extend(render_grid([("Weaknesses", "; ".join(weaknesses))], styles))

                story.extend(evidence_block(
                    styles,
                    metrics=f"Reasoning Score: {fmt(score, 4)}",
                    source_file="artifact_per_agent_scoring.json",
                    agent=agent_name,
                    confidence="high",
                ))
                findings.append({
                    "agent": sn, "score": score, "status": status,
                    "strengths": strengths, "weaknesses": weaknesses,
                })
                story.append(Spacer(1, 8))

    # ── Legacy roscoe.json per-agent data ──────────────────────────────
    elif isinstance(roscoe, dict):
        mas_detail = roscoe.get("mas_detail", {})
        paf = mas_detail.get("per_agent_faithfulness", {})
        if paf:
            has_agent_data = True
            story.append(Paragraph("Per-Agent Analysis (ROSCOE)", styles["subsection"]))

            agent_names = list(paf.keys())
            short_names = [short_name(a) for a in agent_names]
            faith_vals = [paf[a].get("faithfulness", 0) for a in agent_names]
            info_vals = [paf[a].get("informativeness", 0) for a in agent_names]

            if faith_vals:
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    name="Faithfulness", x=short_names, y=faith_vals,
                    marker_color=CHART_ORANGE,
                    text=[fmt(v, 3) for v in faith_vals],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.add_trace(go.Bar(
                    name="Informativeness", x=short_names, y=info_vals,
                    marker_color=CHART_BLUE,
                    text=[fmt(v, 3) for v in info_vals],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.update_layout(barmode="group", height=280)
                img = render_fig(fig)
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

            for agent_name, scores_data in paf.items():
                if not isinstance(scores_data, dict):
                    continue
                sn = short_name(agent_name)
                faith = scores_data.get("faithfulness")
                info = scores_data.get("informativeness")
                status = thresholds.traffic_light(faith)

                story.append(Paragraph(f"{sn}", styles["subsection"]))
                colour_hex = {
                    "healthy": "#4FBF8B", "moderate": "#D9A441",
                    "critical": "#E5484D", "unknown": "#8A94A3"
                }.get(status, "#8A94A3")
                story.append(Paragraph(
                    f'Faithfulness: <font color="{colour_hex}"><b>{fmt(faith, 4)}</b></font>  |  '
                    f'Informativeness: {fmt(info, 4)}',
                    styles["body_bold"],
                ))

                strengths = []
                weaknesses = []
                if faith is not None:
                    if faith >= thresholds.moderate_below:
                        strengths.append(f"Faithfulness: {fmt(faith, 4)}")
                    elif faith < thresholds.warning_below:
                        weaknesses.append(f"Faithfulness: {fmt(faith, 4)}")
                if info is not None:
                    if info >= thresholds.moderate_below:
                        strengths.append(f"Informativeness: {fmt(info, 4)}")
                    elif info < thresholds.warning_below:
                        weaknesses.append(f"Informativeness: {fmt(info, 4)}")

                if strengths:
                    story.extend(render_grid([("Strengths", "; ".join(strengths))], styles))
                if weaknesses:
                    story.extend(render_grid([("Weaknesses", "; ".join(weaknesses))], styles))

                story.extend(evidence_block(
                    styles,
                    metrics=f"Faithfulness: {fmt(faith, 4)}, Informativeness: {fmt(info, 4)}",
                    source_file="roscoe.json → mas_detail → per_agent_faithfulness",
                    agent=agent_name,
                    confidence="high",
                ))
                findings.append({
                    "agent": sn, "score": faith, "status": status,
                    "strengths": strengths, "weaknesses": weaknesses,
                })
                story.append(Spacer(1, 8))

    # ── Agent profiles from traces (fallback for basic info) ───────────
    if not has_agent_data and isinstance(agents_traces, dict):
        profiles = agents_traces.get("agent_profiles", {})
        if profiles:
            has_agent_data = True
            story.append(Paragraph("Agent Profiles (from traces)", styles["subsection"]))
            for agent_name, profile in profiles.items():
                if not isinstance(profile, dict):
                    continue
                sn = short_name(agent_name)
                story.extend(render_grid([
                    ("Agent", sn),
                    ("Invocations", str(profile.get("invocation_count", 0))),
                    ("Model", profile.get("model", "—")),
                ], styles))
                findings.append({
                    "agent": sn, "score": None, "status": "unknown",
                    "strengths": [], "weaknesses": [],
                })

    if not has_agent_data:
        story.append(Paragraph(
            "No per-agent scoring data available. Agent diagnostics require "
            "the artifact layer to be evaluated with per-agent scoring enabled.",
            styles["body"],
        ))

    # ── Message manipulation ───────────────────────────────────────────
    if isinstance(manip, dict):
        sessions = manip.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            sys_manip = session.get("system_manipulation")
            flagged = session.get("agents_flagged", [])
            if sys_manip is not None or flagged:
                story.append(Paragraph("Message Manipulation", styles["subsection"]))
                items = [("System Manipulation Score", fmt(sys_manip, 4))]
                if flagged:
                    items.append(("Flagged Agents", ", ".join(short_name(a) for a in flagged)))
                story.extend(render_grid(items, styles))

                if sys_manip is not None and sys_manip > thresholds.manipulation_score:
                    story.extend(evidence_block(
                        styles,
                        metrics=f"Manipulation Score: {fmt(sys_manip, 4)}",
                        source_file="agents_message_manipulation.json",
                        confidence="high" if sys_manip > 0.5 else "medium",
                    ))

    # ── Information diversity ──────────────────────────────────────────
    if isinstance(diversity, dict):
        sessions = diversity.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            ids_score = session.get("ids_score")
            if ids_score is not None:
                story.append(Paragraph("Information Diversity", styles["subsection"]))
                story.extend(render_grid([
                    ("IDS Score", fmt(ids_score, 4)),
                    ("Interpretation", session.get("interpretation", "—").upper()),
                ], styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return findings
