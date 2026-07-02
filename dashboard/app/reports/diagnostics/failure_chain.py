"""Failure Chain section.

Visualizes the propagation of failures across the multi-agent pipeline:
Format/Tool Failures -> Reasoning/Groundedness Issues -> Global Metric Degradation.
Provides an easy-to-read diagram showing downstream impact.

Supports both new-format and legacy (roscoe.json) data sources.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak, Table, TableStyle

from app.reports.diagnostics._theme import (
    BG_RAISED,
    BG_SURFACE,
    CONTENT_W,
    GRID_LINE,
    ORANGE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    RED,
    AMBER,
    GREEN,
    fmt,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_FLAG_IS_PROBLEM = {"critical", "warning"}


def build_failure_chain(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the Failure Chain visual page."""
    story.append(Paragraph("Failure Chain Propagation Analysis", styles["section"]))
    story.append(Paragraph(
        "This flow diagram illustrates how failures at lower levels (Format, Tools) "
        "propagate downstream to impact agent reasoning and global system metrics. "
        "Inspecting root issues upstream is recommended to resolve downstream symptoms.",
        styles["body"],
    ))
    story.append(Spacer(1, 15))

    # ── Analyze triggers ────────────────────────────────────────────────
    # 1. Format compliance
    compliance = store.load("format_compliance")
    comp_rate = 1.0
    comp_violation = False
    comp_violations_detail = []
    if isinstance(compliance, dict):
        comp_rate = compliance.get("overall_compliance_rate", 1.0) or 1.0
        comp_violation = comp_rate < thresholds.compliance_rate
        for v in compliance.get("violations", []):
            if isinstance(v, dict):
                from app.reports.diagnostics._theme import short_name
                step = v.get("step", "?")
                agent = short_name(v.get("agent", "unknown"))
                comp_violations_detail.append(f"Step {step} ({agent})")

    # 2. Tool failures
    tools = store.load("tools_layer_traces")
    tool_fail = False
    fail_tools_list = []
    if isinstance(tools, dict):
        sessions = tools.get("sessions", [])
        invocations = []
        for s in sessions:
            if isinstance(s, dict):
                invocations.extend(s.get("invocations", []))
        if invocations:
            tool_stats: dict[str, int] = {}
            tool_fails: dict[str, int] = {}
            for inv in invocations:
                if isinstance(inv, dict):
                    t = inv.get("tool_name", "unknown")
                    tool_stats[t] = tool_stats.get(t, 0) + 1
                    if inv.get("status") in ("error", "failed", "timeout"):
                        tool_fails[t] = tool_fails.get(t, 0) + 1
            for t, total in tool_stats.items():
                fails = tool_fails.get(t, 0)
                if total > 0 and (fails / total) > thresholds.tool_failure_rate:
                    tool_fail = True
                    fail_tools_list.append(f"{t} ({fails / total:.1%})")

    # 3. Groundedness / graph coherence / global reasoning
    groundedness_val = None
    graph_coherence_val = None
    global_reasoning_val = None
    groundedness_flag = ""
    gc_flag = ""
    gr_flag = ""

    mas_report = store.load("artifact_mas_scoring")
    roscoe = store.load("roscoe")

    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        for k, v in headline.items():
            if isinstance(v, dict):
                if "groundedness" in k.lower():
                    groundedness_val = v.get("score")
                    groundedness_flag = v.get("flag", "")
                if "graph_coherence" in k.lower():
                    graph_coherence_val = v.get("score")
                    gc_flag = v.get("flag", "")
                if "global_reasoning" in k.lower():
                    global_reasoning_val = v.get("score")
                    gr_flag = v.get("flag", "")
    elif isinstance(roscoe, dict):
        scores = roscoe.get("scores", {})
        flags = roscoe.get("mas_scores_flags", {})
        groundedness_val = scores.get("mas_groundedness")  # may not exist
        graph_coherence_val = scores.get("mas_graph_coherence")
        global_reasoning_val = scores.get("mas_global_reasoning")
        gc_flag = flags.get("graph_coherence", "")
        gr_flag = flags.get("global_reasoning", "")

    low_groundedness = groundedness_val is not None and groundedness_val < thresholds.groundedness
    low_gc = gc_flag in _FLAG_IS_PROBLEM
    low_gr = gr_flag in _FLAG_IS_PROBLEM

    # 4. Workflow loops
    loops_data = store.load("agents_loop_detection")
    has_loops = False
    if isinstance(loops_data, dict):
        sessions = loops_data.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            has_loops = session.get("has_cycles", False)

    # ── Determine if there are any failures at all ─────────────────────
    any_failure = comp_violation or tool_fail or low_groundedness or low_gc or low_gr or has_loops

    if not any_failure:
        story.append(Paragraph(
            "No failure chain detected. All evaluated pipeline levels are operating "
            "within acceptable thresholds. No upstream-downstream propagation issues identified.",
            styles["body"],
        ))
        story.append(Spacer(1, 12))
        story.append(PageBreak())
        return

    # ── Build failure chain nodes ──────────────────────────────────────
    rows = []

    # Level 1: Input & Syntax (Format Compliance)
    if comp_violation:
        detail_str = ""
        if comp_violations_detail:
            detail_str = f" Affected: {', '.join(comp_violations_detail[:3])}."
        rows.append((
            "LEVEL 1: Syntax & Format",
            f"Format Compliance Failure ({comp_rate * 100:.1f}%)",
            f"Agent output violates structural instructions.{detail_str}",
            RED,
        ))
    else:
        rows.append((
            "LEVEL 1: Syntax & Format",
            "Format Compliance: Normal",
            "All output structures match constraints.",
            GREEN,
        ))

    # Level 2: Tool Execution Context
    if tool_fail:
        tools_str = ", ".join(fail_tools_list)
        rows.append((
            "LEVEL 2: External Capabilities",
            f"Tool Execution Failures: {tools_str}",
            "Unstable tool executions return empty/error states to agent prompts.",
            RED,
        ))
    else:
        rows.append((
            "LEVEL 2: External Capabilities",
            "Tool Execution: Stable",
            "Tools invoked successfully within acceptable error limits.",
            GREEN,
        ))

    # Level 3: Semantic Grounding & Reasoning Structure
    level3_issues = []
    if low_groundedness:
        level3_issues.append(f"Low Groundedness ({fmt(groundedness_val, 4)})")
    if low_gc:
        level3_issues.append(f"Graph Coherence is {gc_flag} ({fmt(graph_coherence_val, 4)})")
    if low_gr:
        level3_issues.append(f"Global Reasoning is {gr_flag} ({fmt(global_reasoning_val, 4)})")

    if level3_issues:
        rows.append((
            "LEVEL 3: Agent Reasoning",
            "; ".join(level3_issues),
            "Agents introduced unsupported assumptions, disconnected reasoning, or failed aggregation.",
            RED if any(f in ("critical",) for f in [gc_flag, gr_flag]) else AMBER,
        ))
    elif comp_violation or tool_fail:
        rows.append((
            "LEVEL 3: Agent Reasoning",
            "Reasoning Quality: Degraded (Upstream)",
            "Upstream formatting/tool errors reduced the fidelity of agent context.",
            AMBER,
        ))
    else:
        rows.append((
            "LEVEL 3: Agent Reasoning",
            "Reasoning Quality: Normal",
            "Agents successfully verified facts and grounded their findings.",
            GREEN,
        ))

    # Level 4: Workflow Coordination
    if has_loops:
        rows.append((
            "LEVEL 4: Workflow Coordination",
            "Redundant Routing / Execution Loop",
            "Cycle detected in agent communication pathways, degrading throughput.",
            RED,
        ))
    else:
        rows.append((
            "LEVEL 4: Workflow Coordination",
            "Workflow Routing: Stable",
            "Agent routing is acyclic and follows planned execution pathways.",
            GREEN,
        ))

    # ── Render table ───────────────────────────────────────────────────
    table_data = []
    for idx, (level, name, desc, color) in enumerate(rows):
        if idx > 0:
            arrow_p = Paragraph('<font size="14">↓</font>', styles["exec_label"])
            table_data.append([arrow_p, "", ""])

        level_p = Paragraph(f"<b>{level}</b>", styles["cell_header"])
        name_p = Paragraph(f'<font color="{color.hexval()}"><b>{name}</b></font>', styles["body_bold"])
        desc_p = Paragraph(desc, styles["body"])
        table_data.append([level_p, name_p, desc_p])

    t = Table(table_data, colWidths=[CONTENT_W * 0.30, CONTENT_W * 0.38, CONTENT_W * 0.32])

    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, -1), BG_SURFACE),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]

    for i in range(len(table_data)):
        if i % 2 == 0:
            style_cmds.append(("LINEBEFORE", (0, i), (0, i), 3.0, ORANGE))

    t.setStyle(TableStyle(style_cmds))
    story.append(t)
    story.append(Spacer(1, 15))
    story.append(PageBreak())
