"""Root Cause Analysis section.

For every detected issue, explains WHY the metric is degraded by
tracing evidence through span IDs, agent names, tool call IDs, and
artifact data.  Each diagnosis includes severity, confidence, affected
downstream metrics, and cross-layer impact propagation chains.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_ORANGE,
    CHART_RED,
    CHART_AMBER,
    CHART_GREEN,
    SEVERITY_HEX,
    fmt,
    short_name,
    render_grid,
    render_impact_chain,
    render_metric_card,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_FLAG_IS_PROBLEM = {"critical", "warning"}


def _build_diagnoses(store: ResultStore, thresholds: DiagnosticThresholds) -> list[dict]:
    """Build root-cause diagnoses from all available data sources."""
    diagnoses: list[dict] = []

    mas_report = store.load("artifact_mas_scoring")
    per_agent = store.load("artifact_per_agent_scoring")
    tools_traces = store.load("tools_layer_traces")
    agents_traces = store.load("agents_layer_traces")
    tft = store.load("tools_tft")
    kf = store.load("tools_knowledge_fidelity")
    loops = store.load("agents_loop_detection")
    compliance = store.load("format_compliance")
    latency = store.load("performance_latency")
    network = store.load("agents_network_influence")

    cross_link_agents = {}
    if isinstance(agents_traces, dict):
        cross_link_agents = agents_traces.get("cross_link_index", {})

    cross_link_tools = {}
    if isinstance(tools_traces, dict):
        cross_link_tools = tools_traces.get("cross_link_index", {})

    # ── Tool-related root causes ──────────────────────────────────────
    if isinstance(tft, dict):
        session = tft.get("session_results", {})
        if isinstance(session, dict):
            failures = session.get("detected_failures", {})
            inv_summary = session.get("invocation_summary", [])

            for code, failure in failures.items():
                if not isinstance(failure, dict):
                    continue
                reasons = failure.get("reasons", [])
                if not reasons and failure.get("reason"):
                    reasons = [failure["reason"]]

                affected_spans = []
                for inv in inv_summary:
                    if isinstance(inv, dict) and inv.get("detected_failures"):
                        affected_spans.append(inv.get("span_id", "—"))

                for reason_text in reasons:
                    span_ref = "—"
                    tool_ref = "—"
                    agent_ref = "—"
                    if "span=" in reason_text:
                        span_ref = reason_text.split("span=")[1].split()[0].rstrip(",.")
                        tool_info = cross_link_tools.get(span_ref, {})
                        tool_ref = tool_info.get("tool", "—")
                        agent_ref = tool_info.get("agent", "—")

                    diagnoses.append({
                        "category": "Tool Failure",
                        "root_cause": f"{failure.get('name', code)}: {reason_text}",
                        "why": (
                            f"Tool '{tool_ref}' was invoked by {short_name(agent_ref)} with fabricated or "
                            f"ungrounded parameters ({code}). The tool executed but its output is unreliable."
                        ),
                        "evidence": {
                            "agent": agent_ref,
                            "span_id": span_ref,
                            "tool_call_id": tool_ref,
                            "metric": f"TFT failure code {code}",
                            "source_file": "tools_tft.json",
                        },
                        "severity": failure.get("risk", "medium"),
                        "confidence": "high" if "llm" in failure.get("detection_method", "") else "medium",
                        "downstream": [
                            "Knowledge Fidelity ↓",
                            "Groundedness ↓",
                            "Reasoning Quality ↓",
                            "MAS Combined Score ↓",
                        ],
                        "affected_layers": ["Tools", "Artifact"],
                        "impact_chain": [
                            (f"Tool: {tool_ref}", f"{code} — {failure.get('name', 'failure')}", CHART_RED),
                            ("Knowledge Fidelity", "Agent reasons from unreliable data", CHART_AMBER),
                            ("Groundedness", "Claims lack supporting evidence", CHART_AMBER),
                            ("MAS Score", "Overall quality degrades", CHART_RED),
                        ],
                    })

    # ── Knowledge fidelity root causes ────────────────────────────────
    if isinstance(kf, dict):
        session = kf.get("session_results", {})
        if isinstance(session, dict):
            for agent_entry in session.get("per_agent_fidelity_loss", []):
                if not isinstance(agent_entry, dict):
                    continue
                loss = agent_entry.get("fidelity_loss", 0)
                if loss <= 0.15:
                    continue
                agent_name = agent_entry.get("agent_name", "unknown")
                fidelity = agent_entry.get("knowledge_fidelity")
                tool_scores = agent_entry.get("tool_fidelity_scores", [])
                tool_detail = ""
                if tool_scores:
                    worst = min(tool_scores, key=lambda t: t.get("fidelity", 1.0))
                    tool_detail = f" Worst tool: {worst.get('tool_name', '?')} (fidelity={fmt(worst.get('fidelity'), 4)})"

                diagnoses.append({
                    "category": "Knowledge Fidelity Loss",
                    "root_cause": (
                        f"{short_name(agent_name)} lost {loss*100:.1f}% of tool-provided information. "
                        f"Agent output diverges from what tools returned.{tool_detail}"
                    ),
                    "why": (
                        f"Agent '{short_name(agent_name)}' received tool results but its reasoning "
                        f"dropped or distorted {loss*100:.1f}% of the information, introducing "
                        f"unsupported claims or omitting key evidence."
                    ),
                    "evidence": {
                        "agent": agent_name,
                        "span_id": "—",
                        "metric": f"knowledge_fidelity_loss = {fmt(loss, 4)}",
                        "source_file": "tools_knowledge_fidelity.json",
                    },
                    "severity": "high" if loss > 0.3 else "medium",
                    "confidence": "high",
                    "downstream": [
                        "Groundedness ↓",
                        "Consistency ↓",
                        "Feasibility ↓",
                    ],
                    "affected_layers": ["Tools", "Artifact"],
                    "impact_chain": [
                        (f"Agent: {short_name(agent_name)}", f"Fidelity loss = {loss*100:.1f}%", CHART_RED),
                        ("Groundedness", "Claims not backed by tool data", CHART_AMBER),
                        ("Reasoning Quality", "Reasoning built on distorted facts", CHART_AMBER),
                    ],
                })

    # ── Artifact-level root causes ────────────────────────────────────
    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        metrics = mas_report.get("metrics", {})
        aggregates = mas_report.get("aggregates", {})

        all_metrics = {}
        all_metrics.update(headline)
        all_metrics.update(metrics)
        all_metrics.update(aggregates)

        for key, entry in all_metrics.items():
            if not isinstance(entry, dict):
                continue
            flag = entry.get("flag", "")
            if flag not in _FLAG_IS_PROBLEM:
                continue
            score = entry.get("score")
            label = key.replace("mas_", "").replace("_", " ").title()

            why_text = _explain_metric_degradation(key, score, store)

            downstream = []
            if "groundedness" in key.lower() or "feasibility" in key.lower():
                downstream = ["Reasoning Quality ↓", "MAS Combined Score ↓"]
            elif "coherence" in key.lower() or "consistency" in key.lower():
                downstream = ["Global Reasoning ↓", "MAS Combined Score ↓"]
            elif "echo_chamber" in key.lower():
                downstream = ["Information Diversity ↓", "MAS Combined Score ↓"]
            elif "global_reasoning" in key.lower() or "entailment" in key.lower():
                downstream = ["MAS Combined Score ↓"]
            else:
                downstream = ["MAS Combined Score ↓"]

            diagnoses.append({
                "category": "Artifact Quality",
                "root_cause": f"{label} is {flag} ({fmt(score, 4)})",
                "why": why_text,
                "evidence": {
                    "agent": "—",
                    "span_id": "—",
                    "metric": f"{key} = {fmt(score, 4)} (flag: {flag})",
                    "source_file": "artifact_mas_scoring.json",
                },
                "severity": "critical" if flag == "critical" else "major",
                "confidence": "high",
                "downstream": downstream,
                "affected_layers": ["Artifact"],
                "impact_chain": [
                    (label, f"Score: {fmt(score, 4)} ({flag})", CHART_RED if flag == "critical" else CHART_AMBER),
                    ("MAS Combined Score", "Weighted composite degrades", CHART_AMBER),
                ],
            })

    # ── Per-agent reasoning root causes ───────────────────────────────
    if isinstance(per_agent, dict):
        agents_data = per_agent.get("agents", {})
        for agent_name, adata in agents_data.items():
            if not isinstance(adata, dict):
                continue
            ars = adata.get("agent_reasoning_score", {})
            score = ars.get("score")
            flag = ars.get("flag", "")
            if flag not in _FLAG_IS_PROBLEM:
                continue

            weaknesses = []
            for mk, mv in adata.get("metrics", {}).items():
                if isinstance(mv, dict) and mv.get("flag") in _FLAG_IS_PROBLEM:
                    weaknesses.append(f"{mk.replace('_', ' ').title()}: {fmt(mv.get('score'), 4)}")

            span_id = "—"
            for sid, info in cross_link_agents.items():
                if isinstance(info, dict) and info.get("agent") == agent_name:
                    span_id = sid
                    break

            diagnoses.append({
                "category": "Agent Reasoning",
                "root_cause": (
                    f"{short_name(agent_name)} reasoning score is {flag} ({fmt(score, 4)}). "
                    f"Weak dimensions: {'; '.join(weaknesses) if weaknesses else 'none identified'}"
                ),
                "why": (
                    f"Agent '{short_name(agent_name)}' produced reasoning with low quality in "
                    f"{len(weaknesses)} dimension(s). This degrades intra-agent quality and "
                    f"pulls down the overall MAS score."
                ),
                "evidence": {
                    "agent": agent_name,
                    "span_id": span_id,
                    "metric": f"agent_reasoning_score = {fmt(score, 4)}",
                    "source_file": "artifact_per_agent_scoring.json",
                },
                "severity": "critical" if flag == "critical" else "major",
                "confidence": "high",
                "downstream": ["Intra-Agent Quality ↓", "MAS Combined Score ↓"],
                "affected_layers": ["Artifact", "Agents"],
                "impact_chain": [
                    (short_name(agent_name), f"Score: {fmt(score, 4)}", CHART_RED if flag == "critical" else CHART_AMBER),
                    ("Intra-Agent Quality", "Mean per-agent score drops", CHART_AMBER),
                    ("MAS Combined Score", "Overall quality degrades", CHART_RED),
                ],
            })

    # ── Workflow root causes ──────────────────────────────────────────
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            cycle_count = session.get("cycle_count", 0)
            if cycle_count > 0:
                flow = session.get("execution_flow_str", "")
                diagnoses.append({
                    "category": "Workflow Loop",
                    "root_cause": (
                        f"{cycle_count} routing cycle(s) detected. Agents revisit previous "
                        f"steps without termination condition."
                    ),
                    "why": (
                        "The communication graph contains cycles that cause agents to "
                        "re-execute, consuming extra latency and tokens without producing "
                        "new information."
                    ),
                    "evidence": {
                        "agent": "—",
                        "span_id": "—",
                        "metric": f"cycle_count = {cycle_count}",
                        "source_file": "agents_loop_detection.json",
                        "execution_flow": flow[:120] if flow else "—",
                    },
                    "severity": "high",
                    "confidence": "high",
                    "downstream": [
                        "E2E Latency ↑",
                        "Token Cost ↑",
                        "Throughput ↓",
                    ],
                    "affected_layers": ["Agents", "Performance"],
                    "impact_chain": [
                        ("Workflow Routing", f"{cycle_count} cycle(s) detected", CHART_RED),
                        ("Latency", "Re-execution adds wall-clock time", CHART_AMBER),
                        ("Token Cost", "Duplicate LLM calls", CHART_AMBER),
                        ("Throughput", "Pipeline throughput drops", CHART_RED),
                    ],
                })

    # ── Latency hotspot root causes ───────────────────────────────────
    if isinstance(latency, dict):
        hotspots = latency.get("hotspots", [])
        for hs in hotspots:
            if not isinstance(hs, dict):
                continue
            agent = hs.get("agent", "unknown")
            dur = hs.get("duration_ms", 0)
            share = hs.get("critical_path_share", 0)
            if share < 0.6:
                continue

            span_id = "—"
            for sid, info in cross_link_agents.items():
                if isinstance(info, dict) and info.get("agent") == agent:
                    span_id = sid
                    break

            diagnoses.append({
                "category": "Latency Bottleneck",
                "root_cause": (
                    f"{short_name(agent)} consumes {share*100:.0f}% of the critical path "
                    f"({dur:,.0f}ms). This agent is the primary latency bottleneck."
                ),
                "why": (
                    f"Agent '{short_name(agent)}' has disproportionately high execution time "
                    f"relative to other agents, likely due to complex prompts, large context, "
                    f"or multiple LLM round-trips."
                ),
                "evidence": {
                    "agent": agent,
                    "span_id": span_id,
                    "metric": f"critical_path_share = {share:.2f}",
                    "source_file": "performance_latency.json",
                },
                "severity": "major",
                "confidence": "high",
                "downstream": ["E2E Latency ↑", "Throughput ↓"],
                "affected_layers": ["Performance"],
                "impact_chain": [
                    (short_name(agent), f"{dur:,.0f}ms ({share*100:.0f}% of path)", CHART_AMBER),
                    ("E2E Latency", "Pipeline completion delayed", CHART_RED),
                ],
            })

    return diagnoses


def _explain_metric_degradation(key: str, score, store: ResultStore) -> str:
    """Generate a WHY explanation for a specific metric's degradation."""
    key_l = key.lower()
    if "feasibility" in key_l:
        return (
            "Tool outputs contradict system constraints. The agents accepted tool results "
            "without validating them against the task requirements, leading to infeasible "
            "claims in the final output."
        )
    if "echo_chamber" in key_l:
        return (
            "Agents are producing highly similar outputs (low diversity). Multiple agents "
            "echo each other's content rather than contributing unique perspectives, "
            "reducing the value of the multi-agent pipeline."
        )
    if "groundedness" in key_l or "conclusion_groundedness" in key_l:
        return (
            "Agent conclusions contain claims not supported by their own reasoning steps. "
            "The agent introduced information in its final answer that was not derived from "
            "tool results or prior reasoning."
        )
    if "graph_coherence" in key_l or "entailment" in key_l:
        return (
            "The reasoning chain has disconnected or weakly-linked steps. The NLI-based "
            "entailment graph shows that reasoning steps do not logically follow from each "
            "other, indicating broken inference paths."
        )
    if "global_reasoning" in key_l:
        return (
            "Cross-agent reasoning aggregation failed. When combining all agents' reasoning "
            "steps into a global chain, the entailment structure collapses — indicating that "
            "individual agent contributions do not form a coherent collective argument."
        )
    if "consistency" in key_l:
        return (
            "Agent claims are not well-aligned with context facts or contain contradictions. "
            "The alignment between what agents claim and their supporting evidence is weak."
        )
    if "compliance" in key_l:
        return (
            "Agent claims violate system prompt directives. Agents are producing output that "
            "contradicts their own instruction constraints."
        )
    if "combined" in key_l or "overall" in key_l:
        return (
            "The overall MAS quality score is degraded because multiple sub-metrics are "
            "below threshold. See individual metric diagnoses for contributing factors."
        )
    return (
        f"Metric '{key.replace('_', ' ').title()}' scored below acceptable threshold. "
        f"Review the evaluation traces for specific failure patterns."
    )


# ── Cross-layer correlation analysis ─────────────────────────────────

def _build_cross_layer_correlations(
    diagnoses: list[dict],
    store: ResultStore,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Identify cross-layer causal relationships."""
    correlations: list[dict] = []

    has_tool_issues = any(d["category"] in ("Tool Failure", "Knowledge Fidelity Loss") for d in diagnoses)
    has_artifact_issues = any(d["category"] == "Artifact Quality" for d in diagnoses)
    has_workflow_issues = any(d["category"] == "Workflow Loop" for d in diagnoses)

    if has_tool_issues and has_artifact_issues:
        correlations.append({
            "chain": "Tools → Artifact",
            "description": (
                "Tool failures and knowledge fidelity loss are propagating into artifact quality. "
                "When tools return unreliable data or agents distort tool outputs, the reasoning "
                "quality metrics (groundedness, feasibility, consistency) degrade downstream."
            ),
            "impact": [
                ("Tool Failures / Fidelity Loss", "Root cause", CHART_RED),
                ("Groundedness", "Claims lack evidence support", CHART_AMBER),
                ("Reasoning Quality", "Built on distorted facts", CHART_AMBER),
                ("MAS Combined Score", "Final quality degrades", CHART_RED),
            ],
            "confidence": "high",
        })

    if has_workflow_issues:
        correlations.append({
            "chain": "Workflow → Performance",
            "description": (
                "Routing cycles are directly impacting performance metrics. Each cycle "
                "re-invokes agents and tools, multiplying latency and token consumption "
                "without producing new reasoning quality."
            ),
            "impact": [
                ("Routing Cycles", "Root cause", CHART_RED),
                ("E2E Latency", "Multiplied by cycle count", CHART_AMBER),
                ("Token Cost", "Duplicate LLM calls", CHART_AMBER),
                ("Throughput", "Effective throughput drops", CHART_RED),
            ],
            "confidence": "high",
        })

    if has_tool_issues and has_workflow_issues:
        correlations.append({
            "chain": "Tools → Artifact → Performance",
            "description": (
                "Full pipeline degradation: tool issues corrupt reasoning quality, while "
                "workflow loops amplify the cost. The combination produces low-quality output "
                "at high computational expense."
            ),
            "impact": [
                ("Tool Failures", "Unreliable data enters pipeline", CHART_RED),
                ("Artifact Quality", "Reasoning degrades", CHART_AMBER),
                ("Workflow Loops", "Re-execution amplifies cost", CHART_RED),
                ("Pipeline Efficiency", "High cost, low quality", CHART_RED),
            ],
            "confidence": "medium",
        })

    # Check for format→artifact correlation
    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate", 1.0) or 1.0
        if rate < thresholds.compliance_rate and has_artifact_issues:
            correlations.append({
                "chain": "Format → Artifact",
                "description": (
                    f"Format compliance failures ({rate*100:.1f}%) are degrading artifact quality. "
                    "When agents violate output format constraints, downstream parsing and "
                    "evaluation may produce inaccurate scores."
                ),
                "impact": [
                    ("Format Compliance", f"Rate: {rate*100:.1f}%", CHART_RED),
                    ("Artifact Scoring", "Parse errors / misinterpretation", CHART_AMBER),
                    ("MAS Score", "Evaluation accuracy compromised", CHART_RED),
                ],
                "confidence": "medium",
            })

    return correlations


def build_root_cause_analysis(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> tuple[list[dict], list[dict]]:
    """Build the root cause analysis section.

    Returns (diagnoses, cross_layer_correlations).
    """
    story.append(Paragraph("Root Cause Analysis", styles["section"]))
    story.append(Paragraph(
        "Each issue below explains WHY a metric is degraded, traces evidence to specific "
        "agents, spans, and tool calls, and maps the downstream impact across layers.",
        styles["body"],
    ))
    story.append(Spacer(1, 10))

    diagnoses = _build_diagnoses(store, thresholds)
    correlations = _build_cross_layer_correlations(diagnoses, store, thresholds)

    if not diagnoses:
        story.append(Paragraph(
            "No root causes identified. All metrics are within acceptable thresholds.",
            styles["body"],
        ))
        story.append(PageBreak())
        return [], []

    # Sort by severity
    sev_order = {"critical": 0, "high": 1, "major": 2, "medium": 3, "minor": 4}
    diagnoses.sort(key=lambda d: sev_order.get(d.get("severity", "minor"), 4))

    for idx, diag in enumerate(diagnoses, 1):
        severity = diag.get("severity", "medium")
        sev_color = SEVERITY_HEX.get(severity, "#5A6472")
        if severity in ("high", "critical"):
            sev_color = CHART_RED

        story.append(Paragraph(
            f'<b>RCA-{idx}</b>  <font color="{sev_color}">[{severity.upper()}]</font>  '
            f'<font color="{CHART_ORANGE}">{diag["category"]}</font>',
            styles["body_bold"],
        ))
        story.append(Spacer(1, 4))

        # Root cause and WHY
        story.extend(render_grid([
            ("Root Cause", diag["root_cause"]),
            ("Why", diag["why"]),
        ], styles))

        # Evidence block
        ev = diag.get("evidence", {})
        evidence_items = []
        if ev.get("agent") and ev["agent"] != "—":
            evidence_items.append(("Agent", short_name(ev["agent"])))
        if ev.get("span_id") and ev["span_id"] != "—":
            evidence_items.append(("Span ID", ev["span_id"]))
        if ev.get("tool_call_id") and ev["tool_call_id"] != "—":
            evidence_items.append(("Tool Call", ev["tool_call_id"]))
        if ev.get("metric"):
            evidence_items.append(("Metric", ev["metric"]))
        if ev.get("source_file"):
            evidence_items.append(("Source", ev["source_file"]))
        if ev.get("execution_flow") and ev["execution_flow"] != "—":
            evidence_items.append(("Execution Flow", ev["execution_flow"]))

        evidence_items.append(("Confidence", diag.get("confidence", "medium").upper()))

        if evidence_items:
            story.append(Paragraph("Evidence", styles["subsection"]))
            story.extend(render_grid(evidence_items, styles))

        # Impact assessment
        downstream = diag.get("downstream", [])
        if downstream:
            story.append(Paragraph("Impact Assessment", styles["subsection"]))
            story.extend(render_grid([
                ("Severity", f'<font color="{sev_color}">{severity.upper()}</font>'),
                ("Affected Layers", ", ".join(diag.get("affected_layers", []))),
                ("Downstream Effects", " → ".join(downstream)),
            ], styles))

        # Impact chain visualization
        chain = diag.get("impact_chain", [])
        if chain:
            story.extend(render_impact_chain(chain, styles))

        story.append(Spacer(1, 8))

    # ── Cross-Layer Correlations ──────────────────────────────────────
    if correlations:
        story.append(Paragraph("Cross-Layer Correlation Analysis", styles["section"]))
        story.append(Paragraph(
            "The following causal relationships connect issues across multiple layers. "
            "Fixing upstream root causes will resolve downstream symptoms.",
            styles["body"],
        ))
        story.append(Spacer(1, 8))

        for corr in correlations:
            story.append(Paragraph(
                f'<font color="{CHART_ORANGE}"><b>{corr["chain"]}</b></font>  '
                f'[Confidence: {corr["confidence"].upper()}]',
                styles["body_bold"],
            ))
            story.append(Paragraph(corr["description"], styles["body"]))
            story.append(Spacer(1, 4))
            story.extend(render_impact_chain(corr["impact"], styles))
            story.append(Spacer(1, 8))

    story.append(PageBreak())
    return diagnoses, correlations
