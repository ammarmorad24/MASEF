"""Prioritised Engineering Recommendations section.

All recommendations are deterministic IF/THEN rules based on dynamic
thresholds loaded from the MASEF configuration. Each recommendation
includes specific engineering actions (not vague suggestions), impact
propagation chains, and estimated improvement potential.

Supports both new-format (artifact_mas_scoring.json) and legacy
(roscoe.json) data sources.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_impact_chain,
    CHART_RED,
    CHART_AMBER,
    CHART_GREEN,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_FLAG_IS_PROBLEM = {"critical", "warning"}


def _build_rules(
    store: ResultStore,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Evaluate all deterministic rules against the store data."""
    recommendations: list[dict] = []

    # ── 1. Format Compliance ───────────────────────────────────────────
    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate")
        violations = compliance.get("violations", [])
        if rate is not None and rate < thresholds.compliance_rate:
            violated_steps = []
            for v in violations:
                if isinstance(v, dict):
                    step = v.get("step", "?")
                    agent = short_name(v.get("agent", "unknown"))
                    detail = v.get("detail", "")
                    violated_steps.append(f"Step {step} ({agent}): {detail}")
            violated_str = "; ".join(violated_steps[:3])

            recommendations.append({
                "priority": "critical" if rate < 0.5 else "major",
                "recommendation": (
                    f"Format Compliance dropped to {rate * 100:.1f}%. "
                    "Likely Action: Inspect output parser parameters in the Verifier and Problem Solver agents. "
                    "Ensure prompt templates strictly mandate JSON schema delimiters."
                ),
                "affected_layer": "Artifact & Agents",
                "affected_component": "Format Compliance",
                "evidence": f"format_compliance.json → overall_compliance_rate = {fmt(rate * 100, 1)}%",
                "confidence": "high",
                "impact_propagation": "Fixing Format Compliance is expected to restore validation reliability for Verifier, Problem Solver, and Overall RQS.",
                "trace_reference": f"Violations detected at: {violated_str}" if violated_str else "—",
            })

    # ── 2. Artifact Quality (new format OR roscoe.json) ────────────────
    mas_report = store.load("artifact_mas_scoring")
    roscoe = store.load("roscoe")

    # Build a unified score/flag dict from whichever source is available
    score_flags: dict[str, tuple[float, str]] = {}

    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        for key, entry in headline.items():
            if isinstance(entry, dict):
                score = entry.get("score")
                flag = entry.get("flag", "")
                if score is not None:
                    score_flags[key] = (score, flag)
    elif isinstance(roscoe, dict):
        scores = roscoe.get("scores", {})
        flags = roscoe.get("mas_scores_flags", {})
        for key, score in scores.items():
            if isinstance(score, (int, float)):
                flag_key = key.replace("mas_", "")
                flag = flags.get(flag_key, "")
                score_flags[key] = (score, flag)

    source_file = "artifact_mas_scoring.json" if isinstance(mas_report, dict) else "roscoe.json"

    for key, (score, flag) in score_flags.items():
        label = key.replace("mas_", "").replace("_", " ").title()

        # ONLY generate recommendations for metrics with problem flags
        if flag not in _FLAG_IS_PROBLEM:
            continue

        if "groundedness" in key.lower():
            recommendations.append({
                "priority": "critical" if score < thresholds.critical_below else "major",
                "recommendation": (
                    f"Groundedness is sub-optimal ({fmt(score, 4)}, flag: {flag}). "
                    "Likely Action: Review retrieval evidence supplied to Code Executor / Reasoner. "
                    "Inspect unsupported claims introduced immediately after tool execution."
                ),
                "affected_layer": "Artifact",
                "affected_component": label,
                "evidence": f"{source_file} → {key} = {fmt(score, 4)} (flag: {flag})",
                "confidence": "high",
                "impact_propagation": "Improving Groundedness will directly reduce hallucination rates and increase downstream Verifier confidence.",
                "trace_reference": "Check artifact_layer_traces.json for unsupported reasoning nodes.",
            })
        elif "consistency" in key.lower():
            recommendations.append({
                "priority": "major",
                "recommendation": (
                    f"Cross-Agent Consistency dropped to {fmt(score, 4)} (flag: {flag}). "
                    "Likely Action: Inspect contradiction threshold in the consensus protocol. "
                    "Review message exchange logs between conflicting agents."
                ),
                "affected_layer": "Artifact",
                "affected_component": label,
                "evidence": f"{source_file} → {key} = {fmt(score, 4)} (flag: {flag})",
                "confidence": "high",
                "impact_propagation": "Fixing Consistency is expected to align Agent consensus outputs and stabilize Overall Pipeline status.",
                "trace_reference": "Check agents_layer_traces.json for conflicting responses.",
            })
        elif "graph_coherence" in key.lower():
            recommendations.append({
                "priority": "critical" if score < thresholds.critical_below else "major",
                "recommendation": (
                    f"Graph Coherence is {flag} ({fmt(score, 4)}). "
                    "Likely Action: Review the reasoning chain structure. "
                    "Check for disconnected reasoning nodes or broken inference paths between agents."
                ),
                "affected_layer": "Artifact",
                "affected_component": label,
                "evidence": f"{source_file} → {key} = {fmt(score, 4)} (flag: {flag})",
                "confidence": "high",
                "impact_propagation": "Restoring Graph Coherence improves reasoning chain interpretability and overall MAS reasoning quality.",
                "trace_reference": "Check artifact_layer_traces.json for reasoning graph topology.",
            })
        elif "global_reasoning" in key.lower():
            recommendations.append({
                "priority": "critical" if score < thresholds.critical_below else "major",
                "recommendation": (
                    f"Global Reasoning is {flag} ({fmt(score, 4)}). "
                    "Likely Action: Review system-level prompt orchestration. "
                    "Inspect whether agent outputs are properly aggregated in the final synthesis step."
                ),
                "affected_layer": "Artifact",
                "affected_component": label,
                "evidence": f"{source_file} → {key} = {fmt(score, 4)} (flag: {flag})",
                "confidence": "high",
                "impact_propagation": "Improving Global Reasoning restores the final synthesis quality and end-to-end reasoning score.",
                "trace_reference": "Check artifact_layer_traces.json for the final aggregation step.",
            })
        else:
            # Generic recommendation for any other flagged metric
            recommendations.append({
                "priority": "major",
                "recommendation": (
                    f"{label} is {flag} ({fmt(score, 4)}). "
                    f"Likely Action: Review the evaluation pipeline configuration and agent prompts "
                    f"to identify upstream causes of {label.lower()} degradation."
                ),
                "affected_layer": "Artifact",
                "affected_component": label,
                "evidence": f"{source_file} → {key} = {fmt(score, 4)} (flag: {flag})",
                "confidence": "medium",
                "impact_propagation": f"Improving {label} may restore downstream pipeline quality.",
                "trace_reference": "—",
            })

    # ── 3. Per-Agent Reasoning Score ───────────────────────────────────
    per_agent = store.load("artifact_per_agent_scoring")
    if isinstance(per_agent, dict):
        agents_data = per_agent.get("agents", {})
        for agent_name, adata in agents_data.items():
            if not isinstance(adata, dict):
                continue
            ars = adata.get("agent_reasoning_score", {})
            score = ars.get("score")
            flag = ars.get("flag", "")
            if flag in _FLAG_IS_PROBLEM and score is not None:
                sn = short_name(agent_name)
                recommendations.append({
                    "priority": "critical" if score < thresholds.critical_below else "major",
                    "recommendation": (
                        f"Reasoning score for '{sn}' is {flag} ({fmt(score, 4)}). "
                        f"Likely Action: Adjust system prompt instructions for '{sn}' to require step-by-step cognitive reasoning."
                    ),
                    "affected_layer": "Artifact",
                    "affected_component": sn,
                    "evidence": f"artifact_per_agent_scoring.json → {agent_name} = {fmt(score, 4)} (flag: {flag})",
                    "confidence": "high",
                    "impact_propagation": f"Upgrading '{sn}' reasoning will resolve downstream dependency blocks in the Planner/Verifier layers.",
                    "trace_reference": "Inspect agent reasoning chains under agents_layer_traces.json.",
                })

    # ── 4. Tool Execution Failures ─────────────────────────────────────
    traces = store.load("tools_layer_traces")
    if isinstance(traces, dict):
        sessions = traces.get("sessions", [])
        all_invocations: list[dict] = []
        for sess in sessions:
            if isinstance(sess, dict):
                all_invocations.extend(sess.get("invocations", []))

        if all_invocations:
            tool_stats: dict[str, dict] = {}
            for inv in all_invocations:
                tname = inv.get("tool_name", "unknown")
                status = inv.get("status", "unknown")
                entry = tool_stats.setdefault(tname, {"total": 0, "fail": 0, "steps": []})
                entry["total"] += 1
                if status in ("error", "fail", "failed", "timeout"):
                    entry["fail"] += 1
                    step = inv.get("step")
                    if step is not None:
                        entry["steps"].append(f"Step {step}")

            for tname, stats in tool_stats.items():
                total = stats["total"]
                fail_rate = stats["fail"] / total if total > 0 else 0.0
                if fail_rate > thresholds.tool_failure_rate:
                    steps_str = ", ".join(stats["steps"][:3])
                    recommendations.append({
                        "priority": "critical" if fail_rate > 0.5 else "major",
                        "recommendation": (
                            f"Tool '{tname}' failure rate is {fail_rate:.1%}. "
                            f"Likely Action: Inspect input parameter schemas for '{tname}'. "
                            "Check for unhandled exceptions and timeouts in tool logs."
                        ),
                        "affected_layer": "Tools",
                        "affected_component": tname,
                        "evidence": f"tools_layer_traces.json → {stats['fail']}/{total} invocations failed",
                        "confidence": "high",
                        "impact_propagation": f"Resolving '{tname}' stability prevents downstream agent context dilution and hallucinated fallback data.",
                        "trace_reference": f"Failures detected at: {steps_str}" if steps_str else "—",
                    })

        # Uninvoked tools
        total_tools = traces.get("total_tools", 0)
        invoked = traces.get("total_invoked_tools", 0)
        if total_tools > 0 and invoked < total_tools:
            profiles = traces.get("tool_profiles", {})
            uninvoked_names = [
                name for name, p in profiles.items()
                if isinstance(p, dict) and not p.get("invoked", True)
            ]
            uninvoked_str = ", ".join(uninvoked_names[:3]) if uninvoked_names else f"{total_tools - invoked} tool(s)"
            recommendations.append({
                "priority": "minor",
                "recommendation": (
                    f"Uninvoked tools detected: {uninvoked_str}. "
                    "Consider removing unused tool definitions to reduce agent context noise."
                ),
                "affected_layer": "Tools",
                "affected_component": "Tool Registry",
                "evidence": f"tools_layer_traces.json → {invoked}/{total_tools} tools invoked",
                "confidence": "high",
                "impact_propagation": "Removing unused tools reduces prompt token consumption and eliminates agent confusion.",
                "trace_reference": "—",
            })

    # ── 5. Routing Loops ───────────────────────────────────────────────
    loops = store.load("agents_loop_detection")
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            cycle_count = session.get("cycle_count", 0)
            if cycle_count > 0:
                total_handoffs = session.get("total_handoffs", 0)
                flow = session.get("execution_flow_str", "")
                recommendations.append({
                    "priority": "major",
                    "recommendation": (
                        f"Workflow loop cycle detected ({cycle_count} cycle(s) in {total_handoffs} handoffs). "
                        "Engineering Actions: "
                        "1) Add max_handoffs=5 parameter to the orchestrator's routing config. "
                        "2) Add termination condition: if critic score >= threshold, route to terminal agent. "
                        "3) Cache duplicate tool calls to avoid re-executing identical queries. "
                        "4) Consider removing redundant writer→critic cycle if revision count is capped."
                    ),
                    "affected_layer": "Workflow",
                    "affected_component": "Routing Coordinator",
                    "evidence": f"agents_loop_detection.json → cycle_count = {cycle_count}, handoffs = {total_handoffs}",
                    "confidence": "high",
                    "impact_propagation": "Breaking loops immediately restores E2E Latency, throughput, and reduces token costs.",
                    "trace_reference": f"Execution flow: {flow[:80]}..." if flow else "—",
                    "engineering_actions": [
                        "Add max_handoffs=5 to routing configuration",
                        "Add termination condition on critic approval score",
                        "Cache duplicate tool calls (dedup by arguments hash)",
                        "Remove redundant revision cycles if quality is sufficient",
                    ],
                })

    # ── 6. Knowledge Fidelity Loss ────────────────────────────────────
    kf = store.load("tools_knowledge_fidelity")
    if isinstance(kf, dict):
        session = kf.get("session_results", {})
        if isinstance(session, dict):
            for agent_entry in session.get("per_agent_fidelity_loss", []):
                if not isinstance(agent_entry, dict):
                    continue
                loss = agent_entry.get("fidelity_loss", 0)
                if loss <= 0.2:
                    continue
                agent_name = agent_entry.get("agent_name", "unknown")
                sn = short_name(agent_name)
                recommendations.append({
                    "priority": "critical" if loss > 0.3 else "major",
                    "recommendation": (
                        f"Knowledge fidelity loss for '{sn}' is {loss*100:.1f}%. "
                        "Engineering Actions: "
                        f"1) Add explicit grounding instructions to '{sn}' system prompt: "
                        "'Base your response only on the tool outputs provided.' "
                        "2) Reduce context window noise by filtering irrelevant tool results. "
                        "3) Add a post-processing validation step that checks agent output against tool data."
                    ),
                    "affected_layer": "Tools → Artifact",
                    "affected_component": sn,
                    "evidence": f"tools_knowledge_fidelity.json → fidelity_loss = {fmt(loss, 4)}",
                    "confidence": "high",
                    "impact_propagation": f"Restoring '{sn}' fidelity will improve groundedness and downstream reasoning quality.",
                    "trace_reference": "—",
                    "engineering_actions": [
                        f"Add grounding constraint to {sn} system prompt",
                        "Filter irrelevant tool results from agent context",
                        "Add post-hoc fidelity validation step",
                    ],
                })

    # ── 7. Echo Chamber ───────────────────────────────────────────────
    if isinstance(mas_report, dict):
        metrics = mas_report.get("metrics", {})
        echo = metrics.get("echo_chamber_score", {})
        if isinstance(echo, dict) and echo.get("flag") in _FLAG_IS_PROBLEM:
            score = echo.get("score", 0)
            recommendations.append({
                "priority": "major",
                "recommendation": (
                    f"Echo chamber score is low ({fmt(score, 4)}): agents are copying each other. "
                    "Engineering Actions: "
                    "1) Differentiate agent system prompts with distinct perspectives/roles. "
                    "2) Reduce information sharing between parallel agents. "
                    "3) Add diversity constraints: 'Provide a unique angle not covered by other agents.'"
                ),
                "affected_layer": "Artifact",
                "affected_component": "Inter-Agent Diversity",
                "evidence": f"artifact_mas_scoring.json → echo_chamber_score = {fmt(score, 4)}",
                "confidence": "high",
                "impact_propagation": "Improving diversity increases the value of multi-agent collaboration.",
                "trace_reference": "—",
                "engineering_actions": [
                    "Differentiate agent system prompts with distinct roles",
                    "Reduce cross-agent information leakage",
                    "Add diversity instruction to agent prompts",
                ],
            })

    # ── 8. Coalition Risk ─────────────────────────────────────────────
    coalition = store.load("agents_coalition_detection")
    if isinstance(coalition, dict):
        sessions = coalition.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            risk = session.get("risk_summary", {})
            if risk.get("risk_level") in ("high", "critical"):
                recommendations.append({
                    "priority": "major",
                    "recommendation": (
                        f"Coalition risk level is {risk.get('risk_level', 'high').upper()}. "
                        "Engineering Actions: "
                        "1) Review private communication channels between agents. "
                        "2) Add information transparency: route all messages through the orchestrator. "
                        "3) Monitor information asymmetry (Gini coefficient) and flag imbalances."
                    ),
                    "affected_layer": "Agents",
                    "affected_component": "Coalition Risk",
                    "evidence": f"agents_coalition_detection.json → risk_level = {risk.get('risk_level')}",
                    "confidence": "medium",
                    "impact_propagation": "Reducing coalition risk improves output trustworthiness.",
                    "trace_reference": "—",
                    "engineering_actions": [
                        "Audit private communication channels",
                        "Route messages through orchestrator for transparency",
                        "Monitor Gini coefficient for information asymmetry",
                    ],
                })

    # ── 9. Latency Hotspots ───────────────────────────────────────────
    latency = store.load("performance_latency")
    if isinstance(latency, dict):
        hotspots = latency.get("hotspots", [])
        for hs in hotspots:
            if not isinstance(hs, dict):
                continue
            share = hs.get("critical_path_share", 0)
            if share < 0.8:
                continue
            agent = hs.get("agent", "unknown")
            sn = short_name(agent)
            dur = hs.get("duration_ms", 0)
            recommendations.append({
                "priority": "major",
                "recommendation": (
                    f"'{sn}' is a latency bottleneck ({dur:,.0f}ms, {share*100:.0f}% of critical path). "
                    "Engineering Actions: "
                    f"1) Optimize '{sn}' system prompt to reduce token count. "
                    "2) Consider a faster/smaller model for this agent if quality allows. "
                    "3) Parallelize sub-tasks within this agent where possible. "
                    "4) Add response caching for repeated inputs."
                ),
                "affected_layer": "Performance",
                "affected_component": sn,
                "evidence": f"performance_latency.json → critical_path_share = {share:.2f}",
                "confidence": "high",
                "impact_propagation": f"Reducing '{sn}' latency directly improves E2E pipeline time.",
                "trace_reference": f"Duration: {dur:,.0f}ms",
                "engineering_actions": [
                    f"Optimize {sn} system prompt length",
                    "Consider faster model for this agent",
                    "Parallelize sub-tasks within this agent",
                    "Add response caching",
                ],
            })

    return recommendations


_PRIORITY_ORDER = {"critical": 0, "major": 1, "minor": 2}


def build_recommendations(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Build prioritised recommendations. Returns sorted recommendations."""
    story.append(Paragraph("Prioritised Engineering Recommendations", styles["section"]))
    story.append(Paragraph(
        "Recommendations are derived from the metric threshold configuration "
        "currently used by MASEF. Threshold values are loaded dynamically "
        "from the evaluation configuration. Only metrics with problem flags "
        "(critical, warning) generate recommendations.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    recommendations = _build_rules(store, thresholds)

    if not recommendations:
        story.append(Paragraph(
            "No recommendations triggered. All evaluated metrics are "
            "within acceptable thresholds.",
            styles["body"],
        ))
        story.append(PageBreak())
        return []

    recommendations.sort(key=lambda r: _PRIORITY_ORDER.get(r.get("priority", "minor"), 2))

    for idx, rec in enumerate(recommendations, 1):
        priority = rec.get("priority", "minor").upper()
        colour = {"CRITICAL": CHART_RED, "MAJOR": CHART_AMBER, "MINOR": "#5A6472"}.get(priority, "#5A6472")

        story.append(Paragraph(
            f'<b>#{idx}</b>  <font color="{colour}">[{priority}]</font>',
            styles["body_bold"],
        ))

        items = [
            ("Recommendation", rec["recommendation"]),
            ("Affected Layer → Component", f"{rec.get('affected_layer')} → {rec.get('affected_component')}"),
            ("Grounding Evidence", rec.get("evidence", "—")),
            ("Trace Reference", rec.get("trace_reference", "—")),
            ("Downstream Impact", rec.get("impact_propagation", "—")),
            ("Confidence", rec.get("confidence", "medium").upper()),
        ]
        story.extend(render_grid(items, styles))

        # Engineering actions list
        actions = rec.get("engineering_actions", [])
        if actions:
            story.append(Paragraph("Specific Engineering Actions:", styles["body_bold"]))
            for i, action in enumerate(actions[:3], 1):
                story.append(Paragraph(f"  {i}. {action}", styles["body"]))

        story.append(Spacer(1, 8))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return recommendations
