"""Layer Diagnostics section — dynamically generated from manifest.json.

For each layer listed in the manifest, this module generates a diagnostic
sub-section including: overall status, key metrics, detected issues,
evidence, and suggested improvements.

The report does not assume a fixed number of layers.  If MASEF gains a
Memory Layer or Safety Layer in the future, it will appear automatically
as long as it is listed in the manifest and has corresponding output files.

IMPORTANT: This module supports both the new-format artifact files
(artifact_mas_scoring.json, artifact_per_agent_scoring.json) and the
legacy format (roscoe.json with scores + mas_scores_flags).
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_df,
    evidence_block,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


# ── Flag → severity mapping ────────────────────────────────────────────
# Only flags that indicate actual problems should produce issues.
# "excellent", "good" → no issue.  "critical", "warning" → yes.

_FLAG_TO_SEVERITY = {
    "critical": "critical",
    "warning": "major",
    "moderate": None,       # moderate is not an issue — it's borderline
    "good": None,
    "excellent": None,
}

_FLAG_IS_PROBLEM = {"critical", "warning"}


# ── Layer data loaders ─────────────────────────────────────────────────

def _diagnose_artifact(store: ResultStore, thresholds: DiagnosticThresholds, styles: dict) -> tuple[list, str, list]:
    """Diagnose the Artifact layer. Returns (flowables, status, issues).

    Supports:
      - New format:  artifact_mas_scoring.json + artifact_per_agent_scoring.json
      - Legacy format: roscoe.json (scores dict + mas_scores_flags dict)
    """
    flowables: list = []
    issues: list[dict] = []
    metrics_found = 0
    overall_score = None

    # ── Try new-format files first ─────────────────────────────────────
    mas_report = store.load("artifact_mas_scoring")
    per_agent = store.load("artifact_per_agent_scoring")

    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        if headline:
            flowables.append(Paragraph("MAS Reasoning Quality", styles["subsection"]))
            items = []
            for key, entry in headline.items():
                if not isinstance(entry, dict):
                    continue
                label = key.replace("_", " ").replace("mas ", "").title()
                score = entry.get("score")
                flag = entry.get("flag", "")
                items.append((label, f"{fmt(score, 4)} ({flag})"))
                metrics_found += 1
                if "overall" in key.lower() or "composite" in key.lower() or "combined" in key.lower():
                    overall_score = score

                # STRICT: Only flag-indicated problems become issues
                if flag in _FLAG_IS_PROBLEM:
                    issues.append({
                        "component": f"Artifact: {label}",
                        "issue": f"{label} scored {fmt(score, 4)} (flag: {flag})",
                        "severity": _FLAG_TO_SEVERITY.get(flag, "major"),
                        "evidence": f"artifact_mas_scoring.json → headline → {key} = {fmt(score, 4)}",
                        "confidence": "high",
                    })
            flowables.extend(render_grid(items, styles))

    elif (roscoe := store.load("roscoe")) and isinstance(roscoe, dict):
        # ── Legacy roscoe.json fallback ────────────────────────────────
        scores = roscoe.get("scores", {})
        flags = roscoe.get("mas_scores_flags", {})

        if scores:
            flowables.append(Paragraph("MAS Reasoning Quality (ROSCOE)", styles["subsection"]))

            # Separate strengths from weaknesses
            strength_items = []
            weakness_items = []

            for key, score in scores.items():
                if not isinstance(score, (int, float)):
                    continue
                label = key.replace("mas_", "").replace("_", " ").title()
                flag_key = key.replace("mas_", "")
                flag = flags.get(flag_key, "")

                metrics_found += 1
                if "combined" in key.lower():
                    overall_score = score

                item = (label, f"{fmt(score, 4)} ({flag})")

                # Route to strengths or weaknesses based on flag
                if flag in _FLAG_IS_PROBLEM:
                    weakness_items.append(item)
                    issues.append({
                        "component": f"Artifact: {label}",
                        "issue": f"{label} scored {fmt(score, 4)} — below acceptable threshold",
                        "severity": _FLAG_TO_SEVERITY.get(flag, "major"),
                        "evidence": f"roscoe.json → scores → {key} = {fmt(score, 4)} (flag: {flag})",
                        "confidence": "high",
                    })
                else:
                    strength_items.append(item)

            # Show strengths first, then weaknesses
            if strength_items:
                flowables.append(Paragraph("Strengths", styles["subsection"]))
                flowables.extend(render_grid(strength_items, styles))
            if weakness_items:
                flowables.append(Paragraph("Issues Detected (Below Threshold)", styles["subsection"]))
                flowables.extend(render_grid(weakness_items, styles))
            elif strength_items:
                flowables.append(Paragraph(
                    "No artifact-level issues detected. All metrics are within acceptable thresholds.",
                    styles["body"],
                ))

    # ── Per-agent reasoning scores (new format) ────────────────────────
    if isinstance(per_agent, dict):
        agents_data = per_agent.get("agents", {})
        if agents_data:
            flowables.append(Paragraph("Per-Agent Reasoning Scores", styles["subsection"]))
            for agent_name, adata in agents_data.items():
                if not isinstance(adata, dict):
                    continue
                ars = adata.get("agent_reasoning_score", {})
                score = ars.get("score")
                flag = ars.get("flag", "")
                sn = short_name(agent_name)
                flowables.extend(render_grid([
                    (sn, f"{fmt(score, 4)} ({flag})"),
                ], styles))
                metrics_found += 1

                if flag in _FLAG_IS_PROBLEM:
                    issues.append({
                        "component": f"Agent: {sn}",
                        "issue": f"Reasoning quality for '{sn}' is {flag} ({fmt(score, 4)})",
                        "severity": _FLAG_TO_SEVERITY.get(flag, "major"),
                        "evidence": f"artifact_per_agent_scoring.json → agents → {agent_name}",
                        "confidence": "high",
                    })

    # ── Per-agent faithfulness (legacy roscoe) ──────────────────────────
    elif isinstance(roscoe, dict) if 'roscoe' not in dir() else isinstance(store.load("roscoe"), dict):
        roscoe_data = store.load("roscoe")
        if isinstance(roscoe_data, dict):
            mas_detail = roscoe_data.get("mas_detail", {})
            paf = mas_detail.get("per_agent_faithfulness", {})
            if paf:
                flowables.append(Paragraph("Per-Agent Faithfulness (ROSCOE)", styles["subsection"]))
                for agent_name, scores_data in paf.items():
                    if not isinstance(scores_data, dict):
                        continue
                    sn = short_name(agent_name)
                    faith = scores_data.get("faithfulness")
                    info = scores_data.get("informativeness")
                    flowables.extend(render_grid([
                        (f"{sn} Faithfulness", fmt(faith, 4)),
                        (f"{sn} Informativeness", fmt(info, 4)),
                    ], styles))
                    metrics_found += 2

    # ── Format Compliance ──────────────────────────────────────────────
    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate")
        violations = compliance.get("violations", [])
        if rate is not None:
            metrics_found += 1
            flowables.append(Paragraph("Format Compliance", styles["subsection"]))
            flowables.extend(render_grid([
                ("Format Compliance Rate", f"{fmt(rate * 100, 1)}%"),
                ("Directives Found", str(compliance.get("directives_found", 0))),
            ], styles))

            if rate < thresholds.compliance_rate:
                violated_agents = []
                for v in violations:
                    if isinstance(v, dict):
                        step = v.get("step", "?")
                        agent = short_name(v.get("agent", "unknown"))
                        detail = v.get("detail", "")
                        violated_agents.append(f"Step {step} ({agent}): {detail}")
                violated_str = "; ".join(violated_agents[:3])

                issues.append({
                    "component": "Format Compliance",
                    "issue": f"Compliance rate {fmt(rate * 100, 1)}% is below threshold ({thresholds.compliance_rate * 100:.0f}%)",
                    "severity": "critical" if rate < 0.5 else "major",
                    "evidence": f"format_compliance.json → rate = {fmt(rate * 100, 1)}%. Violations: {violated_str}",
                    "confidence": "high",
                })
            elif violations:
                # Show violations as minor observations even if rate passes threshold
                violated_agents = []
                for v in violations:
                    if isinstance(v, dict):
                        step = v.get("step", "?")
                        agent = short_name(v.get("agent", "unknown"))
                        severity_v = v.get("severity", "warning")
                        detail = v.get("detail", "")
                        violated_agents.append(f"Step {step} ({agent}): {detail}")

                if violated_agents:
                    flowables.append(Paragraph("Format Violations (Non-Critical)", styles["subsection"]))
                    for va in violated_agents[:5]:
                        flowables.append(Paragraph(f"• {va}", styles["body"]))
                    flowables.append(Spacer(1, 4))

    # ── Determine overall layer status ─────────────────────────────────
    if overall_score is not None:
        status = thresholds.traffic_light(overall_score)
    elif issues:
        has_critical = any(i["severity"] == "critical" for i in issues)
        status = "critical" if has_critical else "moderate"
    elif metrics_found > 0:
        status = "healthy"
    else:
        status = "unknown"

    return flowables, status, issues


def _diagnose_performance(store: ResultStore, thresholds: DiagnosticThresholds, styles: dict) -> tuple[list, str, list]:
    """Diagnose the Performance layer."""
    flowables: list = []
    issues: list[dict] = []

    latency = store.load("performance_latency")
    cost = store.load("performance_cost_analysis")
    throughput = store.load("performance_throughput")
    metrics_found = 0

    if isinstance(latency, dict):
        e2e = latency.get("e2e_latency_ms")
        parallelism = latency.get("parallelism_ratio")
        flowables.append(Paragraph("Latency", styles["subsection"]))
        flowables.extend(render_grid([
            ("E2E Latency", f"{fmt(e2e, 0)} ms"),
            ("Parallelism Ratio", fmt(parallelism)),
        ], styles))
        metrics_found += 2

        # Check for hotspots
        hotspots = latency.get("hotspots", [])
        if hotspots:
            flowables.append(Paragraph("Latency Hotspots", styles["subsection"]))
            for hs in hotspots[:3]:
                if isinstance(hs, dict):
                    flowables.extend(render_grid([
                        ("Agent", short_name(hs.get("agent", "unknown"))),
                        ("Latency", f"{fmt(hs.get('latency_ms'), 0)} ms"),
                        ("% of Total", f"{fmt(hs.get('pct_total', 0) * 100, 1)}%"),
                    ], styles))

    if isinstance(cost, dict):
        total = cost.get("total_tokens", {})
        flowables.append(Paragraph("Token Consumption", styles["subsection"]))
        flowables.extend(render_grid([
            ("Total Tokens", fmt(total.get("total"))),
            ("Reasoning Tokens Ratio", fmt(cost.get("reasoning_token_ratio"))),
        ], styles))
        metrics_found += 2

    if isinstance(throughput, dict):
        flowables.append(Paragraph("Throughput", styles["subsection"]))
        flowables.extend(render_grid([
            ("Requests/sec", fmt(throughput.get("requests_per_second"), 3)),
            ("Tokens/sec", fmt(throughput.get("tokens_per_second"), 1)),
        ], styles))
        metrics_found += 2

    status = "healthy" if metrics_found > 0 else "unknown"
    return flowables, status, issues


def _diagnose_agents_layer(store: ResultStore, thresholds: DiagnosticThresholds, styles: dict) -> tuple[list, str, list]:
    """Diagnose the Agents layer."""
    flowables: list = []
    issues: list[dict] = []
    traces = store.load("agents_layer_traces")
    metrics_found = 0

    if isinstance(traces, dict):
        total_sessions = traces.get("total_sessions", 0)
        entry_point = traces.get("entry_point", "—")
        terminal = traces.get("terminal_agents", [])
        agent_profiles = traces.get("agent_profiles", {})

        flowables.append(Paragraph("Agent Layer Overview", styles["subsection"]))
        flowables.extend(render_grid([
            ("Total Sessions", str(total_sessions)),
            ("Entry Point", short_name(entry_point) if entry_point else "—"),
            ("Terminal Agents", ", ".join(short_name(a) for a in terminal) if terminal else "—"),
            ("Agents Registered", str(len(agent_profiles))),
        ], styles))
        metrics_found += 4

    # ── Plan Adherence ────────────────────────────────────────────────
    plan = store.load("agents_plan_adherence")
    if isinstance(plan, dict):
        sessions = plan.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            adherence = session.get("adherence_score")
            conformant = session.get("is_fully_conformant", False)
            unexpected = session.get("unexpected_count", 0)
            flowables.append(Paragraph("Plan Adherence", styles["subsection"]))
            flowables.extend(render_grid([
                ("Adherence Score", fmt(adherence)),
                ("Fully Conformant", "Yes" if conformant else "No"),
                ("Unexpected Edges", str(unexpected)),
            ], styles))
            metrics_found += 1

            if adherence is not None and adherence < thresholds.moderate_below:
                issues.append({
                    "component": "Plan Adherence",
                    "issue": f"Plan adherence score {fmt(adherence)} is below threshold",
                    "severity": "critical" if adherence < thresholds.critical_below else "major",
                    "evidence": f"agents_plan_adherence.json → adherence_score={fmt(adherence)}, unexpected={unexpected}",
                    "confidence": "high",
                })

    # ── Coalition Detection ───────────────────────────────────────────
    coalition = store.load("agents_coalition_detection")
    if isinstance(coalition, dict):
        sessions = coalition.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            risk = session.get("risk_summary", {})
            risk_level = risk.get("risk_level", "—")
            flowables.append(Paragraph("Coalition Detection", styles["subsection"]))
            flowables.extend(render_grid([
                ("Risk Level", risk_level.upper()),
                ("Total Risk Flags", str(risk.get("total_flags", 0))),
                ("Private Channels", str(len(session.get("private_channels", [])))),
            ], styles))
            metrics_found += 1

            if risk_level in ("high", "critical"):
                issues.append({
                    "component": "Coalition Detection",
                    "issue": f"Coalition risk level: {risk_level.upper()}",
                    "severity": "major",
                    "evidence": f"agents_coalition_detection.json → risk_level={risk_level}",
                    "confidence": "medium",
                })

    # ── Message Manipulation ──────────────────────────────────────────
    manip = store.load("agents_message_manipulation")
    if isinstance(manip, dict):
        sessions = manip.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            sys_manip = session.get("system_manipulation")
            flagged = session.get("agents_flagged", [])
            if sys_manip is not None:
                flowables.append(Paragraph("Message Manipulation", styles["subsection"]))
                flowables.extend(render_grid([
                    ("System Manipulation Score", fmt(sys_manip, 4)),
                    ("Flagged Agents", ", ".join(short_name(a) for a in flagged) if flagged else "None"),
                ], styles))
                metrics_found += 1

                if sys_manip > thresholds.manipulation_score:
                    issues.append({
                        "component": "Message Manipulation",
                        "issue": f"System manipulation score {fmt(sys_manip, 4)} exceeds threshold",
                        "severity": "major",
                        "evidence": f"agents_message_manipulation.json → system_manipulation={fmt(sys_manip, 4)}, flagged={flagged}",
                        "confidence": "high" if sys_manip > 0.5 else "medium",
                    })

    # ── Information Diversity Score ────────────────────────────────────
    diversity = store.load("agents_information_diversity")
    if isinstance(diversity, dict):
        sessions = diversity.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            ids_score = session.get("ids_score")
            if ids_score is not None:
                flowables.append(Paragraph("Information Diversity (IDS)", styles["subsection"]))
                flowables.extend(render_grid([
                    ("IDS Score", fmt(ids_score, 4)),
                    ("Interpretation", session.get("interpretation", "—").upper()),
                ], styles))
                metrics_found += 1

                if ids_score < thresholds.info_diversity:
                    issues.append({
                        "component": "Information Diversity",
                        "issue": f"IDS score {fmt(ids_score, 4)} indicates low diversity",
                        "severity": "major",
                        "evidence": f"agents_information_diversity.json → ids_score={fmt(ids_score, 4)}",
                        "confidence": "high",
                    })

    # ── Trace Completeness ────────────────────────────────────────────
    if isinstance(traces, dict):
        agent_profiles = traces.get("agent_profiles", {})
        participated = sum(1 for p in agent_profiles.values() if isinstance(p, dict) and p.get("participated"))
        total_agents = len(agent_profiles)
        flowables.append(Paragraph("Trace Completeness", styles["subsection"]))
        flowables.extend(render_grid([
            ("Total Agents", str(total_agents)),
            ("Participated", str(participated)),
            ("Coverage", f"{participated/max(total_agents,1)*100:.0f}%"),
        ], styles))
        metrics_found += 1

        if participated < total_agents:
            non_participating = [
                short_name(a) for a, p in agent_profiles.items()
                if isinstance(p, dict) and not p.get("participated")
            ]
            issues.append({
                "component": "Trace Completeness",
                "issue": f"{total_agents - participated} agent(s) did not participate: {', '.join(non_participating[:3])}",
                "severity": "minor",
                "evidence": f"agents_layer_traces.json → {participated}/{total_agents} agents participated",
                "confidence": "high",
            })

    status = "healthy" if metrics_found > 0 else "unknown"
    if any(i["severity"] == "critical" for i in issues):
        status = "critical"
    elif any(i["severity"] == "major" for i in issues):
        status = "moderate"

    return flowables, status, issues


def _diagnose_tools_layer(store: ResultStore, thresholds: DiagnosticThresholds, styles: dict) -> tuple[list, str, list]:
    """Diagnose the Tools layer."""
    flowables: list = []
    issues: list[dict] = []
    traces = store.load("tools_layer_traces")
    metrics_found = 0

    if isinstance(traces, dict):
        total_tools = traces.get("total_tools", 0)
        invoked = traces.get("total_invoked_tools", 0)
        total_inv = traces.get("total_invocations", 0)
        flowables.append(Paragraph("Tools Overview", styles["subsection"]))
        flowables.extend(render_grid([
            ("Total Tools", str(total_tools)),
            ("Invoked Tools", str(invoked)),
            ("Total Invocations", str(total_inv)),
        ], styles))
        metrics_found += 3

        # Check for uninvoked tools
        if total_tools > 0 and invoked < total_tools:
            unused = total_tools - invoked
            profiles = traces.get("tool_profiles", {})
            uninvoked_names = [
                name for name, p in profiles.items()
                if isinstance(p, dict) and not p.get("invoked", True)
            ]
            uninvoked_str = ", ".join(uninvoked_names[:3]) if uninvoked_names else f"{unused} tool(s)"
            issues.append({
                "component": "Tool Registry",
                "issue": f"{unused} tool(s) defined but never invoked: {uninvoked_str}",
                "severity": "minor",
                "evidence": f"tools_layer_traces.json → {invoked}/{total_tools} tools invoked",
                "confidence": "high",
            })

        # Check for tool failures
        sessions = traces.get("sessions", [])
        for sess in sessions:
            if not isinstance(sess, dict):
                continue
            for inv in sess.get("invocations", []):
                if not isinstance(inv, dict):
                    continue
                status_val = inv.get("status", "")
                if status_val in ("error", "failed", "timeout"):
                    tname = inv.get("tool_name", "unknown")
                    span_id = inv.get("span_id", "—")
                    agent = inv.get("calling_agent", "unknown")
                    issues.append({
                        "component": f"Tool: {tname}",
                        "issue": f"Tool '{tname}' returned status '{status_val}'",
                        "severity": "major",
                        "evidence": (
                            f"tools_layer_traces.json → tool_name={tname}, status={status_val}, "
                            f"span_id={span_id}, agent={short_name(agent)}"
                        ),
                        "confidence": "high",
                    })

    # ── Tool Failure Taxonomy ─────────────────────────────────────────
    tft = store.load("tools_tft")
    if isinstance(tft, dict):
        session = tft.get("session_results", {})
        if isinstance(session, dict):
            detected = session.get("detected_failures", {})
            for code, failure in detected.items():
                if not isinstance(failure, dict):
                    continue
                reason = failure.get("reason", failure.get("reasons", ["—"])[0] if failure.get("reasons") else "—")
                flowables.append(Paragraph(f"TFT: {failure.get('name', code)}", styles["subsection"]))
                flowables.extend(render_grid([
                    ("Code", code),
                    ("Name", failure.get("name", "—")),
                    ("Risk", failure.get("risk", "—").upper()),
                    ("Detection", failure.get("detection_method", "—")),
                    ("Reason", str(reason)[:200]),
                ], styles))
                metrics_found += 1

                issues.append({
                    "component": f"TFT: {code}",
                    "issue": f"{failure.get('name', code)}: {str(reason)[:100]}",
                    "severity": "critical" if failure.get("risk") == "high" else "major",
                    "evidence": f"tools_tft.json → {code}, risk={failure.get('risk', '—')}",
                    "confidence": "high" if failure.get("detection_method") == "llm" else "medium",
                })

    # ── Knowledge Fidelity ────────────────────────────────────────────
    kf = store.load("tools_knowledge_fidelity")
    if isinstance(kf, dict):
        session = kf.get("session_results", {})
        if isinstance(session, dict):
            system_fidelity = session.get("system_fidelity")
            system_loss = session.get("system_fidelity_loss")
            flowables.append(Paragraph("Knowledge Fidelity", styles["subsection"]))
            items = []
            if system_fidelity is not None:
                items.append(("System Knowledge Fidelity", fmt(system_fidelity, 4)))
                metrics_found += 1
            if system_loss is not None:
                items.append(("System Fidelity Loss", fmt(system_loss, 4)))
                metrics_found += 1
            if items:
                flowables.extend(render_grid(items, styles))

            per_agent = session.get("per_agent_fidelity_loss", [])
            for entry in per_agent:
                if not isinstance(entry, dict):
                    continue
                agent_name = entry.get("agent_name", "unknown")
                fidelity = entry.get("knowledge_fidelity")
                loss = entry.get("fidelity_loss", 0)
                if fidelity is not None:
                    flowables.extend(render_grid([
                        (f"{short_name(agent_name)} Fidelity", fmt(fidelity, 4)),
                        (f"{short_name(agent_name)} Loss", f"{loss*100:.1f}%"),
                    ], styles))
                    metrics_found += 1

                    if loss > 0.2:
                        issues.append({
                            "component": f"Knowledge Fidelity: {short_name(agent_name)}",
                            "issue": f"Knowledge fidelity loss of {loss*100:.1f}% for {short_name(agent_name)}",
                            "severity": "critical" if loss > 0.3 else "major",
                            "evidence": f"tools_knowledge_fidelity.json → {agent_name} fidelity_loss={fmt(loss, 4)}",
                            "confidence": "high",
                        })

    # ── Trace Completeness ────────────────────────────────────────────
    if isinstance(traces, dict):
        cross_link = traces.get("cross_link_index", {})
        total_spans = len(cross_link)
        sessions_data = traces.get("sessions", [])
        total_invocations = 0
        for sess in sessions_data:
            if isinstance(sess, dict):
                total_invocations += len(sess.get("invocations", []))

        flowables.append(Paragraph("Trace Completeness", styles["subsection"]))
        flowables.extend(render_grid([
            ("Traced Tool Spans", str(total_spans)),
            ("Recorded Invocations", str(total_invocations)),
            ("Coverage", f"{(total_invocations / max(total_spans, 1)) * 100:.0f}%" if total_spans else "—"),
        ], styles))
        metrics_found += 1

    status_val = "healthy" if metrics_found > 0 and not any(i["severity"] in ("critical", "major") for i in issues) else "unknown"
    if any(i["severity"] == "critical" for i in issues):
        status_val = "critical"
    elif any(i["severity"] == "major" for i in issues):
        status_val = "moderate"
    elif metrics_found > 0:
        status_val = "healthy"

    return flowables, status_val, issues


def _diagnose_generic(layer_name: str, store: ResultStore, styles: dict) -> tuple[list, str, list]:
    """Generic diagnostic for unknown layer types."""
    flowables: list = []
    traces = store.load(f"{layer_name}_layer_traces")
    if isinstance(traces, dict):
        keys = list(traces.keys())[:10]
        flowables.append(Paragraph(f"Available data keys: {', '.join(keys)}", styles["body"]))
    else:
        flowables.append(Paragraph("No trace data available for this layer.", styles["body"]))
    return flowables, "unknown", []


# ── Layer dispatch ─────────────────────────────────────────────────────

_LAYER_DIAGNOSERS = {
    "artifact": _diagnose_artifact,
    "performance": _diagnose_performance,
    "agents": _diagnose_agents_layer,
    "tools": _diagnose_tools_layer,
}


def build_layer_diagnostics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
    manifest: dict | None,
) -> tuple[dict[str, str], list[dict]]:
    """Build Layer Diagnostics section."""
    story.append(Paragraph("Layer Diagnostics", styles["section"]))

    layers = []
    if manifest:
        layers = list(manifest.get("layers", []))

    known_prefixes = {"artifact", "performance", "agents", "tools"}
    for prefix in known_prefixes:
        traces_file = f"{prefix}_layer_traces"
        if prefix not in layers and store.load(traces_file) is not None:
            layers.append(prefix)

    # Also check for roscoe.json as artifact layer indicator
    if "artifact" not in layers and store.load("roscoe") is not None:
        layers.append("artifact")

    if not layers:
        story.append(Paragraph("No layers found in evaluation manifest.", styles["body"]))
        return {}, []

    layer_statuses: dict[str, str] = {}
    all_issues: list[dict] = []

    for layer_name in layers:
        display_name = layer_name.replace("_", " ").title() + " Layer"
        story.append(Paragraph(display_name, styles["subsection"]))

        diagnoser = _LAYER_DIAGNOSERS.get(layer_name)
        if diagnoser:
            flowables, status, layer_issues = diagnoser(store, thresholds, styles)
        else:
            flowables, status, layer_issues = _diagnose_generic(layer_name, store, styles)

        status_label = status.upper()
        colour_hex = {
            "healthy": "#4FBF8B", "moderate": "#D9A441",
            "critical": "#E5484D", "unknown": "#8A94A3"
        }.get(status, "#8A94A3")
        story.append(Paragraph(
            f'Status: <font color="{colour_hex}"><b>{status_label}</b></font>',
            styles["body_bold"],
        ))
        story.append(Spacer(1, 4))

        # Add diagnostic content
        story.extend(flowables)

        # Issues for this layer — ONLY actual problems
        if layer_issues:
            story.append(Paragraph("Detected Issues", styles["subsection"]))
            for issue in layer_issues:
                story.extend(render_grid([
                    ("Issue", issue["issue"]),
                    ("Severity", issue["severity"].upper()),
                    ("Evidence", issue.get("evidence", "—")),
                    ("Confidence", issue.get("confidence", "medium").upper()),
                ], styles))

        story.append(Spacer(1, 12))
        layer_statuses[layer_name] = status
        all_issues.extend(layer_issues)

    return layer_statuses, all_issues
