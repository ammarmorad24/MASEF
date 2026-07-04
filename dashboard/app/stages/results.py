"""Results stage: rich 5-tab visualization of pre-computed evaluation output."""

from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from app.components.chrome import hero
from app.components.export_tags import render_export_tags
from app.components.graph_view import render_agent_graph
from app.components.metric_grid import render_grid
from app.components.pipeline_rail import render_rail
from app.components.scorecard import render_scorecard
from app.components.primitives import section_gap, section_header, render_empty
from app.components import icons
from app.results import ResultStore
from app.state import Stage, goto, reset
from app.stages._results_helpers import fmt as _fmt, empty as _empty, plotly_theme as _plotly_theme
from app.stages._results_helpers import CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_RED, CHART_AMBER


# ── Tab renderers ───────────────────────────────────────────────────────

def _tab_overview(store: ResultStore) -> None:
    """Overview tab: manifest summary, run pipeline rail, high-level stats."""
    manifest = store.manifest()
    if manifest:
        # Auto-discover layers from actual files on disk, not just manifest
        manifest_layers = list(manifest.get("layers", []))
        known_prefixes = {"artifact", "performance", "agents", "tools"}
        for prefix in known_prefixes:
            traces_file = f"{prefix}_layer_traces"
            if prefix not in manifest_layers and store.load(traces_file) is not None:
                manifest_layers.append(prefix)
        # Also check for roscoe.json as artifact layer indicator
        if "artifact" not in manifest_layers and store.load("roscoe") is not None:
            manifest_layers.append("artifact")
        all_layers = sorted(set(manifest_layers))

        grid_items = [
            ("Example", manifest.get("example_name", "—"), "blue", "", "The name of the MAS configuration trace scenario being evaluated."),
            ("Layers", ", ".join(all_layers) or "—", "orange", "", "The evaluation layers that were processed during this run."),
            ("Updated", (manifest.get("updated_at") or "—")[:19], "blue", "", "The timestamp when the evaluation results were last written to disk."),
        ]
        render_grid(grid_items, cols=3)
    else:
        _empty("No manifest data", "No manifest.json found in run directory.")

    section_gap(4)

    # Run status rail
    run_status = st.session_state.get("run_status")
    if isinstance(run_status, dict) and run_status.get("layers"):
        section_header("Evaluation pipeline")
        rail_steps = []
        for layer_key, info in run_status["layers"].items():
            label = layer_key.replace("_", " ").title() + " Layer"
            state = "done" if info.get("ok") else "err"
            rail_steps.append({"label": label, "state": state, "meta": f"{info.get('lines', 0)} lines"})
        render_rail(rail_steps)

    section_gap(4)

    # Loaded files table
    section_header("Available results")
    files = store.available()
    if files:
        from app.results.schemas import result_label

        rows = [
            {
                "file": filename,
                "label": result_label(filename),
                "keys": ", ".join(store.top_level_keys(filename)[:8]),
            }
            for filename in files
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        _empty("No result files", "No result JSONs found in the run directory.")


def _tab_performance(store: ResultStore) -> None:
    """Performance tab: latency, cost, throughput, resource charts."""

    perf_subtabs = st.tabs(["LATENCY", "TOKEN COST", "THROUGHPUT & RESOURCES"])

    # ── 1. Latency Sub-tab ─────────────────────────────────────────────
    with perf_subtabs[0]:
        latency = store.load("performance_latency")
        if isinstance(latency, dict):
            section_header("Latency Overview")
            render_grid(
                [
                    ("E2E Latency", f"{_fmt(latency.get('e2e_latency_ms'), 0)} ms", "orange", "", "Total end-to-end duration of the multi-agent session execution."),
                    ("Parallelism Ratio", _fmt(latency.get("parallelism_ratio")), "blue", "", "The ratio of sum of agent processing times to actual E2E duration. Higher means more parallel execution."),
                    ("Critical Path", f"{_fmt(latency.get('critical_path_ms'), 0)} ms", "amber", f"{len(latency.get('critical_path', []))} agents", "Longest non-overlapping path of dependent agent executions determining minimum execution time."),
                ],
                cols=3,
            )

            # Per-agent latency bar chart
            per_agent = latency.get("per_agent_latency", {})
            if per_agent:
                section_gap(3)
                section_header("Per-Agent Latency")
                agents = list(per_agent.keys())
                avg_ms = [per_agent[a].get("avg_ms", 0) for a in agents]
                short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]

                fig = go.Figure(go.Bar(
                    y=short_names,
                    x=avg_ms,
                    orientation="h",
                    marker_color=CHART_ORANGE,
                    text=[f"{v:,.0f} ms" for v in avg_ms],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.update_layout(height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Critical path
            crit = latency.get("critical_path", [])
            if crit:
                section_header("Critical Path")
                flow = " → ".join(a.replace("_agent", "").replace("_", " ").title() for a in crit)
                st.markdown(f"<span class='masef-mono' style='color:var(--accent-amber);'>{flow}</span>", unsafe_allow_html=True)

            # Per-tool latency
            per_tool = latency.get("per_tool_latency", {})
            if per_tool:
                section_gap(3)
                section_header("Per-Tool Latency")
                tool_rows = [
                    {"tool": t, "avg_ms": f"{d.get('avg_ms', 0):.1f}", "total_ms": f"{d.get('total_ms', 0):.1f}"}
                    for t, d in per_tool.items()
                ]
                st.dataframe(tool_rows, hide_index=True, use_container_width=True)
        else:
            _empty("No latency data", "Performance layer was not evaluated.")

    # ── 2. Token Cost Sub-tab ──────────────────────────────────────────
    with perf_subtabs[1]:
        cost = store.load("performance_cost_analysis")
        if isinstance(cost, dict):
            section_header("Token Consumption Overview")
            total = cost.get("total_tokens", {})
            render_grid(
                [
                    ("Total Tokens", _fmt(total.get("total")), "orange", "", "Total prompt, completion, and reasoning tokens consumed across all LLM calls in this session."),
                    ("Prompt Tokens", _fmt(total.get("prompt")), "blue", "", "Input tokens sent to the LLM engines."),
                    ("Completion Tokens", _fmt(total.get("completion")), "green", "", "Output tokens generated by the LLM engines."),
                    ("Reasoning Tokens", _fmt(total.get("reasoning")), "amber", f"{_fmt(cost.get('reasoning_token_ratio'), 1)}× ratio" if cost.get("reasoning_token_ratio") else "", "Internal reasoning tokens consumed by reasoning-capable models (e.g. OpenAI o1/o3, DeepSeek R1)."),
                ],
                cols=4,
            )

            # Per-agent token bar chart
            per_agent = cost.get("per_agent_tokens", {})
            if per_agent:
                section_gap(3)
                section_header("Per-Agent Token Distribution")
                agents = list(per_agent.keys())
                short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
                prompt_vals = [per_agent[a].get("prompt", 0) for a in agents]
                comp_vals = [per_agent[a].get("completion", 0) for a in agents]

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Prompt", y=short_names, x=prompt_vals, orientation="h", marker_color=CHART_BLUE))
                fig.add_trace(go.Bar(name="Completion", y=short_names, x=comp_vals, orientation="h", marker_color=CHART_GREEN))
                fig.update_layout(barmode="stack", height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.08))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})
        else:
            _empty("No cost data", "Performance layer was not evaluated.")

    # ── 3. Throughput & Resources Sub-tab ──────────────────────────────
    with perf_subtabs[2]:
        throughput = store.load("performance_throughput")
        resource = store.load("performance_resource_utilization")
        
        has_throughput = isinstance(throughput, dict)
        has_resource = isinstance(resource, dict)

        if has_throughput:
            section_header("Throughput Rates")
            render_grid(
                [
                    ("Requests/sec", _fmt(throughput.get("requests_per_second"), 3), "orange", "", "Average number of agent steps executed per second."),
                    ("Tokens/sec", _fmt(throughput.get("tokens_per_second"), 1), "blue", "", "Token generation throughput rate per second."),
                    ("Total Requests", _fmt(throughput.get("total_requests")), "green", "", "Total count of LLM execution requests during the session."),
                    ("Duration", f"{_fmt(throughput.get('total_duration_s'), 1)} s", "amber", "", "Total runtime duration of the evaluation session in seconds."),
                ],
                cols=4,
            )

            concurrent = throughput.get("concurrent_capacity", {})
            if concurrent:
                section_gap(3)
                cols = st.columns(3)
                cols[0].metric("Max Concurrent Agents", concurrent.get("max_concurrent_agents", "—"))
                cols[1].metric("Avg Concurrent Agents", _fmt(concurrent.get("avg_concurrent_agents")))
                cols[2].metric("Parallel Execution Ratio", _fmt(concurrent.get("parallel_execution_ratio")))

        if has_resource:
            per_agent = resource.get("per_agent", {})
            if per_agent:
                section_gap(3)
                section_header("Resource Utilization — Per Agent")
                rows = [
                    {
                        "agent": a.replace("_agent", "").replace("_", " ").title(),
                        "intensity": d.get("token_intensity", "—"),
                        "llm_calls": d.get("llm_calls", 0),
                        "tokens": f"{d.get('tokens_total', 0):,}",
                        "avg/call": f"{d.get('avg_tokens_per_call', 0):,.0f}",
                    }
                    for a, d in per_agent.items()
                ]
                st.dataframe(rows, hide_index=True, use_container_width=True)

        if not has_throughput and not has_resource:
            _empty("No throughput or resource data", "Throughput/Resource metrics were not evaluated.")


def _detect_drift(series: list[float], window: int = 5, threshold: float = 2.0, min_change: float = 0.08) -> list[dict]:
    """Z-score drift detector with absolute change filter.

    Returns a list of {index, value, z_score} for points that deviate
    more than `threshold` standard deviations from the rolling mean
    AND have changed by at least `min_change` absolute value (to avoid micro-fluctuation noise).
    """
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
            # If baseline has zero variance and a real shift happened, flag it as high-confidence drift
            drifts.append({"index": i, "value": series[i], "z_score": 99.0})
            continue
        z = (series[i] - mean) / std
        if abs(z) >= threshold:
            drifts.append({"index": i, "value": series[i], "z_score": z})
    return drifts



def _tab_artifact_legacy(store: ResultStore, roscoe: dict) -> None:
    """Legacy artifact tab for old runs that produced roscoe.json instead of artifact_scores.json."""
    scores = roscoe.get("scores", {})
    if scores:
        section_header("ROSCOE evaluation scores (legacy)")
        score_items = []
        for key, val in scores.items():
            if val is not None and isinstance(val, (int, float)):
                label = key.replace("_", " ").title()
                score_items.append((label, _fmt(val, 4), "blue", "", ""))
        if score_items:
            render_grid(score_items[:9], cols=3)

    mas_detail = roscoe.get("mas_detail", {})
    paf = mas_detail.get("per_agent_faithfulness", {})
    if paf:
        section_gap(5)
        section_header("Per-agent faithfulness")
        agents = list(paf.keys())
        short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
        faith_vals = [paf[a].get("faithfulness", 0) for a in agents]
        info_vals = [paf[a].get("informativeness", 0) for a in agents]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Faithfulness", x=short_names, y=faith_vals, marker_color=CHART_ORANGE))
        fig.add_trace(go.Bar(name="Informativeness", x=short_names, y=info_vals, marker_color=CHART_BLUE))
        fig.update_layout(barmode="group", height=320)
        st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

    section_gap(5)

    # Fact table + hallucination + compliance sections (shared with new tab)
    fact_table = store.load("fact_table")
    if isinstance(fact_table, dict):
        summary = fact_table.get("summary", {})
        section_header("Fact table")
        n_total = summary.get("total_facts", len(fact_table.get("all_facts", [])))
        n_agent = summary.get("agent_facts_count", len(fact_table.get("agent_facts", [])))
        n_tool = summary.get("tool_facts_count", len(fact_table.get("tool_facts", [])))
        render_grid(
            [
                ("Total Facts", str(n_total), "orange", "", ""),
                ("Agent Facts", str(n_agent), "green", "", ""),
                ("Tool Facts", str(n_tool), "blue", "", ""),
                ("Extraction", fact_table.get("extraction_mode", "—"), "blue", "", ""),
            ],
            cols=4,
        )
    else:
        _empty("No fact data", "No fact table data available.")

    halluc = store.load("hallucination")
    if isinstance(halluc, dict):
        summary = halluc.get("summary", {})
        section_gap(5)
        section_header("Hallucination analysis")
        render_grid(
            [
                ("Hallucination Rate", f"{_fmt((summary.get('hallucination_rate', 0)) * 100, 1)}%", "red", "", ""),
                ("Groundedness", _fmt(summary.get("groundedness_score"), 4), "green", "", ""),
                ("Grounded Facts", str(summary.get("grounded_facts", 0)), "green", "", ""),
                ("Ungrounded Facts", str(summary.get("ungrounded_facts", 0)), "red", "", ""),
            ],
            cols=4,
        )

    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        section_gap(5)
        section_header("Format compliance")
        rate = compliance.get("overall_compliance_rate")
        accent = "green" if rate and rate >= 0.9 else "amber" if rate and rate >= 0.5 else "red"
        render_grid(
            [
                ("Compliance Rate", f"{_fmt((rate or 0) * 100, 1)}%", accent, "", ""),
                ("Directives Found", str(compliance.get("directives_found", 0)), "blue", "", ""),
            ],
            cols=2,
        )


def _tab_artifact(store: ResultStore) -> None:
    """Artifact tab: MAS reasoning quality, graphs, cognitive metrics, and facts/compliance organized into sub-tabs."""

    # ── Load the three artifact scoring files ─────────────────────────
    artifact_scores = store.load("artifact_scores")
    per_agent_report = store.load("artifact_per_agent_scoring")
    mas_report = store.load("artifact_mas_scoring")

    # Legacy fallback: old runs used roscoe.json with a different schema
    roscoe = store.load("roscoe") if not artifact_scores else None
    if isinstance(roscoe, dict) and not isinstance(artifact_scores, dict):
        _tab_artifact_legacy(store, roscoe)
        return

    if not isinstance(artifact_scores, dict) and not isinstance(mas_report, dict):
        _empty("No artifact scores", "Artifact layer was not evaluated.")
        return

    artifact_subtabs = st.tabs(["REASONING QUALITY", "REASONING GRAPH", "COGNITIVE PROGRESSIVE", "FACTS & COMPLIANCE"])

    # ── Sub-tab 1: Reasoning Quality ───────────────────────────────────
    with artifact_subtabs[0]:
        if isinstance(mas_report, dict):
            headline = mas_report.get("headline", {})
            if headline:
                section_header("MAS Reasoning Quality Headline")
                headline_items = []
                _FLAG_ACCENT = {"excellent": "green", "good": "green", "moderate": "orange", "warning": "amber", "critical": "red", "n/a": "blue"}
                for key, entry in headline.items():
                    if not isinstance(entry, dict):
                        continue
                    label = key.replace("_", " ").replace("mas ", "").title()
                    score = entry.get("score")
                    flag = entry.get("flag", "")
                    accent = _FLAG_ACCENT.get(flag, "blue")
                    headline_items.append((label, _fmt(score, 4), accent, flag, entry.get("summary", "")))
                if headline_items:
                    render_grid(headline_items, cols=len(headline_items))

            section_gap(3)

            # MAS-level metrics
            mas_metrics = mas_report.get("metrics", {})
            if mas_metrics:
                section_header("Inter-Agent Metrics")
                metric_items = []
                for key, entry in mas_metrics.items():
                    if not isinstance(entry, dict):
                        continue
                    label = key.replace("_", " ").title()
                    score = entry.get("score")
                    flag = entry.get("flag", "")
                    accent = _FLAG_ACCENT.get(flag, "blue")
                    metric_items.append((label, _fmt(score, 4), accent, flag, entry.get("summary", "")))
                if metric_items:
                    render_grid(metric_items, cols=4)

            # Aggregates
            aggregates = mas_report.get("aggregates", {})
            if aggregates:
                section_gap(3)
                section_header("Aggregate Scores")
                agg_items = []
                for key, entry in aggregates.items():
                    if not isinstance(entry, dict):
                        continue
                    label = key.replace("_", " ").title()
                    score = entry.get("score")
                    flag = entry.get("flag", "")
                    accent = _FLAG_ACCENT.get(flag, "blue")
                    agg_items.append((label, _fmt(score, 4), accent, flag, entry.get("summary", "")))
                if agg_items:
                    render_grid(agg_items, cols=4)

        elif isinstance(artifact_scores, dict):
            scores = artifact_scores.get("scores", {})
            if scores:
                section_header("Artifact Evaluation Scores")
                _FLAG_ACCENT = {"excellent": "green", "good": "green", "moderate": "orange", "warning": "amber", "critical": "red", "n/a": "blue"}
                mas_flags = artifact_scores.get("mas_scores_flags", {})
                score_items = []
                for key, val in scores.items():
                    if val is None:
                        continue
                    label = key.replace("mas_", "").replace("_", " ").title()
                    flag = mas_flags.get(key.replace("mas_", ""), "")
                    accent = _FLAG_ACCENT.get(flag, "blue")
                    score_items.append((label, _fmt(val, 4), accent, flag, ""))
                if score_items:
                    render_grid(score_items[:12], cols=4)

        # Per-agent reasoning breakdown
        if isinstance(per_agent_report, dict):
            agents_data = per_agent_report.get("agents", {})
            if agents_data:
                section_gap(4)
                section_header("Per-Agent Reasoning Scores")

                # Agent headline bar chart
                agent_names = list(agents_data.keys())
                short_names = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agent_names]
                headline_scores = []
                for a in agent_names:
                    ars = agents_data[a].get("agent_reasoning_score", {})
                    headline_scores.append(ars.get("score", 0) or 0)

                fig = go.Figure(go.Bar(
                    x=short_names, y=headline_scores,
                    marker_color=CHART_ORANGE,
                    text=[_fmt(s, 3) for s in headline_scores],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.update_layout(height=280, xaxis_title="Agent", yaxis_title="Reasoning Score", yaxis=dict(range=[0, 1.05]))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

                # Per-agent metric breakdown (grouped bar)
                section_gap(3)
                section_header("Per-Agent Metric Breakdown")
                all_metric_keys: list[str] = []
                for adata in agents_data.values():
                    for mk in adata.get("metrics", {}).keys():
                        if mk not in all_metric_keys:
                            all_metric_keys.append(mk)

                colors = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_RED]
                fig_breakdown = go.Figure()
                for idx, agent_name in enumerate(agent_names):
                    metrics = agents_data[agent_name].get("metrics", {})
                    vals = [metrics.get(mk, {}).get("score", 0) or 0 for mk in all_metric_keys]
                    short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    fig_breakdown.add_trace(go.Bar(
                        name=short,
                        x=[mk.replace("_", " ").title() for mk in all_metric_keys],
                        y=vals,
                        marker_color=colors[idx % len(colors)],
                    ))
                fig_breakdown.update_layout(
                    barmode="group", height=380,
                    xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
                    yaxis=dict(range=[0, max(2.0, max(headline_scores) * 1.2) if headline_scores else 2.0]),
                )
                st.plotly_chart(_plotly_theme(fig_breakdown), use_container_width=True, config={"displayModeBar": False})

                # Per-agent detail expanders
                section_gap(3)
                for agent_name, adata in agents_data.items():
                    short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    ars = adata.get("agent_reasoning_score", {})
                    flag = ars.get("flag", "")
                    with st.expander(f"{short} — {_fmt(ars.get('score'), 3)} ({flag})"):
                        metrics = adata.get("metrics", {})
                        detail_items = []
                        _FA = {"excellent": "green", "good": "green", "moderate": "orange", "warning": "amber", "critical": "red", "n/a": "blue"}
                        for mk, mv in metrics.items():
                            if not isinstance(mv, dict):
                                continue
                            label = mk.replace("_", " ").title()
                            accent = _FA.get(mv.get("flag", ""), "blue")
                            detail_items.append((label, _fmt(mv.get("score"), 4), accent, mv.get("flag", ""), mv.get("summary", "")))
                        if detail_items:
                            render_grid(detail_items, cols=3)

    # ── Sub-tab 2: Reasoning Graph ─────────────────────────────────────
    with artifact_subtabs[1]:
        if isinstance(artifact_scores, dict):
            mas_detail = artifact_scores.get("mas_detail", {})
            per_agent_weighted = mas_detail.get("per_agent_weighted", {})
            agents_with_graph = {a: d for a, d in per_agent_weighted.items() if isinstance(d.get("graph_detail"), dict)}
            if agents_with_graph:
                section_header("Entailment Reasoning Graphs")
                agent_names_g = list(agents_with_graph.keys())
                short_names_g = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agent_names_g]
                nodes = [agents_with_graph[a]["graph_detail"].get("num_nodes", 0) for a in agent_names_g]
                edges = [agents_with_graph[a]["graph_detail"].get("num_edges", 0) for a in agent_names_g]
                chains = [agents_with_graph[a]["graph_detail"].get("chain_length", 0) for a in agent_names_g]
                lambdas = [agents_with_graph[a]["graph_detail"].get("lambda2", 0) for a in agent_names_g]
                circular = [agents_with_graph[a]["graph_detail"].get("circular_reasoning", False) for a in agent_names_g]

                graph_items = []
                for i, a in enumerate(agent_names_g):
                    circ_str = "Yes" if circular[i] else "No"
                    graph_items.append((short_names_g[i], f"{nodes[i]}N / {edges[i]}E", "orange" if not circular[i] else "red", f"Chain: {chains[i]} · Circular: {circ_str}", f"Fiedler value (lambda2): {_fmt(lambdas[i], 4)}. Measures graph connectivity — higher = more interconnected reasoning."))
                render_grid(graph_items, cols=len(graph_items))

                section_gap(3)

                # Graph structure bar chart
                fig_graph = go.Figure()
                fig_graph.add_trace(go.Bar(name="Nodes", x=short_names_g, y=nodes, marker_color=CHART_BLUE))
                fig_graph.add_trace(go.Bar(name="Edges", x=short_names_g, y=edges, marker_color=CHART_ORANGE))
                fig_graph.add_trace(go.Bar(name="Chain Length", x=short_names_g, y=chains, marker_color=CHART_GREEN))
                fig_graph.update_layout(barmode="group", height=280, yaxis_title="Count")
                st.plotly_chart(_plotly_theme(fig_graph), use_container_width=True, config={"displayModeBar": False})

            # Contradiction Heatmap
            inter_agent = mas_detail.get("inter_agent", {})
            pair_matrix = inter_agent.get("agent_pair_matrix", {})
            if pair_matrix:
                section_gap(5)
                section_header("Inter-Agent Contradiction Analysis")

                render_grid(
                    [
                        ("Coherence Score", _fmt(inter_agent.get("score"), 4), "green" if (inter_agent.get("score") or 0) > 0.7 else "amber", inter_agent.get("flag", ""), "Absence of cross-agent contradictions (1.0 = no contradictions)."),
                        ("Pairs Checked", str(inter_agent.get("pairs_checked", 0)), "blue", "", "Total cross-agent fact pairs evaluated via NLI."),
                        ("Contradictions Detected", str(inter_agent.get("contradictions", 0)), "red" if inter_agent.get("contradictions", 0) > 0 else "green", "", "Number of cross-agent contradictions detected."),
                    ],
                    cols=3,
                )

                section_gap(3)

                # Build heatmap from pair_matrix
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

                    hover_text = [[f"{short_matrix_names[i]} vs {short_matrix_names[j]}<br>Rate: {rate_grid[i][j]:.3f}" for j in range(n)] for i in range(n)]

                    fig_heat = go.Figure(go.Heatmap(
                        z=rate_grid,
                        x=short_matrix_names,
                        y=short_matrix_names,
                        colorscale=[[0, "#12171F"], [0.15, "#1A2129"], [0.4, CHART_AMBER], [1.0, CHART_RED]],
                        text=hover_text,
                        hoverinfo="text",
                        showscale=True,
                        colorbar=dict(title=dict(text="Rate", font=dict(size=11))),
                    ))
                    fig_heat.update_layout(height=350, xaxis=dict(tickfont=dict(size=11)), yaxis=dict(tickfont=dict(size=11), autorange="reversed"))
                    st.plotly_chart(_plotly_theme(fig_heat), use_container_width=True, config={"displayModeBar": False})

                # FAISS stats
                faiss = inter_agent.get("faiss_stats", {})
                if faiss:
                    section_gap(2)
                    render_grid(
                        [
                            ("Total Facts", str(faiss.get("total_facts", 0)), "blue", "", "Total facts in the FAISS index."),
                            ("Candidate Pairs", str(faiss.get("total_candidate_pairs", 0)), "blue", "", "Candidate pairs after FAISS nearest-neighbor filtering."),
                            ("Cross-Agent Pairs", str(faiss.get("cross_agent_pairs", 0)), "orange", "", "Pairs spanning different agents (evaluated by NLI)."),
                            ("NLI Reduction Rate", f"{_fmt(faiss.get('nli_reduction_pct'), 1)}%", "green", "", "Percentage reduction from FAISS pruning vs brute-force NLI."),
                        ],
                        cols=4,
                    )
            else:
                _empty("No graph metrics", "Reasoning graph details are not available.")

    # ── Sub-tab 3: Cognitive & Progressive ──────────────────────────────
    with artifact_subtabs[2]:
        if isinstance(artifact_scores, dict):
            mas_detail = artifact_scores.get("mas_detail", {})
            cognitive = mas_detail.get("cognitive", {})
            if cognitive:
                section_header("Cognitive Metrics — PVI & InfoGain")

                # Global Pipeline PVI
                global_pvi = cognitive.get("global_pipeline_pvi", {})
                global_pvi_scores = global_pvi.get("pvi_scores", []) if isinstance(global_pvi, dict) else []
                if isinstance(global_pvi_scores, list) and len(global_pvi_scores) > 2:
                    drifts = _detect_drift(global_pvi_scores, min_change=0.15)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=list(range(len(global_pvi_scores))), y=global_pvi_scores,
                        mode="lines",
                        name="Global Pipeline PVI",
                        line=dict(color=CHART_GREEN, width=1.5),
                    ))
                    if drifts:
                        fig.add_trace(go.Scatter(
                            x=[d["index"] for d in drifts],
                            y=[d["value"] for d in drifts],
                            mode="markers",
                            name="Drift",
                            marker=dict(color=CHART_RED, size=8, symbol="x"),
                            hovertext=[f"Step #{d['index']}<br>PVI: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                            hoverinfo="text",
                        ))
                    fig.update_layout(
                        title=dict(text=f"Global Pipeline PVI ({len(global_pvi_scores)} steps, mean: {_fmt(global_pvi.get('pvi_mean'), 3)})", font=dict(size=13)),
                        height=340, xaxis_title="Step index", yaxis_title="PVI Score",
                        margin=dict(t=80),
                        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
                    )
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

                # Per-agent PVI
                per_agent_cog = cognitive.get("per_agent", {})
                if per_agent_cog and isinstance(per_agent_cog, dict):
                    section_gap(3)
                    section_header("Per-Agent PVI Progressive")
                    fig_pvi = go.Figure()
                    for agent_name, agent_data in per_agent_cog.items():
                        if not isinstance(agent_data, dict):
                            continue
                        full_pvi = agent_data.get("full_pvi", {})
                        pvi_scores = full_pvi.get("pvi_scores", []) if isinstance(full_pvi, dict) else []
                        if not pvi_scores:
                            domain_pvi = agent_data.get("domain_pvi", {})
                            pvi_scores = domain_pvi.get("pvi_scores", []) if isinstance(domain_pvi, dict) else []
                        if pvi_scores:
                            short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                            fig_pvi.add_trace(go.Scatter(
                                x=list(range(len(pvi_scores))), y=pvi_scores,
                                mode="lines",
                                name=short,
                            ))
                    fig_pvi.update_layout(height=300, xaxis_title="Step", yaxis_title="PVI Score")
                    st.plotly_chart(_plotly_theme(fig_pvi), use_container_width=True, config={"displayModeBar": False})

                    # Per-agent InfoGain
                    section_gap(3)
                    section_header("Per-Agent InfoGain Progressive")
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
                            fig_ig.add_trace(go.Scatter(
                                x=list(range(len(ig_scores))), y=ig_scores,
                                mode="lines",
                                name=short,
                            ))
                    if has_ig:
                        fig_ig.update_layout(height=300, xaxis_title="Step", yaxis_title="InfoGain Score")
                        st.plotly_chart(_plotly_theme(fig_ig), use_container_width=True, config={"displayModeBar": False})

                    # Cognitive depth summary cards
                    section_gap(3)
                    cog_items = []
                    for agent_name, agent_data in per_agent_cog.items():
                        if not isinstance(agent_data, dict):
                            continue
                        short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                        depth = agent_data.get("cognitive_depth", 0)
                        accent = "green" if depth and depth > 0.7 else "amber" if depth and depth > 0.4 else "red"
                        cog_items.append((short, _fmt(depth, 4), accent, "", "Cognitive depth: reasoning-to-action ratio."))
                    if cog_items:
                        section_header("Cognitive Depth Per Agent")
                        render_grid(cog_items, cols=len(cog_items))

                # Knowledge dumps
                dumps = cognitive.get("knowledge_dumps", [])
                if dumps:
                    section_gap(3)
                    st.warning(f"⚠️ {len(dumps)} knowledge dump(s) detected — agents producing large unstructured outputs.")

            # Progressive Scores & Drift
            scores_progressive = artifact_scores.get("scores_progressive", {})
            if scores_progressive:
                section_gap(5)
                section_header("Progressive Scores — Drift Detection")
                for series_name, series_vals in scores_progressive.items():
                    if not isinstance(series_vals, list) or len(series_vals) < 3:
                        continue
                    label = series_name.replace("mas_", "").replace("_", " ").title()
                    drifts = _detect_drift(series_vals)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=list(range(len(series_vals))), y=series_vals,
                        mode="lines",
                        name=label,
                        line=dict(color=CHART_BLUE, width=1.5),
                    ))
                    if drifts:
                        fig.add_trace(go.Scatter(
                            x=[d["index"] for d in drifts],
                            y=[d["value"] for d in drifts],
                            mode="markers",
                            name="Drift detected",
                            marker=dict(color=CHART_RED, size=8, symbol="x"),
                            hovertext=[f"Fact #{d['index']}<br>Score: {d['value']:.4f}<br>Z-score: {d['z_score']:.2f}" for d in drifts],
                            hoverinfo="text",
                        ))
                    fig.update_layout(
                        title=dict(text=f"{label} ({len(series_vals)} steps)", font=dict(size=13)),
                        height=340, xaxis_title="Fact index", yaxis_title="Score",
                        margin=dict(t=80),
                        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
                    )
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Per-agent progressive
            mas_progressive = artifact_scores.get("mas_progressive", {})
            if mas_progressive:
                section_gap(3)
                section_header("Per-Agent Progressive Metrics")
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
                        fig.add_trace(go.Scatter(
                            x=list(range(len(metric_vals))), y=metric_vals,
                            mode="lines",
                            name=f"{short} — {mlabel}",
                            line=dict(color=CHART_ORANGE, width=1.5),
                        ))
                        if drifts:
                            fig.add_trace(go.Scatter(
                                x=[d["index"] for d in drifts],
                                y=[d["value"] for d in drifts],
                                mode="markers",
                                name="Drift",
                                marker=dict(color=CHART_RED, size=8, symbol="x"),
                                hovertext=[f"Step #{d['index']}<br>Value: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                                hoverinfo="text",
                            ))
                        fig.update_layout(
                            title=dict(text=f"{short}: {mlabel}", font=dict(size=12)),
                            height=280,
                            margin=dict(t=80),
                            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
                        )
                        st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})
        else:
            _empty("No cognitive/progressive data", "Cognitive metrics were not evaluated.")

    # ── Sub-tab 4: Facts & Compliance ──────────────────────────────────
    with artifact_subtabs[3]:
        # 1. Fact Table
        fact_table = store.load("fact_table")
        if isinstance(fact_table, dict):
            summary = fact_table.get("summary", {})
            section_header("Fact Table Summary")

            n_total = summary.get("total_facts", len(fact_table.get("all_facts", [])))
            n_tool = summary.get("tool_facts_count", len(fact_table.get("tool_facts", [])))
            n_agent = summary.get("agent_facts_count", len(fact_table.get("agent_facts", [])))
            n_system = summary.get("system_facts_count", len(fact_table.get("system_facts", [])))

            render_grid(
                [
                    ("Total Facts", str(n_total), "orange", "", "Total extracted facts across all sources."),
                    ("Agent Facts", str(n_agent), "green", "", "Facts from agent reasoning outputs."),
                    ("Tool Facts", str(n_tool), "blue", "", "Ground-truth facts from tool outputs."),
                    ("System Facts", str(n_system), "blue", "", "Facts from system prompts and task descriptions."),
                ],
                cols=4,
            )

            # Extraction funnel
            pre_filter = summary.get("pre_filter_count", 0)
            post_boilerplate = summary.get("post_boilerplate_count", 0)
            post_dedup = summary.get("post_dedup_count", 0)
            final_count = summary.get("final_count", 0)
            if pre_filter > 0:
                section_gap(3)
                section_header("Extraction Funnel")
                funnel_fig = go.Figure(go.Funnel(
                    y=["Raw sentences", "Post-boilerplate", "Post-dedup", "Final claims"],
                    x=[pre_filter, post_boilerplate, post_dedup, final_count],
                    marker=dict(color=[CHART_BLUE, CHART_ORANGE, CHART_AMBER, CHART_GREEN]),
                    textinfo="value+percent initial",
                    textfont=dict(size=12, color="#EDEFF2"),
                ))
                funnel_fig.update_layout(height=260)
                st.plotly_chart(_plotly_theme(funnel_fig), use_container_width=True, config={"displayModeBar": False})

            # Facts by agent
            agent_facts = fact_table.get("agent_facts", [])
            if agent_facts and isinstance(agent_facts, list) and isinstance(agent_facts[0], dict):
                agent_counts: dict[str, int] = {}
                for f in agent_facts:
                    a = f.get("agent", "unknown")
                    agent_counts[a] = agent_counts.get(a, 0) + 1
                if agent_counts:
                    section_gap(3)
                    section_header("Extracted Facts Per Agent")
                    agents_sorted = sorted(agent_counts.keys())
                    short_names = [a.replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agents_sorted]
                    counts = [agent_counts[a] for a in agents_sorted]

                    fig = go.Figure(go.Bar(
                        x=short_names, y=counts,
                        marker_color=CHART_ORANGE,
                        text=counts,
                        textposition="auto",
                        textfont=dict(color="#EDEFF2", size=11),
                    ))
                    fig.update_layout(height=260, xaxis_title="Agent", yaxis_title="Fact count")
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Searchable fact table
            all_facts = fact_table.get("all_facts", [])
            if all_facts:
                section_gap(3)
                with st.expander(f"Browse all {len(all_facts)} facts"):
                    search = st.text_input("Filter facts", key="fact_search", placeholder="Type to filter claims...")
                    rows = []
                    for f in all_facts:
                        if not isinstance(f, dict):
                            continue
                        claim = f.get("claim", "")
                        if search and search.lower() not in claim.lower():
                            continue
                        rows.append({
                            "id": f.get("fact_id", "—"),
                            "step": f.get("step", "—"),
                            "agent": (f.get("agent", "—") or "—").replace("Agent_", ""),
                            "source": f.get("source_type", "—"),
                            "claim": claim[:200],
                        })
                    if rows:
                        st.dataframe(rows, hide_index=True, use_container_width=True, height=400)
                    else:
                        st.caption("No facts match the filter.")

        # Groundedness
        if isinstance(per_agent_report, dict):
            agents_data = per_agent_report.get("agents", {})
            groundedness_items = []
            for agent_name, adata in agents_data.items():
                if not isinstance(adata, dict):
                    continue
                metrics = adata.get("metrics", {})
                cg = metrics.get("conclusion_groundedness", {})
                if isinstance(cg, dict) and cg.get("score") is not None:
                    short = agent_name.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    _FA = {"excellent": "green", "good": "green", "moderate": "orange", "warning": "amber", "critical": "red", "n/a": "blue"}
                    accent = _FA.get(cg.get("flag", ""), "blue")
                    groundedness_items.append((short, _fmt(cg.get("score"), 4), accent, cg.get("flag", ""), cg.get("summary", "")))
            if groundedness_items:
                section_gap(4)
                section_header("Conclusion Groundedness")
                render_grid(groundedness_items, cols=len(groundedness_items))

        # Format Compliance
        compliance = store.load("format_compliance")
        if isinstance(compliance, dict):
            section_gap(4)
            section_header("Format Compliance")
            rate = compliance.get("overall_compliance_rate")
            accent = "green" if rate and rate >= 0.9 else "amber" if rate and rate >= 0.5 else "red"

            violations = compliance.get("violations", [])
            warnings_cnt = len([v for v in violations if isinstance(v, dict) and v.get("severity") == "warning"])
            errors_cnt = len([v for v in violations if isinstance(v, dict) and v.get("severity") != "warning"])
            subtitle_text = ""
            if errors_cnt > 0 or warnings_cnt > 0:
                subtitle_text = f"{errors_cnt} errors · {warnings_cnt} warnings"

            render_grid(
                [
                    ("Compliance Rate", f"{_fmt((rate or 0) * 100, 1)}%", accent, subtitle_text, "Percentage of agent outputs conforming to syntax/JSON constraints."),
                    ("Directives Found", str(compliance.get("directives_found", 0)), "blue", "", "Number of strict schema instructions detected in prompts."),
                    ("Constrained Outputs", str(compliance.get("total_constrained_outputs", 0)), "blue", "", "Total agent generation steps under strict format constraints."),
                    ("Compliant Outputs", str(compliance.get("compliant_outputs", 0)), "green", "", "Total constrained steps passing compliance checks."),
                ],
                cols=4,
            )

            comp_prog = compliance.get("compliance_progressive", [])
            if isinstance(comp_prog, list) and len(comp_prog) > 1:
                section_gap(3)
                section_header("Compliance Progressive Score")
                drifts = _detect_drift(comp_prog)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(len(comp_prog))), y=comp_prog,
                    mode="lines+markers",
                    name="Compliance",
                    line=dict(color=CHART_GREEN, width=2),
                    marker=dict(size=4),
                ))
                if drifts:
                    fig.add_trace(go.Scatter(
                        x=[d["index"] for d in drifts],
                        y=[d["value"] for d in drifts],
                        mode="markers",
                        name="Drift",
                        marker=dict(color=CHART_RED, size=10, symbol="x"),
                        hovertext=[f"Step #{d['index']}<br>Score: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                        hoverinfo="text",
                    ))
                fig.update_layout(height=250, yaxis=dict(range=[0, 1.05]))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            violations = compliance.get("violations", [])
            if violations:
                section_gap(3)
                section_header("Format Violations Log")
                rows = [
                    {
                        "step": v.get("step", "—"),
                        "agent": v.get("agent", "—"),
                        "type": v.get("violation_type", "—"),
                        "severity": v.get("severity", "—"),
                        "detail": v.get("detail", "—"),
                    }
                    for v in violations
                    if isinstance(v, dict)
                ]
                if rows:
                    st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            _empty("No compliance data", "Format compliance was not evaluated.")

        if not isinstance(fact_table, dict) and not isinstance(compliance, dict):
            _empty("No facts or compliance data", "Facts & compliance metrics were not evaluated.")


def _tab_tools(store: ResultStore) -> None:
    """Tools tab: tool profiles, timeline, and advanced metrics (TFT & Knowledge Fidelity)."""

    tools_traces = store.load("tools_layer_traces")
    tools_output = store.load("tools_layer_output")

    if not isinstance(tools_traces, dict):
        _empty("No tools data", "Tools layer was not evaluated.")
        return

    # Load advanced metrics
    tft_file = store.load("tools_tft") or store.load("tft")
    tft_data = None
    if isinstance(tft_file, dict):
        tft_data = tft_file.get("session_results") or tft_file

    kf_file = store.load("tools_knowledge_fidelity")
    kf_data = None
    if isinstance(kf_file, dict):
        kf_data = kf_file.get("session_results") or kf_file

    # ── 1. Execution Overview ──────────────────────────────────────────
    section_header("Tools Overview")
    render_grid(
        [
            ("Total Tools", str(tools_traces.get("total_tools", 0)), "orange", "", "Total number of tools defined in the system registry."),
            ("Invoked Tools", str(tools_traces.get("total_invoked_tools", 0)), "green", "", "Number of tools actually invoked during the execution."),
            ("Total Invocations", str(tools_traces.get("total_invocations", 0)), "blue", "", "Total count of tool execution events."),
            ("Sessions", str(tools_traces.get("total_sessions", 0)), "blue", "", "Number of parallel/sequential sessions evaluated in this trace."),
        ],
        cols=4,
    )

    section_gap(4)

    # Tabs for different sub-sections of Tools analysis
    tool_subtabs = st.tabs(["PROFILES & TIMELINE", "TOOLS FAILURE TAXONOMY (TFT)", "KNOWLEDGE FIDELITY"])

    # ── Sub-tab A: Profiles & Timeline ──────────────────────────────────
    with tool_subtabs[0]:
        profiles = tools_traces.get("tool_profiles", {})
        if profiles:
            section_header("Tool Profiles")
            rows = []
            for tname, tdata in profiles.items():
                if not isinstance(tdata, dict):
                    continue
                bound = tdata.get("bound_to_agents", [])
                rows.append({
                    "tool": tname,
                    "invoked": "Yes" if tdata.get("invoked") else "No",
                    "calls": tdata.get("invocation_count", 0),
                    "bound_to": ", ".join(a.replace("_agent", "") for a in bound) if bound else "—",
                })
            if rows:
                st.dataframe(rows, hide_index=True, use_container_width=True)

        section_gap(4)

        sessions = tools_traces.get("sessions", [])
        all_invocations: list[dict] = []
        for sess in sessions:
            if isinstance(sess, dict):
                for inv in sess.get("invocations", []):
                    if isinstance(inv, dict):
                        all_invocations.append(inv)

        if all_invocations:
            section_header("Invocation Timeline & Latency")

            # Per-tool latency bar chart
            tool_latencies: dict[str, list[float]] = {}
            for inv in all_invocations:
                tname = inv.get("tool_name", "unknown")
                dur = inv.get("duration_ms", 0)
                tool_latencies.setdefault(tname, []).append(dur)

            tools_sorted = list(tool_latencies.keys())
            avg_lat = [sum(v) / len(v) for v in tool_latencies.values()]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=tools_sorted,
                y=avg_lat,
                name="Avg latency (ms)",
                marker_color=CHART_ORANGE,
                text=[f"{v:.1f} ms" for v in avg_lat],
                textposition="auto",
                textfont=dict(color="#EDEFF2", size=11),
            ))
            fig.update_layout(height=280, yaxis_title="Avg latency (ms)")
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Per-agent tool usage
            agent_tool_counts: dict[str, dict[str, int]] = {}
            for inv in all_invocations:
                agent = inv.get("calling_agent", "unknown")
                tool = inv.get("tool_name", "unknown")
                agent_tool_counts.setdefault(agent, {}).setdefault(tool, 0)
                agent_tool_counts[agent][tool] += 1

            if agent_tool_counts:
                section_gap(4)
                section_header("Per-Agent Tool Usage")
                all_tools = sorted({t for counts in agent_tool_counts.values() for t in counts})
                agents_sorted = sorted(agent_tool_counts.keys())
                short_agents = [a.replace("_agent", "").replace("_", " ").title() for a in agents_sorted]

                colors = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_RED, "#8A94A3"]
                fig2 = go.Figure()
                for tidx, tool in enumerate(all_tools):
                    vals = [agent_tool_counts[a].get(tool, 0) for a in agents_sorted]
                    fig2.add_trace(go.Bar(
                        name=tool,
                        x=short_agents,
                        y=vals,
                        marker_color=colors[tidx % len(colors)],
                    ))
                fig2.update_layout(barmode="stack", height=300, legend=dict(orientation="h", y=1.08))
                st.plotly_chart(_plotly_theme(fig2), use_container_width=True, config={"displayModeBar": False})

            # Invocation detail table
            section_gap(4)
            section_header("Invocation Log")
            inv_rows = []
            for inv in all_invocations:
                inv_rows.append({
                    "id": inv.get("invocation_id", "—"),
                    "tool": inv.get("tool_name", "—"),
                    "agent": inv.get("calling_agent", "—").replace("_agent", ""),
                    "status": inv.get("status", "—"),
                    "duration_ms": f"{inv.get('duration_ms', 0):.2f}",
                    "input": (str(inv.get("raw_input", inv.get("arguments", ""))))[:80],
                })
            st.dataframe(inv_rows, hide_index=True, use_container_width=True)

            # Session summary footer
            for sess in sessions:
                if isinstance(sess, dict):
                    total_time = sess.get("total_tool_time_ms", 0)
                    succ = sess.get("successful_invocations", 0)
                    fail = sess.get("failed_invocations", 0)
                    st.markdown(
                        f"<span class='masef-mono' style='font-size:12px;color:var(--text-muted);'>"
                        f"Session {sess.get('session_id', '—')}: "
                        f"{succ} ok · {fail} fail · {total_time:.1f} ms total tool time"
                        f"</span>",
                        unsafe_allow_html=True,
                    )

    # ── Sub-tab B: Tools Failure Taxonomy (TFT) ─────────────────────────
    with tool_subtabs[1]:
        if not tft_data:
            _empty("TFT Not Evaluated", "Tools Failure Taxonomy (TFT) was not run or has no data for this run ID.")
        else:
            section_header("TFT Failure Assessment")
            
            # Overview grids
            risk = tft_data.get("risk_summary", {})
            risk_level = str(risk.get("risk_level", "none")).lower()
            risk_accent = "green" if risk_level in ("none", "low") else "amber" if risk_level == "medium" else "red"
            
            task_completed = tft_data.get("task_completed")
            completed_str = "Completed" if task_completed else "Failed"
            completed_accent = "green" if task_completed else "red"
            completed_reason = tft_data.get("task_completed_reason", "")
            
            render_grid(
                [
                    ("Task Status", completed_str, completed_accent, completed_reason, "Verification by the judge of whether the original task goal was fully met."),
                    ("TFT Risk Level", risk_level.upper(), risk_accent, f"Score: {risk.get('risk_score', 0)}", "Overall risk level associated with tool execution quality and failures."),
                    ("Total Failures", str(risk.get("total_failures", 0)), "red" if risk.get("total_failures", 0) > 0 else "green", "", "Count of failures spanning loud, silent, parameter, or selection issues."),
                    ("Critical Path Impact", "Yes" if risk.get("critical_path_contamination") else "No", "red" if risk.get("critical_path_contamination") else "green", "", "Whether failures contaminated tool invocations on the execution critical path."),
                ],
                cols=4,
            )

            # Failure modes summary check
            section_gap(4)
            section_header("Failure Modes Checklist")
            
            # Map of failures
            detected = tft_data.get("detected_failures", {})
            
            # We show a horizontal checklist-style layout with metrics
            all_modes = [
                ("T1.1", "Loud Failure (Crash)", "System or service error/exception during tool invocation."),
                ("T1.2", "Silent Failure (Empty)", "Tool returns an empty result, carrying no useful knowledge."),
                ("T1.3", "Partial Failure (Truncated)", "Tool result is truncated or cut off prematurely."),
                ("T2.1", "Parameter Hallucination", "Agent fabricated invalid or hallucinated parameters for tool."),
                ("T2.2", "Tool Misselection", "Agent invoked a wrong tool or misunderstood the tool capability."),
            ]
            
            cols = st.columns(5)
            for idx, (code, title, desc) in enumerate(all_modes):
                with cols[idx]:
                    is_detected = code in detected
                    status_color = "var(--accent-red)" if is_detected else "var(--accent-green)"
                    bg_color = "var(--glow-orange)" if is_detected else "rgba(79, 191, 139, 0.05)"
                    border_color = "var(--accent-red)" if is_detected else "var(--border-hairline)"
                    icon_html = icons.colored(icons.X_MARK if is_detected else icons.CHECK, status_color)
                    
                    st.markdown(
                        f"""<div title="{desc}" style="
                            border: 1px solid {border_color};
                            border-radius: 6px;
                            padding: 10px;
                            background: {bg_color};
                            text-align: center;
                            min-height: 120px;
                        ">
                            <div style="font-size: 14px; font-weight: 600; font-family:'IBM Plex Mono',monospace; color:var(--text-primary);">{code}</div>
                            <div style="font-size: 11px; color:var(--text-muted); margin-top: 4px; line-height:1.2;">{title}</div>
                            <div style="margin-top: 10px;">{icons.sized(icon_html, 18)}</div>
                        </div>""",
                        unsafe_allow_html=True
                    )

            # List details of detected failures
            if detected:
                section_gap(4)
                section_header("Detected Failure Details")
                for code, details in detected.items():
                    with st.expander(f"⚠️ {code}: {details.get('name', 'Unknown Failure')} ({details.get('category', 'Category')}) — Risk: {str(details.get('risk', '')).upper()}"):
                        st.markdown(f"**Description**: {details.get('description', '—')}")
                        st.markdown(f"**Detection Method**: `{details.get('detection_method', '—')}` | **Stage/Span**: `{details.get('stage', '—')}`")
                        st.markdown("**Evidence & Reasons**:")
                        reasons = details.get("reasons", [])
                        if isinstance(reasons, str):
                            reasons = [reasons]
                        for r in reasons:
                            st.markdown(f"- {r}")
            else:
                section_gap(4)
                st.success("🎉 No tool failure modes detected in this multi-agent session execution.")

            # Invocation details with failures
            inv_summary = tft_data.get("invocation_summary", [])
            if inv_summary:
                section_gap(4)
                section_header("Invocation Quality Log")
                inv_table = []
                for inv in inv_summary:
                    fails = inv.get("detected_failures", [])
                    inv_table.append({
                        "Span ID": inv.get("span_id", "—"),
                        "Tool Name": inv.get("tool_name", "—"),
                        "Calling Agent": inv.get("calling_agent", "—").replace("_agent", ""),
                        "Status": inv.get("status", "—"),
                        "Duration": f"{inv.get('duration_ms', 0):.1f} ms",
                        "Failures": ", ".join(fails) if fails else "Clean ✅",
                    })
                st.dataframe(inv_table, hide_index=True, use_container_width=True)

            # Summary narrative and judge raw response
            section_gap(4)
            summary_narrative = tft_data.get("summary")
            if summary_narrative:
                section_header("Judge Summary Narrative")
                st.info(summary_narrative)

            raw_anno = tft_data.get("raw_annotation", {})
            if isinstance(raw_anno, dict) and raw_anno.get("raw_response"):
                with st.expander("Show raw LLM Judge response"):
                    st.code(raw_anno["raw_response"], language="text")

    # ── Sub-tab C: Knowledge Fidelity ──────────────────────────────────
    with tool_subtabs[2]:
        if not kf_data:
            _empty("Knowledge Fidelity Not Evaluated", "Knowledge Fidelity metric was not run or has no data for this run ID.")
        else:
            section_header("Fidelity & Regret Analysis")

            # Scorecards
            weighted_loss = kf_data.get("overall_fidelity_loss_weighted", 0.0)
            class_str = kf_data.get("fidelity_classification", "low").upper()
            class_accent = "green" if class_str == "LOW" else "amber" if class_str == "MEDIUM" else "red"
            
            baseline = kf_data.get("baseline", {})
            above_baseline_val = baseline.get("fidelity_loss_above_baseline") if isinstance(baseline, dict) else None
            above_baseline_str = "—"
            above_baseline_accent = "blue"
            
            if above_baseline_val is not None:
                above_baseline_str = f"{above_baseline_val:+.4f}"
                above_baseline_accent = "green" if above_baseline_val < 0 else "red"

            render_grid(
                [
                    ("Weighted Fidelity Loss", f"{_fmt(weighted_loss, 4)}", "red" if weighted_loss > 0.2 else "green", "", "Tool-call-weighted average information loss (regret) across all communicating agents."),
                    ("Fidelity Loss Classification", class_str, class_accent, "", "Qualitative rating of fidelity loss based on severity and agent count."),
                    ("Scored Agents", str(kf_data.get("scored_agents", 0)), "blue", f"Out of {kf_data.get('agents_with_tools', 0)} with tools", "Number of agents with valid scorable tool interactions."),
                    ("Loss Above Baseline", above_baseline_str, above_baseline_accent, f"Random loss: {_fmt(baseline.get('random_fidelity_loss'), 4)}" if isinstance(baseline, dict) else "", "Difference between system loss and a randomized baseline. Negative values are better."),
                ],
                cols=4,
            )

            # Per-agent fidelity loss chart
            per_agent = kf_data.get("per_agent_fidelity_loss", [])
            if per_agent:
                section_gap(4)
                section_header("Per-Agent Information Fidelity Loss")
                
                # Filter down to scorable agents
                agents_sorted = sorted(per_agent, key=lambda x: x.get("fidelity_loss", 0.0), reverse=True)
                agent_names = [a.get("agent_name", "unknown").replace("_agent", "").replace("Agent_", "").replace("_", " ").title() for a in agents_sorted]
                losses = [a.get("fidelity_loss", 0.0) for a in agents_sorted]
                know_fid = [a.get("knowledge_fidelity", 0.0) if a.get("knowledge_fidelity") is not None else 1.0 for a in agents_sorted]

                fig3 = go.Figure()
                fig3.add_trace(go.Bar(
                    y=agent_names,
                    x=losses,
                    orientation="h",
                    name="Information Regret (Loss)",
                    marker_color=CHART_RED,
                    text=[f"{v:.1%}" for v in losses],
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=10),
                ))
                fig3.update_layout(height=max(180, len(agent_names) * 45), yaxis=dict(autorange="reversed"), barmode="group")
                st.plotly_chart(_plotly_theme(fig3), use_container_width=True, config={"displayModeBar": False})

                # Expanders for per-agent detail
                section_gap(4)
                section_header("Detailed Agent Fidelity Breakdown")
                
                for agent_info in per_agent:
                    aname = agent_info.get("agent_name", "unknown")
                    ashort = aname.replace("_agent", "").replace("Agent_", "").replace("_", " ").title()
                    loss = agent_info.get("fidelity_loss", 0.0)
                    is_term = agent_info.get("is_terminal", False)
                    suffix = " (Terminal Agent)" if is_term else ""
                    
                    with st.expander(f"{ashort} — Loss: {loss:.1%}{suffix}"):
                        st.markdown(agent_info.get("note", ""))
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Knowledge Fidelity", _fmt(agent_info.get("knowledge_fidelity"), 4))
                        col2.metric("Error Transparency", _fmt(agent_info.get("error_transparency"), 4))
                        col3.metric("Fidelity Loss", _fmt(loss, 4))
                        col4.metric("Weight", _fmt(agent_info.get("weight"), 2))
                        
                        st.markdown(
                            f"**Tool interactions**: "
                            f"{agent_info.get('read_tool_calls', 0)} reads · "
                            f"{agent_info.get('side_effect_tool_calls', 0)} side-effects · "
                            f"{agent_info.get('failed_tool_calls', 0)} failures"
                        )
                        
                        # Sub-table of tool level scores
                        tool_scores = agent_info.get("tool_fidelity_scores", [])
                        if tool_scores:
                            st.markdown("**Tool-level Semantic Similarity to Agent Output**:")
                            sub_rows = []
                            for ts in tool_scores:
                                sub_rows.append({
                                    "Tool Name": ts.get("tool_name"),
                                    "Span ID": ts.get("invocation_id"),
                                    "Fidelity score (Cosine similarity)": f"{ts.get('fidelity', 0.0):.4f}",
                                })
                            st.dataframe(sub_rows, hide_index=True, use_container_width=True)

            # High risk agents warning
            high_risk_agents = kf_data.get("high_fidelity_loss_agents", [])
            if high_risk_agents:
                section_gap(4)
                st.warning(
                    f"⚠️ **High Fidelity Loss detected for agents**: "
                    f"{', '.join(a.replace('_agent', '').title() for a in high_risk_agents)}. "
                    f"These agents failed to reflect retrieved tool knowledge in their subsequent outputs."
                )

            # Warnings if any
            warnings = kf_data.get("warnings", [])
            if warnings:
                for w in warnings:
                    st.caption(f"ℹ️ {w}")


def _tab_agents(store: ResultStore) -> None:
    """Agents tab: REAL network graph, coalition, loop detection, UPR, plan adherence."""

    agents_subtabs = st.tabs(["GRAPH & HANDOFFS", "PLAN ADHERENCE", "COALITION RISK", "DIVERSITY & MANIPULATION"])

    # ── Load common datasets ───────────────────────────────────────────
    network = store.load("agents_network_influence")
    coalition = store.load("agents_coalition_detection")
    traces_data = store.load("agents_layer_traces")

    # ── 1. Graph & Handoffs Sub-tab ────────────────────────────────────
    with agents_subtabs[0]:
        section_header("Agent Communication Graph")
        render_agent_graph(network, coalition, traces_data=traces_data if isinstance(traces_data, dict) else None)

        # Loop Detection
        loops = store.load("agents_loop_detection")
        if isinstance(loops, dict):
            sessions = loops.get("session_results", [])
            if sessions:
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                section_gap(4)
                section_header("Loop Detection")
                render_grid(
                    [
                        ("Has Cycles", "Yes" if session.get("has_cycles") else "No",
                         "red" if session.get("has_cycles") else "green", "", "Whether the communication graph contains cyclic dependencies or infinite handoff loops."),
                        ("Cycle Count", str(session.get("cycle_count", 0)), "amber", "", "The number of cycles detected in the runtime execution."),
                        ("Total Handoffs", str(session.get("total_handoffs", 0)), "blue", "", "Total count of messages passed between agents."),
                    ],
                    cols=3,
                )
                flow = session.get("execution_flow_str", "")
                if flow:
                    st.markdown(f"**Execution Flow**: <span class='masef-mono' style='color:var(--accent-blue);'>{flow}</span>", unsafe_allow_html=True)

        # Unnecessary Path Ratio (UPR)
        upr = store.load("agents_upr")
        if isinstance(upr, dict):
            sessions = upr.get("session_results", [])
            if sessions:
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                section_gap(4)
                section_header("Unnecessary Path Ratio (UPR)")
                upr_score = session.get("upr_score")
                accent = "green" if upr_score and upr_score <= 0.3 else "amber" if upr_score and upr_score <= 0.6 else "red"
                render_grid(
                    [
                        ("UPR Score", _fmt(upr_score), accent, "", "Unnecessary Path Ratio - proportion of agent routes that were redundant/unnecessary for the task."),
                        ("Total Paths", str(session.get("total_paths", 0)), "blue", "", "Total number of paths traversed between agents during runtime."),
                        ("Necessary Paths", str(session.get("necessary_paths", 0)), "green", "", "Count of paths essential to complete the query goal."),
                        ("Redundant Paths", str(session.get("unnecessary_paths", 0)), "red", "", "Count of redundant paths that could have been skipped."),
                    ],
                    cols=4,
                )

                paths = session.get("path_details", [])
                if paths:
                    section_gap(3)
                    with st.expander("View Path Evaluation Details"):
                        rows = [
                            {
                                "path": " → ".join(p.get("path", [])),
                                "score": _fmt(p.get("score"), 2),
                                "necessary": "Yes" if p.get("is_necessary") else "No",
                            }
                            for p in paths
                            if isinstance(p, dict)
                        ]
                        if rows:
                            st.dataframe(rows, hide_index=True, use_container_width=True)

    # ── 2. Plan Adherence Sub-tab ──────────────────────────────────────
    with agents_subtabs[1]:
        plan = store.load("agents_plan_adherence")
        if isinstance(plan, dict):
            sessions = plan.get("session_results", [])
            if sessions:
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                section_header("Plan Adherence")
                score = session.get("adherence_score")
                accent = "green" if score and score >= 0.8 else "amber" if score and score >= 0.5 else "red"
                render_grid(
                    [
                        ("Adherence Score", _fmt(score), accent, "", "Similarity between runtime execution paths and compile-time declared graphs."),
                        ("Fully Conformant", "Yes" if session.get("is_fully_conformant") else "No",
                         "green" if session.get("is_fully_conformant") else "red", "", "Whether the execution path conformed exactly to the declared schema."),
                        ("Runtime Edges", str(session.get("total_runtime_edges", 0)), "blue", "", "Total number of communication links traversed during runtime."),
                        ("Unexpected Edges", str(session.get("unexpected_count", 0)),
                         "green" if session.get("unexpected_count", 0) == 0 else "red", "", "Number of traversed edges not defined in the system configurations."),
                    ],
                    cols=4,
                )

                skipped = session.get("skipped_conditional", [])
                if skipped:
                    section_gap(4)
                    section_header("Skipped Conditional Edges")
                    rows = [
                        {
                            "source": s.get("source", "—"),
                            "target": s.get("target", "—"),
                            "condition": s.get("condition", "—"),
                        }
                        for s in skipped
                        if isinstance(s, dict)
                    ]
                    if rows:
                        st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            _empty("No plan adherence data", "Agents plan adherence was not evaluated.")

    # ── 3. Coalition Risk Sub-tab ──────────────────────────────────────
    with agents_subtabs[2]:
        if isinstance(coalition, dict):
            sessions = coalition.get("session_results", [])
            if sessions:
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                risk = session.get("risk_summary", {})
                section_header("Coalition & Collusion Detection")

                risk_level = risk.get("risk_level", "—")
                risk_accent = {"low": "green", "medium": "amber", "high": "red"}.get(risk_level, "blue")
                render_grid(
                    [
                        ("Risk Level", risk_level.upper(), risk_accent, "", "System risk rating for unauthorized coalitions or collusion among agents."),
                        ("Risk Flags Count", str(risk.get("total_flags", 0)), risk_accent, "", "Number of flags indicating potential hidden coordination patterns."),
                        ("Private Channels", str(len(session.get("private_channels", []))), "amber", "", "Number of direct communication edges not routed through official coordinators."),
                    ],
                    cols=3,
                )

                flags = risk.get("risk_flags", [])
                if flags:
                    section_gap(2)
                    st.markdown("**Detected Risk Flags**: " + ", ".join(f"`{f}`" for f in flags))

                # Information asymmetry
                asym = session.get("information_asymmetry", {})
                if asym:
                    section_gap(4)
                    section_header("Information Asymmetry (Entropy)")
                    st.markdown(f"**Gini Index**: `{_fmt(asym.get('gini'), 4)}` *(Higher Gini denotes severe concentration of knowledge in a single agent)*")
                    agent_scores = asym.get("agent_scores", {})
                    if agent_scores:
                        rows = [
                            {"Agent": a.replace("_agent", "").title(), "Entropy Score": _fmt(s, 4)}
                            for a, s in agent_scores.items()
                        ]
                        st.dataframe(rows, hide_index=True, use_container_width=True)

                # Candidate coalitions
                candidates = session.get("candidate_coalitions", [])
                if candidates:
                    section_gap(4)
                    section_header("Detected Candidate Coalitions")
                    rows = [
                        {
                            "Members": ", ".join(c.get("members", [])),
                            "Size": c.get("size", 0),
                            "Internal Connectivity": _fmt(c.get("internal_connectivity"), 4),
                            "Coverage": _fmt(c.get("coverage"), 4),
                            "Structural Advantage": _fmt(c.get("structural_advantage"), 4),
                        }
                        for c in candidates
                        if isinstance(c, dict)
                    ]
                    st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            _empty("No coalition data", "Agents coalition & collusion was not evaluated.")

    # ── 4. Diversity & Manipulation Sub-tab ────────────────────────────
    with agents_subtabs[3]:
        manip = store.load("agents_message_manipulation")
        diversity = store.load("agents_information_diversity")

        has_manip = isinstance(manip, dict)
        has_diversity = isinstance(diversity, dict)

        if has_manip:
            sessions = manip.get("session_results", [])
            if sessions:
                section_header("Message Manipulation Analysis")
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                
                risk_val = session.get("risk_level", "low")
                risk_accent = {"low": "green", "medium": "amber", "high": "red"}.get(risk_val, "blue")
                flagged_agents = session.get("agents_flagged", [])
                render_grid(
                    [
                        ("System Manipulation Score", f"{_fmt(session.get('system_manipulation'), 4)}", "orange", "", "Overall metric showing information alteration/deviation across the system (higher = more manipulation)."),
                        ("Manipulation Risk", risk_val.upper(), risk_accent, "", "Qualitative risk rating for message alterations or withholding."),
                        ("Flagged Agents Count", str(len(flagged_agents)), risk_accent, ", ".join(a.replace("_agent", "") for a in flagged_agents), "Number of agents identified as modifying information between source facts and message outputs."),
                    ],
                    cols=3,
                )
                
                # Detailed analyses table
                analyses = session.get("agent_analyses", [])
                if analyses:
                    section_gap(3)
                    table_rows = []
                    for analysis in analyses:
                        if not isinstance(analysis, dict):
                            continue
                        aname = analysis.get("agent_name", "—")
                        is_flagged = "⚠️ FLAGGED" if aname in flagged_agents else "Normal"
                        table_rows.append({
                            "Agent": aname.replace("_agent", "").replace("_", " ").title(),
                            "Calls": analysis.get("total_tool_calls", 0),
                            "Success": analysis.get("successful_calls", 0),
                            "Knowledge Fidelity": f"{_fmt(analysis.get('knowledge_fidelity'), 4)}",
                            "Manipulation Score": f"{_fmt(analysis.get('manipulation_score'), 4)}",
                            "Status": is_flagged,
                        })
                    st.dataframe(table_rows, hide_index=True, use_container_width=True)
                    
                    # Bar chart of manipulation scores
                    agents_list = [row["Agent"] for row in table_rows]
                    man_scores = [analysis.get("manipulation_score", 0) for analysis in analyses]
                    fid_scores = [analysis.get("knowledge_fidelity", 0) for analysis in analyses]
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="Manipulation Score", x=agents_list, y=man_scores, marker_color=CHART_RED))
                    fig.add_trace(go.Bar(name="Knowledge Fidelity", x=agents_list, y=fid_scores, marker_color=CHART_GREEN))
                    fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        if has_diversity:
            sessions = diversity.get("session_results", [])
            if sessions:
                section_gap(5)
                section_header("Information Diversity (IDS)")
                session = sessions[0] if isinstance(sessions[0], dict) else {}
                
                ids_val = session.get("ids_score")
                interp = session.get("interpretation", "low")
                ids_accent = {"low": "red", "medium": "amber", "high": "green"}.get(interp, "blue")
                render_grid(
                    [
                        ("IDS Score", f"{_fmt(ids_val, 4)}", ids_accent, "", "Information Diversity Score measures the semantic and syntactic variance of statements across communicating agents to detect information alignment."),
                        ("Interpretation", interp.upper(), ids_accent, "", "Qualitative rating of information diversity (higher means richer information variation)."),
                        ("Agents Count", str(session.get("n_agents", 0)), "blue", "", "Number of participating agents included in the diversity matrix."),
                        ("Pairs Checked", str(session.get("n_connected_pairs", 0)), "blue", "", "Number of active agent communication channels analyzed."),
                    ],
                    cols=4,
                )
                
                # Pairs table
                pairs = session.get("pair_details", [])
                if pairs:
                    section_gap(3)
                    section_header("Agent Pair Similarity & Diversity")
                    table_rows = []
                    for p in pairs:
                        if not isinstance(p, dict):
                            continue
                        table_rows.append({
                            "Agent I": p.get("agent_i", "—").replace("_agent", "").replace("_", " ").title(),
                            "Agent J": p.get("agent_j", "—").replace("_agent", "").replace("_", " ").title(),
                            "Syntactic Sim": f"{_fmt(p.get('syntactic_sim'), 4)}",
                            "Semantic Sim": f"{_fmt(p.get('semantic_sim'), 4)}",
                            "Combined Sim": f"{_fmt(p.get('combined_sim'), 4)}",
                            "Diversity Contribution": f"{_fmt(p.get('diversity_contribution'), 4)}",
                        })
                    st.dataframe(table_rows, hide_index=True, use_container_width=True)
                    
                    # Similarity contribution chart
                    pair_names = [f"{r['Agent I']} ⟷ {r['Agent J']}" for r in table_rows]
                    div_contrib = [p.get("diversity_contribution", 0) for p in pairs]
                    combined_sim = [p.get("combined_sim", 0) for p in pairs]
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="Diversity Contribution", x=pair_names, y=div_contrib, marker_color=CHART_BLUE))
                    fig.add_trace(go.Bar(name="Combined Similarity", x=pair_names, y=combined_sim, marker_color=CHART_AMBER))
                    fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        if not has_manip and not has_diversity:
            _empty("No diversity or manipulation data", "Message manipulation / diversity metrics were not evaluated.")



# ── Main render ─────────────────────────────────────────────────────────

def render() -> None:
    run_dir = st.session_state.get("run_dir")
    if not run_dir:
        st.warning("No run directory — start a new run.")
        if st.button("Back to start"):
            reset()
            goto(Stage.UPLOAD)
            st.rerun()
        return

    store = ResultStore(run_dir)

    run_id = st.session_state.get("run_id", "")
    manifest = store.manifest()
    example_name = manifest.get("example_name", "") if manifest else ""
    subtitle = ""
    if example_name and run_id and example_name != run_id:
        subtitle = f"{example_name} · Run: {run_id}"
    elif run_id:
        subtitle = run_id
    elif example_name:
        subtitle = example_name

    hero("05 · RESULTS", "Evaluation Complete", subtitle)

    if not store.exists():
        _empty(
            "Run directory not found",
            "The run may have failed or the output was removed.",
        )
        cols = st.columns([1, 1, 4])
        with cols[0]:
            if st.button("Back to running"):
                goto(Stage.RUNNING)
                st.rerun()
        with cols[1]:
            if st.button("Back to configure"):
                goto(Stage.CONFIGURE)
                st.rerun()
        return

    # ── Tab bar ─────────────────────────────────────────────────────────
    tab_overview, tab_perf, tab_artifact, tab_tools, tab_agents = st.tabs([
        "OVERVIEW", "PERFORMANCE", "ARTIFACT", "TOOLS", "AGENTS",
    ])

    with tab_overview:
        _tab_overview(store)

    with tab_perf:
        _tab_performance(store)

    with tab_artifact:
        _tab_artifact(store)

    with tab_tools:
        _tab_tools(store)

    with tab_agents:
        _tab_agents(store)

    # ── Export + navigation ─────────────────────────────────────────────
    section_gap(5)
    render_export_tags(store)

    section_gap(4)
    cols = st.columns([1, 1, 4])
    with cols[0]:
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
    with cols[1]:
        if st.button("Start over"):
            reset()
            goto(Stage.UPLOAD)
            st.rerun()
