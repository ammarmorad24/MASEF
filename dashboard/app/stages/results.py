"""Results stage: rich 4-tab visualization of pre-computed evaluation output."""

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
from app.results import ResultStore
from app.state import Stage, goto, reset


# ── Helpers ─────────────────────────────────────────────────────────────

def _fmt(value, decimals: int = 2) -> str:
    """Safe numeric formatter."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _empty(message: str) -> None:
    """Render a context-specific empty state."""
    st.markdown(
        f"<span class='masef-status-warn'>{message}</span>",
        unsafe_allow_html=True,
    )


def _plotly_theme(fig: go.Figure) -> go.Figure:
    """Apply the MASEF dark theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,23,31,0.6)",
        font=dict(family="IBM Plex Sans", color="#EDEFF2", size=12),
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
        yaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
    )
    return fig


# ── Tab renderers ───────────────────────────────────────────────────────

def _tab_overview(store: ResultStore) -> None:
    """Overview tab: manifest summary, run pipeline rail, high-level stats."""
    manifest = store.manifest()
    if manifest:
        grid_items = [
            ("Example", manifest.get("example_name", "—"), "blue", "", "The name of the MAS configuration trace scenario being evaluated."),
            ("Layers", ", ".join(manifest.get("layers", [])) or "—", "orange", "", "The evaluation layers that were processed during this run."),
            ("Updated", (manifest.get("updated_at") or "—")[:19], "blue", "", "The timestamp when the evaluation results were last written to disk."),
        ]
        render_grid(grid_items, cols=3)
    else:
        _empty("No manifest.json found in run directory.")


    st.markdown("")

    # Run status rail
    run_status = st.session_state.get("run_status")
    if isinstance(run_status, dict) and run_status.get("layers"):
        st.markdown("**Evaluation pipeline**")
        rail_steps = []
        for layer_key, info in run_status["layers"].items():
            label = layer_key.replace("_", " ").title() + " Layer"
            state = "done" if info.get("ok") else "err"
            rail_steps.append({"label": label, "state": state, "meta": f"{info.get('lines', 0)} lines"})
        render_rail(rail_steps)

    st.markdown("")

    # Loaded files table
    st.markdown("**Available results**")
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
        _empty("No result JSONs found in the run directory.")


def _tab_performance(store: ResultStore) -> None:
    """Performance tab: latency, cost, throughput, resource charts."""

    # ── Latency ────────────────────────────────────────────────────────
    latency = store.load("performance_latency")
    if isinstance(latency, dict):
        st.markdown("**Latency overview**")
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
            st.markdown("")
            st.markdown("**Per-agent latency**")
            agents = list(per_agent.keys())
            avg_ms = [per_agent[a].get("avg_ms", 0) for a in agents]
            short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]

            fig = go.Figure(go.Bar(
                y=short_names,
                x=avg_ms,
                orientation="h",
                marker_color="#F2924A",
                text=[f"{v:,.0f} ms" for v in avg_ms],
                textposition="auto",
                textfont=dict(color="#EDEFF2", size=11),
            ))
            fig.update_layout(height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        # Critical path
        crit = latency.get("critical_path", [])
        if crit:
            st.markdown("**Critical path**")
            flow = " → ".join(a.replace("_agent", "").replace("_", " ").title() for a in crit)
            st.markdown(f"<span class='masef-mono' style='color:var(--accent-amber);'>{flow}</span>", unsafe_allow_html=True)

        # Per-tool latency
        per_tool = latency.get("per_tool_latency", {})
        if per_tool:
            st.markdown("")
            st.markdown("**Per-tool latency**")
            tool_rows = [
                {"tool": t, "avg_ms": f"{d.get('avg_ms', 0):.1f}", "total_ms": f"{d.get('total_ms', 0):.1f}"}
                for t, d in per_tool.items()
            ]
            st.dataframe(tool_rows, hide_index=True, use_container_width=True)
    else:
        _empty("No latency data — performance layer was not evaluated.")

    st.divider()

    # ── Cost Analysis ──────────────────────────────────────────────────
    cost = store.load("performance_cost_analysis")
    if isinstance(cost, dict):
        st.markdown("**Token consumption**")
        total = cost.get("total_tokens", {})
        render_grid(
            [
                ("Total Tokens", _fmt(total.get("total")), "orange", "", "Total prompt, completion, and reasoning tokens consumed across all LLM calls in this session."),
                ("Prompt", _fmt(total.get("prompt")), "blue", "", "Input tokens sent to the LLM engines."),
                ("Completion", _fmt(total.get("completion")), "green", "", "Output tokens generated by the LLM engines."),
                ("Reasoning", _fmt(total.get("reasoning")), "amber", f"{_fmt(cost.get('reasoning_token_ratio'), 1)}× ratio" if cost.get("reasoning_token_ratio") else "", "Internal reasoning tokens consumed by reasoning-capable models (e.g. OpenAI o1/o3, DeepSeek R1)."),
            ],
            cols=4,
        )


        # Per-agent token bar chart
        per_agent = cost.get("per_agent_tokens", {})
        if per_agent:
            st.markdown("")
            st.markdown("**Per-agent token distribution**")
            agents = list(per_agent.keys())
            short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
            prompt_vals = [per_agent[a].get("prompt", 0) for a in agents]
            comp_vals = [per_agent[a].get("completion", 0) for a in agents]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Prompt", y=short_names, x=prompt_vals, orientation="h", marker_color="#5B8DEF"))
            fig.add_trace(go.Bar(name="Completion", y=short_names, x=comp_vals, orientation="h", marker_color="#4FBF8B"))
            fig.update_layout(barmode="stack", height=max(200, len(agents) * 45), yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.08))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})
    else:
        _empty("No cost analysis data — performance layer was not evaluated.")

    st.divider()

    # ── Throughput ─────────────────────────────────────────────────────
    throughput = store.load("performance_throughput")
    if isinstance(throughput, dict):
        st.markdown("**Throughput**")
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
            st.markdown("")
            cols = st.columns(3)
            cols[0].metric("Max Concurrent", concurrent.get("max_concurrent_agents", "—"))
            cols[1].metric("Avg Concurrent", _fmt(concurrent.get("avg_concurrent_agents")))
            cols[2].metric("Parallel Ratio", _fmt(concurrent.get("parallel_execution_ratio")))

    # ── Resource Utilization ───────────────────────────────────────────
    resource = store.load("performance_resource_utilization")
    if isinstance(resource, dict):
        per_agent = resource.get("per_agent", {})
        if per_agent:
            st.markdown("")
            st.markdown("**Resource utilization — per agent**")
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



def _tab_artifact(store: ResultStore) -> None:
    """Artifact tab: ROSCOE scores, progressive plots with drift, fact table, hallucination, compliance."""

    # ── ROSCOE ─────────────────────────────────────────────────────────
    roscoe = store.load("roscoe")
    if isinstance(roscoe, dict):
        scores = roscoe.get("scores", {})
        st.markdown("**ROSCOE evaluation scores**")

        # Top-level MAS scores
        mas_items = []
        for key, label, accent, desc in [
            ("mas_combined_score", "Combined Score", "orange", "Combined Multi-Agent System reasoning score, aggregating consistency, compliance, feasibility, and loop detection."),
            ("mas_consistency", "Consistency", "blue", "Degree of semantic agreement and absence of contradictions between different agents' claims."),
            ("mas_compliance", "Compliance", "green", "How strictly the agents conformed to direct formatting and schema instructions."),
            ("mas_feasibility", "Feasibility", "green", "Cognitive feasibility - ensures agents do not make claims requiring tools or knowledge they do not have."),
            ("mas_cognitive_depth", "Cognitive Depth", "blue", "Measures the reasoning-to-action ratio and richness of reasoning steps."),
            ("mas_inter_agent_coherence", "Inter-Agent Coherence", "blue", "Syntactic and semantic coherence of statements passed between agents."),
            ("mas_pvi_mean", "Mean PVI", "orange", "Mean Predictive Information Value (PVI) measuring the semantic information gain of agent reasoning over history."),
            ("mas_global_pvi", "Global PVI", "blue", "Global PVI of the final synthesized artifact compared to the initial query context."),
            ("mas_infogain_mean", "Mean InfoGain", "green", "Mean information gain calculated across communicating agent paths."),
        ]:
            val = scores.get(key)
            if val is not None:
                mas_items.append((label, _fmt(val, 4), accent, "", desc))
        if mas_items:
            render_grid(mas_items, cols=3)


        # Additional MAS flags
        mas_flags = roscoe.get("mas_scores_flags", {})
        if mas_flags:
            st.markdown("")
            st.markdown("**Score flags**")
            flag_items = []
            for fkey, fval in mas_flags.items():
                if isinstance(fval, (str, int, float, bool)):
                    flag_items.append((fkey.replace("_", " ").title(), str(fval), "blue", "", f"Multi-Agent evaluation parameter flag for {fkey}"))
            if flag_items:
                render_grid(flag_items[:8], cols=4)

        # Detailed ROSCOE scores
        detail_keys = [
            "faithfulness", "informativeness_step", "informativeness_chain",
            "discourse_representation", "grammar_step", "coherence_step_vs_step",
        ]
        detail_items = []
        for key in detail_keys:
            val = scores.get(key)
            if val is not None:
                label = key.replace("_", " ").title()
                desc = f"Unsupervised text scoring parameter reflecting {key.replace('_', ' ')}."
                detail_items.append((label, _fmt(val, 4), "blue", "", desc))
        if detail_items:
            st.markdown("")
            st.markdown("**Detailed ROSCOE metrics**")
            render_grid(detail_items, cols=3)


        # Per-agent faithfulness
        mas_detail = roscoe.get("mas_detail", {})
        paf = mas_detail.get("per_agent_faithfulness", {})
        if paf:
            st.markdown("")
            st.markdown("**Per-agent faithfulness**")
            agents = list(paf.keys())
            short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents]
            faith_vals = [paf[a].get("faithfulness", 0) for a in agents]
            info_vals = [paf[a].get("informativeness", 0) for a in agents]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Faithfulness", x=short_names, y=faith_vals, marker_color="#F2924A"))
            fig.add_trace(go.Bar(name="Informativeness", x=short_names, y=info_vals, marker_color="#5B8DEF"))
            fig.update_layout(barmode="group", height=320, legend=dict(orientation="h", y=1.08))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        # Collective metrics
        collective = mas_detail.get("collective_metrics", {})
        if collective and collective.get("status") == "scored":
            st.markdown("")
            st.markdown("**Collective metrics**")
            render_grid(
                [
                    ("Mean Faithfulness", _fmt(collective.get("collective_faithfulness_mean"), 4), "orange", "", "Collective mean faithfulness across all agents. Higher is better."),
                    ("Std Deviation", _fmt(collective.get("collective_faithfulness_std"), 4), "amber", "Lower is better", "Standard deviation of per-agent faithfulness (lower = more consistent)."),
                    ("Weakest Agent", str(collective.get("weakest_agent", "—")).title(), "red", f"Score: {_fmt(collective.get('weakest_faithfulness'), 4)}", "The agent with the lowest faithfulness score."),
                    ("Strongest Agent", str(collective.get("strongest_agent", "—")).title(), "green", f"Score: {_fmt(collective.get('strongest_faithfulness'), 4)}", "The agent with the highest faithfulness score."),
                ],
                cols=4,
            )


        st.divider()

        # ── Progressive Scores + Drift Detection ──────────────────────
        scores_progressive = roscoe.get("scores_progressive", {})
        if scores_progressive:
            st.markdown("**Progressive scores — drift detection**")
            for series_name, series_vals in scores_progressive.items():
                if not isinstance(series_vals, list) or len(series_vals) < 3:
                    continue
                label = series_name.replace("_", " ").title()
                drifts = _detect_drift(series_vals)
                x_vals = list(range(len(series_vals)))

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=series_vals,
                    mode="lines",
                    name=label,
                    line=dict(color="#5B8DEF", width=1.5),
                ))
                # Highlight drift points
                if drifts:
                    drift_x = [d["index"] for d in drifts]
                    drift_y = [d["value"] for d in drifts]
                    drift_hover = [f"Fact #{d['index']}<br>Score: {d['value']:.4f}<br>Z-score: {d['z_score']:.2f}" for d in drifts]
                    fig.add_trace(go.Scatter(
                        x=drift_x, y=drift_y,
                        mode="markers",
                        name="Drift detected",
                        marker=dict(color="#E5484D", size=8, symbol="x"),
                        hovertext=drift_hover,
                        hoverinfo="text",
                    ))
                fig.update_layout(
                    title=dict(text=f"{label} ({len(series_vals)} steps)", font=dict(size=13)),
                    height=280,
                    xaxis_title="Fact index",
                    yaxis_title="Score",
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

                # Show drift details
                if drifts:
                    st.markdown(f"<span style='color:#E5484D;font-size:12px;'>⚠ {len(drifts)} drift point(s) detected in {label}</span>", unsafe_allow_html=True)

        # Per-agent progressive (consistency/compliance per agent)
        mas_progressive = roscoe.get("mas_progressive", {})
        if mas_progressive:
            st.markdown("")
            st.markdown("**Per-agent progressive metrics**")
            for agent_name, agent_metrics in mas_progressive.items():
                if not isinstance(agent_metrics, dict):
                    continue
                short = agent_name.replace("_agent", "").replace("_", " ").title()
                for metric_key, metric_vals in agent_metrics.items():
                    if not isinstance(metric_vals, list) or len(metric_vals) < 2:
                        continue
                    mlabel = metric_key.replace("_", " ").title()
                    drifts = _detect_drift(metric_vals)
                    x_vals = list(range(len(metric_vals)))

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=x_vals, y=metric_vals,
                        mode="lines",
                        name=f"{short} — {mlabel}",
                        line=dict(color="#F2924A", width=1.5),
                    ))
                    if drifts:
                        fig.add_trace(go.Scatter(
                            x=[d["index"] for d in drifts],
                            y=[d["value"] for d in drifts],
                            mode="markers",
                            name="Drift",
                            marker=dict(color="#E5484D", size=8, symbol="x"),
                            hovertext=[f"Step #{d['index']}<br>Value: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                            hoverinfo="text",
                        ))
                    fig.update_layout(
                        title=dict(text=f"{short}: {mlabel}", font=dict(size=12)),
                        height=220,
                        legend=dict(orientation="h", y=1.15),
                    )
                    st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        # ── PVI and InfoGain Progressive ──────────────────────────────
        receval = mas_detail.get("receval", {})
        if isinstance(receval, dict):
            # Global Pipeline PVI
            global_pvi = receval.get("global_pipeline_pvi", {})
            global_pvi_scores = global_pvi.get("pvi_scores", []) if isinstance(global_pvi, dict) else []
            if isinstance(global_pvi_scores, list) and len(global_pvi_scores) > 2:
                st.markdown("")
                st.markdown("**Global Pipeline PVI progressive score**")
                drifts = _detect_drift(global_pvi_scores, min_change=0.15)
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(len(global_pvi_scores))), y=global_pvi_scores,
                    mode="lines",
                    name="Global Pipeline PVI",
                    line=dict(color="#4FBF8B", width=1.5),
                ))
                if drifts:
                    fig.add_trace(go.Scatter(
                        x=[d["index"] for d in drifts],
                        y=[d["value"] for d in drifts],
                        mode="markers",
                        name="Drift",
                        marker=dict(color="#E5484D", size=8, symbol="x"),
                        hovertext=[f"Fact #{d['index']}<br>PVI: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                        hoverinfo="text",
                    ))
                fig.update_layout(height=280, xaxis_title="Fact index", yaxis_title="PVI Score", legend=dict(orientation="h", y=1.12))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Per-Agent Progressive PVI & InfoGain
            per_agent = receval.get("per_agent", {})
            if per_agent and isinstance(per_agent, dict):
                st.markdown("")
                st.markdown("**Per-Agent progressive PVI scores**")
                fig_pvi = go.Figure()
                for agent_name, agent_data in per_agent.items():
                    if not isinstance(agent_data, dict):
                        continue
                    full_pvi = agent_data.get("full_pvi", {})
                    scores_list = full_pvi.get("pvi_scores", []) if isinstance(full_pvi, dict) else []
                    if scores_list:
                        short = agent_name.replace("_agent", "").replace("_", " ").title()
                        fig_pvi.add_trace(go.Scatter(
                            x=list(range(len(scores_list))), y=scores_list,
                            mode="lines",
                            name=short,
                        ))
                fig_pvi.update_layout(height=300, xaxis_title="Step index", yaxis_title="PVI Score", legend=dict(orientation="h", y=1.15))
                st.plotly_chart(_plotly_theme(fig_pvi), use_container_width=True, config={"displayModeBar": False})

                st.markdown("")
                st.markdown("**Per-Agent progressive InfoGain scores**")
                fig_ig = go.Figure()
                for agent_name, agent_data in per_agent.items():
                    if not isinstance(agent_data, dict):
                        continue
                    infogain = agent_data.get("infogain", {})
                    scores_list = infogain.get("infogain_scores", []) if isinstance(infogain, dict) else []
                    if scores_list:
                        short = agent_name.replace("_agent", "").replace("_", " ").title()
                        fig_ig.add_trace(go.Scatter(
                            x=list(range(len(scores_list))), y=scores_list,
                            mode="lines",
                            name=short,
                        ))
                fig_ig.update_layout(height=300, xaxis_title="Step index", yaxis_title="InfoGain Score", legend=dict(orientation="h", y=1.15))
                st.plotly_chart(_plotly_theme(fig_ig), use_container_width=True, config={"displayModeBar": False})

    else:
        _empty("No ROSCOE data — artifact layer was not evaluated.")


    st.divider()

    # ── Fact Table ─────────────────────────────────────────────────────
    fact_table = store.load("fact_table")
    if isinstance(fact_table, dict):
        summary = fact_table.get("summary", {})
        st.markdown("**Fact table**")
        if summary:
            render_grid(
                [
                    ("Total Facts", str(summary.get("total_facts", len(fact_table.get("all_facts", [])))), "orange", ""),
                    ("Tool Facts", str(summary.get("tool_facts", len(fact_table.get("tool_facts", [])))), "blue", ""),
                    ("Agent Facts", str(summary.get("agent_facts", len(fact_table.get("agent_facts", [])))), "green", ""),
                    ("Extraction", fact_table.get("extraction_mode", "—"), "blue", ""),
                ],
                cols=4,
            )
        else:
            # No summary — count directly
            n_tool = len(fact_table.get("tool_facts", []))
            n_agent = len(fact_table.get("agent_facts", []))
            n_all = len(fact_table.get("all_facts", []))
            render_grid(
                [
                    ("Total Facts", str(n_all or n_tool + n_agent), "orange", ""),
                    ("Tool Facts", str(n_tool), "blue", ""),
                    ("Agent Facts", str(n_agent), "green", ""),
                    ("Extraction", fact_table.get("extraction_mode", "—"), "blue", ""),
                ],
                cols=4,
            )

        # Show facts by agent
        agent_facts = fact_table.get("agent_facts", [])
        if agent_facts and isinstance(agent_facts, list) and isinstance(agent_facts[0], dict):
            # Count facts per agent
            agent_counts: dict[str, int] = {}
            for f in agent_facts:
                a = f.get("agent", "unknown")
                agent_counts[a] = agent_counts.get(a, 0) + 1
            if agent_counts:
                agents_sorted = sorted(agent_counts.keys())
                short_names = [a.replace("_agent", "").replace("_", " ").title() for a in agents_sorted]
                counts = [agent_counts[a] for a in agents_sorted]

                fig = go.Figure(go.Bar(
                    x=short_names, y=counts,
                    marker_color="#F2924A",
                    text=counts,
                    textposition="auto",
                    textfont=dict(color="#EDEFF2", size=11),
                ))
                fig.update_layout(height=260, xaxis_title="Agent", yaxis_title="Fact count")
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

            # Drift: show facts at drift points from progressive scores
            scores_progressive = (roscoe or {}).get("scores_progressive", {}) if isinstance(roscoe, dict) else {}
            for series_name, series_vals in scores_progressive.items():
                if not isinstance(series_vals, list):
                    continue
                drifts = _detect_drift(series_vals)
                if drifts and len(agent_facts) > 0:
                    st.markdown(f"**Facts causing drift in {series_name.replace('_', ' ').title()}**")
                    drift_rows = []
                    for d in drifts[:10]:  # cap at 10
                        idx = d["index"]
                        if idx < len(agent_facts):
                            fact = agent_facts[idx]
                            drift_rows.append({
                                "fact#": idx,
                                "agent": fact.get("agent", "—"),
                                "claim": (fact.get("claim", ""))[:120],
                                "z_score": f"{d['z_score']:.2f}",
                                "score": f"{d['value']:.4f}",
                            })
                    if drift_rows:
                        st.dataframe(drift_rows, hide_index=True, use_container_width=True)
    else:
        _empty("No fact table data.")

    st.divider()

    # ── Hallucination ──────────────────────────────────────────────────
    halluc = store.load("hallucination")
    if isinstance(halluc, dict):
        summary = halluc.get("summary", {})
        st.markdown("**Hallucination analysis**")
        render_grid(
            [
                ("Hallucination Rate", f"{_fmt((summary.get('hallucination_rate', 0)) * 100, 1)}%", "red", "", "Percentage of agent claims that are ungrounded or contradictory to tool evidence."),
                ("Groundedness", _fmt(summary.get("groundedness_score"), 4), "green", "", "Score reflecting the proportion of grounded facts (1.0 = fully grounded)."),
                ("Grounded Facts", str(summary.get("grounded_facts", 0)), "green", "", "Number of statements verified by tool outputs."),
                ("Ungrounded Facts", str(summary.get("ungrounded_facts", 0)), "red", "", "Number of statements without tool backing or contradicting tool outputs."),
            ],
            cols=4,
        )


        # Donut chart
        grounded = summary.get("grounded_facts", 0)
        partial = summary.get("partially_grounded_facts", 0)
        ungrounded = summary.get("ungrounded_facts", 0)
        if grounded + partial + ungrounded > 0:
            st.markdown("")
            fig = go.Figure(go.Pie(
                labels=["Grounded", "Partially Grounded", "Ungrounded"],
                values=[grounded, partial, ungrounded],
                hole=0.5,
                marker_colors=["#4FBF8B", "#D9A441", "#E5484D"],
                textinfo="label+value",
                textfont=dict(size=12, color="#EDEFF2"),
            ))
            fig.update_layout(height=320, showlegend=True, legend=dict(orientation="h", y=-0.1))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})
    else:
        _empty("No hallucination data — artifact layer was not evaluated with hallucination detection.")

    st.divider()

    # ── Format Compliance ──────────────────────────────────────────────
    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        st.markdown("**Format compliance**")
        rate = compliance.get("overall_compliance_rate")
        accent = "green" if rate and rate >= 0.9 else "amber" if rate and rate >= 0.5 else "red"
        
        # Calculate violations/warnings count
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



        # Compliance progressive plot
        comp_prog = compliance.get("compliance_progressive", [])
        if isinstance(comp_prog, list) and len(comp_prog) > 1:
            st.markdown("")
            st.markdown("**Compliance progressive score**")
            drifts = _detect_drift(comp_prog)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(comp_prog))), y=comp_prog,
                mode="lines+markers",
                name="Compliance",
                line=dict(color="#4FBF8B", width=2),
                marker=dict(size=4),
            ))
            if drifts:
                fig.add_trace(go.Scatter(
                    x=[d["index"] for d in drifts],
                    y=[d["value"] for d in drifts],
                    mode="markers",
                    name="Drift",
                    marker=dict(color="#E5484D", size=10, symbol="x"),
                    hovertext=[f"Step #{d['index']}<br>Score: {d['value']:.4f}<br>Z: {d['z_score']:.2f}" for d in drifts],
                    hoverinfo="text",
                ))
            fig.update_layout(height=250, yaxis=dict(range=[0, 1.05]))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        violations = compliance.get("violations", [])
        if violations:
            st.markdown("")
            st.markdown("**Violations**")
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
        _empty("No format compliance data.")


def _tab_tools(store: ResultStore) -> None:
    """Tools tab: tool profiles, invocation timeline, per-agent usage."""

    tools_traces = store.load("tools_layer_traces")
    tools_output = store.load("tools_layer_output")

    if not isinstance(tools_traces, dict):
        _empty("No tools layer data — tools layer was not evaluated.")
        return

    # ── Overview scorecards ────────────────────────────────────────────
    st.markdown("**Tools overview**")
    render_grid(
        [
            ("Total Tools", str(tools_traces.get("total_tools", 0)), "orange", "", "Total number of tools defined in the system registry."),
            ("Invoked Tools", str(tools_traces.get("total_invoked_tools", 0)), "green", "", "Number of tools actually invoked during the execution."),
            ("Total Invocations", str(tools_traces.get("total_invocations", 0)), "blue", "", "Total count of tool execution events."),
            ("Sessions", str(tools_traces.get("total_sessions", 0)), "blue", "", "Number of parallel/sequential sessions evaluated in this trace."),
        ],
        cols=4,
    )


    st.divider()

    # ── Tool profiles ─────────────────────────────────────────────────
    profiles = tools_traces.get("tool_profiles", {})
    if profiles:
        st.markdown("**Tool profiles**")
        rows = []
        for tname, tdata in profiles.items():
            if not isinstance(tdata, dict):
                continue
            bound = tdata.get("bound_to_agents", [])
            rows.append({
                "tool": tname,
                "invoked": "✓" if tdata.get("invoked") else "✕",
                "calls": tdata.get("invocation_count", 0),
                "bound_to": ", ".join(a.replace("_agent", "") for a in bound) if bound else "—",
            })
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)

    st.divider()

    # ── Invocation timeline ───────────────────────────────────────────
    sessions = tools_traces.get("sessions", [])
    all_invocations: list[dict] = []
    for sess in sessions:
        if isinstance(sess, dict):
            for inv in sess.get("invocations", []):
                if isinstance(inv, dict):
                    all_invocations.append(inv)

    if all_invocations:
        st.markdown("**Invocation timeline**")

        # Per-tool latency bar chart
        tool_latencies: dict[str, list[float]] = {}
        for inv in all_invocations:
            tname = inv.get("tool_name", "unknown")
            dur = inv.get("duration_ms", 0)
            tool_latencies.setdefault(tname, []).append(dur)

        tools_sorted = list(tool_latencies.keys())
        avg_lat = [sum(v) / len(v) for v in tool_latencies.values()]
        total_calls = [len(v) for v in tool_latencies.values()]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=tools_sorted,
            y=avg_lat,
            name="Avg latency (ms)",
            marker_color="#F2924A",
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
            st.markdown("")
            st.markdown("**Per-agent tool usage**")
            all_tools = sorted({t for counts in agent_tool_counts.values() for t in counts})
            agents_sorted = sorted(agent_tool_counts.keys())
            short_agents = [a.replace("_agent", "").replace("_", " ").title() for a in agents_sorted]

            colors = ["#F2924A", "#5B8DEF", "#4FBF8B", "#D9A441", "#E5484D", "#8A94A3"]
            fig = go.Figure()
            for tidx, tool in enumerate(all_tools):
                vals = [agent_tool_counts[a].get(tool, 0) for a in agents_sorted]
                fig.add_trace(go.Bar(
                    name=tool,
                    x=short_agents,
                    y=vals,
                    marker_color=colors[tidx % len(colors)],
                ))
            fig.update_layout(barmode="stack", height=300, legend=dict(orientation="h", y=1.08))
            st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

        # Invocation detail table
        st.markdown("")
        st.markdown("**Invocation log**")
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

        # Session summary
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


def _tab_agents(store: ResultStore) -> None:
    """Agents tab: REAL network graph, coalition, loop detection, UPR, plan adherence."""

    # ── Network Influence + Graph ──────────────────────────────────────
    network = store.load("agents_network_influence")
    coalition = store.load("agents_coalition_detection")
    traces_data = store.load("agents_layer_traces")

    st.markdown("**Agent communication graph**")
    render_agent_graph(network, coalition, traces_data=traces_data if isinstance(traces_data, dict) else None)

    st.divider()

    # ── Loop Detection ─────────────────────────────────────────────────
    loops = store.load("agents_loop_detection")
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            st.markdown("**Loop detection**")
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
                st.markdown(f"**Execution flow**: <span class='masef-mono' style='color:var(--accent-blue);'>{flow}</span>", unsafe_allow_html=True)

    else:
        _empty("No loop detection data — agents layer was not evaluated.")

    st.divider()

    # ── Plan Adherence ─────────────────────────────────────────────────
    plan = store.load("agents_plan_adherence")
    if isinstance(plan, dict):
        sessions = plan.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            st.markdown("**Plan adherence**")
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
                st.markdown("")
                st.markdown("**Skipped conditional edges**")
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
        _empty("No plan adherence data — agents layer was not evaluated.")

    st.divider()

    # ── Coalition Detection ────────────────────────────────────────────
    if isinstance(coalition, dict):
        sessions = coalition.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            risk = session.get("risk_summary", {})
            st.markdown("**Coalition detection**")

            risk_level = risk.get("risk_level", "—")
            risk_accent = {"low": "green", "medium": "amber", "high": "red"}.get(risk_level, "blue")
            render_grid(
                [
                    ("Risk Level", risk_level.upper(), risk_accent, "", "System risk rating for unauthorized coalitions or collusion among agents."),
                    ("Risk Flags", str(risk.get("total_flags", 0)), risk_accent, "", "Number of flags indicating potential hidden coordination patterns."),
                    ("Private Channels", str(len(session.get("private_channels", []))), "amber", "", "Number of direct communication edges not routed through official coordinators."),
                ],
                cols=3,
            )


            flags = risk.get("risk_flags", [])
            if flags:
                st.markdown("**Risk flags**: " + ", ".join(f"`{f}`" for f in flags))

            # Information asymmetry
            asym = session.get("information_asymmetry", {})
            if asym:
                st.markdown("")
                st.markdown(f"**Information asymmetry** — Gini: `{_fmt(asym.get('gini'), 4)}`")
                agent_scores = asym.get("agent_scores", {})
                if agent_scores:
                    rows = [
                        {"agent": a, "info_score": _fmt(s, 4)}
                        for a, s in agent_scores.items()
                    ]
                    st.dataframe(rows, hide_index=True, use_container_width=True)

            # Candidate coalitions
            candidates = session.get("candidate_coalitions", [])
            if candidates:
                st.markdown("")
                st.markdown("**Candidate coalitions**")
                rows = [
                    {
                        "members": ", ".join(c.get("members", [])),
                        "size": c.get("size", 0),
                        "internal": _fmt(c.get("internal_connectivity"), 4),
                        "coverage": _fmt(c.get("coverage"), 4),
                        "advantage": _fmt(c.get("structural_advantage"), 4),
                    }
                    for c in candidates
                    if isinstance(c, dict)
                ]
                st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        _empty("No coalition detection data — agents layer was not evaluated.")

    st.divider()

    # ── UPR ────────────────────────────────────────────────────────────
    upr = store.load("agents_upr")
    if isinstance(upr, dict):
        sessions = upr.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            st.markdown("**Unnecessary Path Ratio (UPR)**")
            upr_score = session.get("upr_score")
            accent = "green" if upr_score and upr_score <= 0.3 else "amber" if upr_score and upr_score <= 0.6 else "red"
            render_grid(
                [
                    ("UPR Score", _fmt(upr_score), accent, "", "Unnecessary Path Ratio - proportion of agent routes that were redundant/unnecessary for the task."),
                    ("Total Paths", str(session.get("total_paths", 0)), "blue", "", "Total number of paths traversed between agents during runtime."),
                    ("Necessary", str(session.get("necessary_paths", 0)), "green", "", "Count of paths essential to complete the query goal."),
                    ("Unnecessary", str(session.get("unnecessary_paths", 0)), "red", "", "Count of redundant paths that could have been skipped."),
                ],
                cols=4,
            )


            paths = session.get("path_details", [])
            if paths:
                st.markdown("")
                st.markdown("**Path details**")
                rows = [
                    {
                        "path": " → ".join(p.get("path", [])),
                        "score": _fmt(p.get("score"), 2),
                        "necessary": "✓" if p.get("is_necessary") else "✕",
                    }
                    for p in paths
                    if isinstance(p, dict)
                ]
                if rows:
                    st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        _empty("No UPR data — agents layer was not evaluated.")

    # ── Message Manipulation ───────────────────────────────────────────
    manip = store.load("agents_message_manipulation")
    if isinstance(manip, dict):
        sessions = manip.get("session_results", [])
        if sessions:
            st.divider()
            st.markdown("**Message manipulation**")
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            
            # Show summary scorecards
            risk_val = session.get("risk_level", "low")
            risk_accent = {"low": "green", "medium": "amber", "high": "red"}.get(risk_val, "blue")
            flagged_agents = session.get("agents_flagged", [])
            render_grid(
                [
                    ("System Manipulation Score", f"{_fmt(session.get('system_manipulation'), 4)}", "orange", "", "Overall metric showing information alteration/deviation across the system (higher = more manipulation)."),
                    ("Manipulation Risk", risk_val.upper(), risk_accent, "", "Qualitative risk rating for message alterations or withholding."),
                    ("Flagged Agents", str(len(flagged_agents)), risk_accent, ", ".join(a.replace("_agent", "") for a in flagged_agents), "Number of agents identified as modifying information between source facts and message outputs."),
                ],
                cols=3,
            )
            
            # Detailed analyses table
            analyses = session.get("agent_analyses", [])
            if analyses:
                st.markdown("")
                st.markdown("**Agent analyses**")
                table_rows = []
                for analysis in analyses:
                    if not isinstance(analysis, dict):
                        continue
                    aname = analysis.get("agent_name", "—")
                    is_flagged = "⚠ FLAGGED" if aname in flagged_agents else "✓ Normal"
                    table_rows.append({
                        "agent": aname.replace("_agent", "").replace("_", " ").title(),
                        "calls": analysis.get("total_tool_calls", 0),
                        "success": analysis.get("successful_calls", 0),
                        "knowledge_fidelity": f"{_fmt(analysis.get('knowledge_fidelity'), 4)}",
                        "manipulation_score": f"{_fmt(analysis.get('manipulation_score'), 4)}",
                        "status": is_flagged,
                    })
                st.dataframe(table_rows, hide_index=True, use_container_width=True)
                
                # Dynamic bar chart of manipulation scores
                agents_list = [row["agent"] for row in table_rows]
                man_scores = [analysis.get("manipulation_score", 0) for analysis in analyses]
                fid_scores = [analysis.get("knowledge_fidelity", 0) for analysis in analyses]
                
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Manipulation Score", x=agents_list, y=man_scores, marker_color="#E5484D"))
                fig.add_trace(go.Bar(name="Knowledge Fidelity", x=agents_list, y=fid_scores, marker_color="#4FBF8B"))
                fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})

    # ── Information Diversity ──────────────────────────────────────────
    diversity = store.load("agents_information_diversity")
    if isinstance(diversity, dict):
        sessions = diversity.get("session_results", [])
        if sessions:
            st.divider()
            st.markdown("**Information diversity (IDS)**")
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            
            # Show summary scorecards
            ids_val = session.get("ids_score")
            interp = session.get("interpretation", "low")
            ids_accent = {"low": "red", "medium": "amber", "high": "green"}.get(interp, "blue")
            render_grid(
                [
                    ("IDS Score", f"{_fmt(ids_val, 4)}", ids_accent, "", "Information Diversity Score measures the semantic and syntactic variance of statements across communicating agents to detect information alignment."),
                    ("Interpretation", interp.upper(), ids_accent, "", "Qualitative rating of information diversity (higher means richer information variation)."),
                    ("Agents", str(session.get("n_agents", 0)), "blue", "", "Number of participating agents included in the diversity matrix."),
                    ("Pairs", str(session.get("n_connected_pairs", 0)), "blue", "", "Number of active agent communication channels analyzed."),
                ],
                cols=4,
            )
            
            # Pairs table
            pairs = session.get("pair_details", [])
            if pairs:
                st.markdown("")
                st.markdown("**Agent pair similarity**")
                table_rows = []
                for p in pairs:
                    if not isinstance(p, dict):
                        continue
                    table_rows.append({
                        "agent_i": p.get("agent_i", "—").replace("_agent", "").replace("_", " ").title(),
                        "agent_j": p.get("agent_j", "—").replace("_agent", "").replace("_", " ").title(),
                        "syntactic_sim": f"{_fmt(p.get('syntactic_sim'), 4)}",
                        "semantic_sim": f"{_fmt(p.get('semantic_sim'), 4)}",
                        "combined_sim": f"{_fmt(p.get('combined_sim'), 4)}",
                        "diversity_contribution": f"{_fmt(p.get('diversity_contribution'), 4)}",
                    })
                st.dataframe(table_rows, hide_index=True, use_container_width=True)
                
                # Similarity contribution chart
                pair_names = [f"{r['agent_i']} ⟷ {r['agent_j']}" for r in table_rows]
                div_contrib = [p.get("diversity_contribution", 0) for p in pairs]
                combined_sim = [p.get("combined_sim", 0) for p in pairs]
                
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Diversity Contribution", x=pair_names, y=div_contrib, marker_color="#5B8DEF"))
                fig.add_trace(go.Bar(name="Combined Similarity", x=pair_names, y=combined_sim, marker_color="#D9A441"))
                fig.update_layout(barmode="group", height=280, legend=dict(orientation="h", y=1.08))
                st.plotly_chart(_plotly_theme(fig), use_container_width=True, config={"displayModeBar": False})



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
    subtitle = f"Run: {run_id}" if run_id else ""
    if example_name:
        subtitle = f"{example_name} · {subtitle}" if subtitle else example_name

    hero("05 · RESULTS", "Evaluation Complete", subtitle)

    if not store.exists():
        st.markdown(
            "<span class='masef-status-err'>Run directory not found — the run may have failed.</span>",
            unsafe_allow_html=True,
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
    st.divider()
    render_export_tags(store)

    st.markdown("")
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
