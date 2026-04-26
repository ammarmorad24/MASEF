"""
MASEF Dashboard — Multi-Agent System Eval Framework
Run with: streamlit run dashboard.py
"""

import streamlit as st
import json, os, sys
from pathlib import Path
from datetime import datetime
import plotly.graph_objects as go
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from layers import config
from layers.artifact import FactTableGenerator, GroundednessMetric
from layers.artifact.main import run_artifact_layer
from layers.common.output_layout import DEFAULT_OUTPUT_ROOT, ensure_run_layout

st.set_page_config(page_title="MASEF", page_icon="M", layout="wide",
                   initial_sidebar_state="collapsed")

# ═══════════════════════════════════════════════════════════════════════════
# CSS — Premium light theme with animations
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Base ── */
    body, .stApp, .stMarkdown p, .stMarkdown li, label,
    h1,h2,h3,h4,h5,h6, input, textarea, select,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stMetricDelta"], .stButton > button,
    .streamlit-expanderHeader {
        font-family: 'Inter', -apple-system, sans-serif !important;
    }
    header[data-testid="stHeader"] { background: #FAF8F5 !important; }
    .stApp { background: #FAF8F5 !important; }

    /* ── Hide sidebar hamburger (sidebar collapsed) ── */
    [data-testid="collapsedControl"] { display: none !important; }

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(18px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to   { opacity: 1; }
    }
    @keyframes slideRight {
        from { transform: scaleX(0); transform-origin: left; }
        to   { transform: scaleX(1); transform-origin: left; }
    }
    @keyframes shimmer {
        0%   { background-position: -200% center; }
        100% { background-position: 200% center; }
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 2px 8px rgba(196,163,90,0.15); }
        50%      { box-shadow: 0 4px 20px rgba(196,163,90,0.30); }
    }
    @keyframes countUp {
        from { opacity: 0; transform: scale(0.8); }
        to   { opacity: 1; transform: scale(1); }
    }

    /* Staggered fade-in for metric cards */
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(1) [data-testid="stMetric"] { animation: fadeInUp 0.5s ease-out 0.05s both; }
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) [data-testid="stMetric"] { animation: fadeInUp 0.5s ease-out 0.15s both; }
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) [data-testid="stMetric"] { animation: fadeInUp 0.5s ease-out 0.25s both; }
    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) [data-testid="stMetric"] { animation: fadeInUp 0.5s ease-out 0.35s both; }

    /* Charts fade in */
    [data-testid="stPlotlyChart"] { animation: fadeIn 0.6s ease-out 0.3s both; }

    /* Headings */
    h1,h2,h3 { font-weight: 700 !important; color: #1A1A1A !important; }
    h4,h5,h6 { font-weight: 600 !important; color: #1A1A1A !important; }
    p, label, .stMarkdown p { color: #1A1A1A !important; }

    /* ── Top nav tabs — styled as premium pill bar ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 5px; gap: 4px;
        border: 1px solid #E8E0D4;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        animation: fadeInUp 0.4s ease-out both;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 11px;
        padding: 0.6rem 1.3rem;
        font-weight: 500;
        font-size: 0.88rem;
        color: #777 !important;
        transition: all 0.25s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(196,163,90,0.06);
        color: #1A1A1A !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #C4A35A, #A8893A) !important;
        color: #fff !important;
        box-shadow: 0 3px 12px rgba(196,163,90,0.3);
    }
    /* Hide tab bottom highlight line */
    .stTabs [data-baseweb="tab-highlight"] { display: none !important; }
    .stTabs [data-baseweb="tab-border"] { display: none !important; }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border-radius: 14px !important;
        padding: 1.1rem 1.3rem !important;
        border: 1px solid #E8E0D4 !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(196,163,90,0.15) !important;
        border-color: #C4A35A !important;
    }
    [data-testid="stMetricValue"] {
        font-weight: 800 !important; font-size: 1.85rem !important;
        color: #1A1A1A !important;
        animation: countUp 0.4s ease-out both;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.74rem !important; text-transform: uppercase;
        letter-spacing: 0.07em; color: #888 !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #C4A35A 0%, #A8893A 100%) !important;
        color: #fff !important; border: none !important;
        border-radius: 10px !important; padding: 0.6rem 1.4rem !important;
        font-weight: 600 !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 3px 12px rgba(196,163,90,0.25) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 6px 20px rgba(196,163,90,0.4) !important;
    }
    .stButton > button:active {
        transform: translateY(0) scale(0.99) !important;
    }

    /* ── DataFrames ── */
    [data-testid="stDataFrame"] {
        border-radius: 14px !important;
        border: 1px solid #E8E0D4 !important;
        overflow: hidden !important;
        animation: fadeInUp 0.5s ease-out 0.2s both;
    }

    /* ── Select / inputs ── */
    .stSelectbox > div > div {
        border: 1px solid #E8E0D4 !important;
        border-radius: 10px !important;
        transition: border-color 0.2s ease;
    }
    .stSelectbox > div > div:hover { border-color: #C4A35A !important; }

    [data-testid="stFileUploader"] {
        border: 2px dashed #D5CEC4 !important;
        border-radius: 14px !important;
        transition: border-color 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover { border-color: #C4A35A !important; }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        border-radius: 12px !important;
        transition: all 0.2s ease;
    }
    .streamlit-expanderHeader:hover { background: rgba(196,163,90,0.05) !important; }

    /* ── Progress bar ── */
    .stProgress > div > div {
        background: linear-gradient(90deg, #C4A35A, #D4B876) !important;
        border-radius: 8px !important;
        animation: slideRight 0.8s ease-out both;
    }

    /* ── Divider ── */
    hr { border:none; height:1px; background:linear-gradient(90deg, transparent, #D5CEC4, transparent);
         margin:1.5rem 0; animation: fadeIn 0.5s ease; }

    /* ── Page header ── */
    .mhdr {
        animation: fadeInUp 0.45s ease-out both;
        margin-bottom: 1.6rem;
        padding-top: 0.5rem;
    }
    .mhdr h1 {
        font-size: 2.1rem !important; font-weight: 800 !important;
        margin: 0 !important;
        background: linear-gradient(135deg, #1A1A1A 30%, #C4A35A 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .mhdr p {
        font-size: 0.9rem !important; color: #888 !important;
        margin: 0.2rem 0 0 !important;
    }

    /* ── Branding strip ── */
    .brand-strip {
        display: flex; align-items: center; gap: 0.6rem;
        padding: 0.8rem 0; animation: fadeIn 0.4s ease-out both;
    }
    .brand-strip .logo {
        font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em;
        color: #C4A35A;
    }
    .brand-strip .sep { color: #D5CEC4; font-weight: 300; }
    .brand-strip .sub {
        font-size: 0.72rem; color: #999; text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* ── Layer pills in sidebar ── */
    .layer-pill {
        display: inline-block; padding: 0.3rem 0.7rem;
        border-radius: 8px; font-size: 0.68rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.04em;
        margin: 0.15rem;
        transition: all 0.2s ease;
    }
    .layer-pill:hover { transform: translateY(-1px); }
    .layer-active { background: rgba(196,163,90,0.12); color: #C4A35A;
                    border: 1px solid rgba(196,163,90,0.3); }
    .layer-pending { background: rgba(0,0,0,0.03); color: #999;
                     border: 1px solid rgba(0,0,0,0.06); }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width:5px; height:5px; }
    ::-webkit-scrollbar-track { background:transparent; }
    ::-webkit-scrollbar-thumb { background:rgba(0,0,0,0.08); border-radius:3px; }
    ::-webkit-scrollbar-thumb:hover { background:rgba(0,0,0,0.15); }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_trace_files():
    files = []
    for d in [Path("traces"), Path("layers idea demo")]:
        if d.exists(): files.extend(list(d.glob("*.json")))
    return files

def load_evaluation_results():
    if not DEFAULT_OUTPUT_ROOT.exists():
        return [], []
    fact_tables = sorted(
        DEFAULT_OUTPUT_ROOT.glob("*/fact_table.json"),
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    analyses = sorted(
        DEFAULT_OUTPUT_ROOT.glob("*/hallucination.json"),
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    return fact_tables, analyses

CG, CY, CR, CA = "#27AE60", "#E2A93B", "#E74C3C", "#C4A35A"
CG_BG = "rgba(39,174,96,0.13)"
CY_BG = "rgba(226,169,59,0.13)"
CR_BG = "rgba(231,76,60,0.13)"

def _lo(**kw):
    b = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
             font=dict(color="#1A1A1A", family="Inter"))
    b.update(kw); return b

def create_groundedness_gauge(score):
    color = CG if score >= 0.7 else CY if score >= 0.4 else CR
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100,
        number={"suffix": "%", "font": {"size": 42, "color": "#1A1A1A"}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#bbb",
                        "tickfont": {"color": "#bbb"}},
               "bar": {"color": color, "thickness": 0.3},
               "bgcolor": "rgba(0,0,0,0.02)", "borderwidth": 0,
               "steps": [{"range": [0, 40], "color": CR_BG},
                         {"range": [40, 70], "color": CY_BG},
                         {"range": [70, 100], "color": CG_BG}],
               "threshold": {"line": {"color": CA, "width": 2},
                             "thickness": 0.75, "value": score * 100}}
    ))
    fig.update_layout(**_lo(margin=dict(l=30, r=30, t=30, b=30), height=250))
    return fig

def create_fact_chart(tc, ac):
    fig = go.Figure(data=[go.Pie(
        labels=["Tool Facts (Ground Truth)", "Agent Facts (To Verify)"],
        values=[tc, ac], hole=0.6,
        marker=dict(colors=[CG, CA]),
        textinfo="label+percent", textposition="outside",
        textfont=dict(color="#1A1A1A", size=11)
    )])
    fig.update_layout(**_lo(showlegend=False,
                            margin=dict(l=20, r=20, t=20, b=20), height=300))
    return fig

def create_status_chart(g, p, u):
    if g + p + u == 0: return None
    fig = go.Figure()
    for val, name, col in [(g, "Grounded", CG), (p, "Partial", CY),
                            (u, "Ungrounded", CR)]:
        fig.add_trace(go.Bar(
            y=["Status"], x=[val], name=name, orientation="h",
            marker=dict(color=col),
            text=[f"{name}: {val}"], textposition="inside",
            textfont=dict(color="#fff", size=12, family="Inter")
        ))
    fig.update_layout(**_lo(
        barmode="stack", showlegend=True,
        legend=dict(orientation="h", y=-0.4, xanchor="center", x=0.5,
                    font=dict(color="#1A1A1A", size=12)),
        margin=dict(l=20, r=20, t=10, b=50), height=140,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False),
    ))
    return fig

def hdr(title, sub):
    st.markdown(f'<div class="mhdr"><h1>{title}</h1><p>{sub}</p></div>',
                unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Top branding + Layer status bar
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center;
            padding:0 0 0.6rem; animation: fadeIn 0.4s ease-out;">
    <div class="brand-strip">
        <span class="logo">MASEF</span>
        <span class="sep">|</span>
        <span class="sub">Multi-Agent System Eval Framework</span>
    </div>
    <div>
        <span class="layer-pill layer-active">Artifact Layer</span>
        <span class="layer-pill layer-pending">Tools</span>
        <span class="layer-pill layer-pending">Agents</span>
        <span class="layer-pill layer-pending">System</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Top Navigation via Tabs
# ═══════════════════════════════════════════════════════════════════════════
tab_dash, tab_fact, tab_hall, tab_perf, tab_run = st.tabs(
    ["Dashboard", "Fact Table", "Hallucination Analysis", "Performance", "Run Evaluation"])

# ── Dashboard ────────────────────────────────────────────────────────────
with tab_dash:
    hdr("MASEF Dashboard",
        "Monitor and analyze your Multi-Agent System performance")
    _, analyses = load_evaluation_results()

    if analyses:
        with open(analyses[0], 'r') as f:
            latest = json.load(f)
        s = latest.get("summary", {})

        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("TOTAL FACTS", s.get("total_facts", 0), "Extracted")
        with c2: st.metric("GROUNDEDNESS", f"{s.get('groundedness_score',0):.1%}", "Score")
        with c3:
            hr = s.get("hallucination_rate", 0)
            st.metric("HALLUCINATION RATE", f"{hr:.1%}",
                      "Risk" if hr > 0.3 else "Low")
        with c4: st.metric("TOPIC CLUSTERS", s.get("topic_clusters", 0), "Found")
        st.divider()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Groundedness Score")
            st.plotly_chart(create_groundedness_gauge(
                s.get("groundedness_score", 0)), use_container_width=True)
        with c2:
            st.markdown("### Fact Distribution")
            st.plotly_chart(create_fact_chart(
                s.get("unique_tool_facts", 0),
                s.get("unique_agent_facts", 0)), use_container_width=True)

        st.markdown("### Fact Status Breakdown")
        ch = create_status_chart(s.get("grounded_facts", 0),
                                 s.get("partially_grounded_facts", 0),
                                 s.get("ungrounded_facts", 0))
        if ch: st.plotly_chart(ch, use_container_width=True)

        hl = latest.get("hallucinations", [])
        if hl:
            st.markdown("### Potential Hallucinations")
            for h in hl[:5]:
                with st.expander(
                    f"Score: {h['groundedness_score']:.2f}  |  "
                    f"{h['claim'][:60]}..."
                ):
                    st.markdown(f"**Claim:** {h['claim']}")
                    st.markdown(f"**Groundedness:** {h['groundedness_score']:.2%}")
                    st.markdown(f"**Status:** {h['status']}")
    else:
        st.info("No evaluation results found. Run an evaluation to see the dashboard.")

# ── Fact Table ───────────────────────────────────────────────────────────
with tab_fact:
    hdr("Fact Table", "View and analyze extracted facts")
    fact_tables, _ = load_evaluation_results()
    if fact_tables:
        sel = st.selectbox("Select Fact Table", fact_tables,
                           format_func=lambda x: x.name, key="ft_sel")
        if sel:
            with open(sel, 'r') as f:
                data = json.load(f)
            sm = data.get("summary", {})
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Total Facts", sm.get("total_facts", 0))
            with c2: st.metric("Tool Facts", sm.get("tool_facts_count", 0))
            with c3: st.metric("Agent Facts", sm.get("agent_facts_count", 0))
            st.divider()
            t1, t2, t3 = st.tabs(["Tool Facts", "Agent Facts", "All Facts"])
            for tab, key in [(t1, "tool_facts"), (t2, "agent_facts"),
                             (t3, "all_facts")]:
                with tab:
                    items = data.get(key, [])
                    if items:
                        st.dataframe(pd.DataFrame(items),
                                     use_container_width=True, hide_index=True)
                    else:
                        st.info(f"No {key.replace('_',' ')} found")
    else:
        st.info("No fact tables found. Run an evaluation first.")

# ── Hallucination Analysis ───────────────────────────────────────────────
with tab_hall:
    hdr("Hallucination Analysis", "Detailed analysis of fact groundedness")
    _, analyses = load_evaluation_results()
    if analyses:
        sel = st.selectbox("Select Analysis", analyses,
                           format_func=lambda x: x.name, key="ha_sel")
        if sel:
            with open(sel, 'r') as f:
                data = json.load(f)
            sm = data.get("summary", {})
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Groundedness", f"{sm.get('groundedness_score',0):.1%}")
            with c2: st.metric("Grounded", sm.get("grounded_facts", 0))
            with c3: st.metric("Partial", sm.get("partially_grounded_facts", 0))
            with c4: st.metric("Ungrounded", sm.get("ungrounded_facts", 0))
            st.divider()

            t1, t2, t3 = st.tabs(["Groundedness Details", "Clusters", "Sequences"])
            with t1:
                det = data.get("groundedness", {}).get("fact_details", [])
                if det:
                    df = pd.DataFrame(det)
                    def cs(v):
                        if v == "grounded": return f"background-color:{CG_BG};color:#1A1A1A"
                        if v == "partially_grounded": return f"background-color:{CY_BG};color:#1A1A1A"
                        return f"background-color:{CR_BG};color:#1A1A1A"
                    st.dataframe(df.style.applymap(cs, subset=["status"]),
                                 use_container_width=True, hide_index=True)
            with t2:
                cl = data.get("clusters", [])
                if cl:
                    for c in cl:
                        with st.expander(f"Cluster {c['cluster_id']}: {c['topic_summary'][:50]}..."):
                            a, b = st.columns(2)
                            with a: st.metric("Tool Facts", c.get("tool_facts_count", 0))
                            with b: st.metric("Agent Facts", c.get("agent_facts_count", 0))
                            st.markdown(f"**Topic:** {c['topic_summary']}")
                else:
                    st.info("No clusters found")
            with t3:
                sq = data.get("fact_sequences", [])
                if sq:
                    for s in sq[:10]:
                        src = s.get("source_fact", {})
                        der = s.get("derived_facts", [])
                        with st.expander(f"Source: {src.get('claim','N/A')[:50]}..."):
                            st.markdown(f"**Source:** {src.get('claim','N/A')}")
                            st.markdown(f"**From:** {src.get('source','N/A')}")
                            if der:
                                st.markdown("**Derived:**")
                                for d in der:
                                    st.markdown(f"- [{d.get('similarity',0):.2f}] "
                                                f"{d.get('claim','N/A')[:80]}...")
                else:
                    st.info("No sequences found")
    else:
        st.info("No analysis files found. Run an evaluation first.")

# ── Performance ──────────────────────────────────────────────────────────
with tab_perf:
    hdr("Performance & Resources", "Latency, throughput, cost, and resource utilization")

    # Find performance layer outputs
    perf_traces = sorted(
        DEFAULT_OUTPUT_ROOT.glob("*/performance_layer_traces.json"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    ) if DEFAULT_OUTPUT_ROOT.exists() else []

    if perf_traces:
        sel = st.selectbox("Select Run", perf_traces,
                           format_func=lambda x: f"{x.parent.name}", key="perf_sel")
        if sel:
            with open(sel, 'r') as f:
                pdata = json.load(f)

            sessions = pdata.get("sessions", [])
            if sessions:
                session = sessions[0]  # Show first session

                # ── Overview Metrics Row ──
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    dur_s = (session.get("total_duration_ms") or 0) / 1000
                    st.metric("E2E LATENCY", f"{dur_s:.2f}s", "Wall-clock")
                with c2:
                    dur_s_val = (session.get("total_duration_ms") or 0) / 1000
                    llm_calls = session.get("total_llm_calls", 0)
                    rps = llm_calls / dur_s_val if dur_s_val > 0 else 0
                    st.metric("THROUGHPUT", f"{rps:.2f} req/s", "LLM calls/sec")
                with c3:
                    total_tok = session.get("total_tokens_total", 0) or 0
                    st.metric("TOTAL TOKENS", f"{total_tok:,}", "Prompt + Completion")
                with c4:
                    # Try to load cost data
                    cost_file = sel.parent / "performance_cost_analysis.json"
                    cost_str = "$0.00"
                    if cost_file.exists():
                        try:
                            cdata = json.loads(cost_file.read_text())
                            cost_str = f"${cdata.get('estimated_cost_usd', {}).get('total', 0):.4f}"
                        except Exception:
                            pass
                    st.metric("EST. COST", cost_str, "USD")

                st.divider()

                # ── Latency Breakdown ──
                st.markdown("### Per-Agent Latency")
                agent_perfs = session.get("agent_performances", {})
                if agent_perfs:
                    # Bar chart: per-agent duration
                    agents_list = list(agent_perfs.keys())
                    durations = [agent_perfs[a].get("total_duration_ms", 0) or 0 for a in agents_list]
                    llm_counts = [agent_perfs[a].get("llm_calls", 0) for a in agents_list]

                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=agents_list, y=[d / 1000 for d in durations],
                        marker=dict(color=CA, line=dict(color="#A8893A", width=1)),
                        text=[f"{d/1000:.2f}s" for d in durations],
                        textposition="outside", textfont=dict(size=11),
                        name="Duration (s)",
                    ))
                    fig.update_layout(**_lo(
                        xaxis_title="Agent", yaxis_title="Duration (s)",
                        showlegend=False, height=320,
                        margin=dict(l=50, r=20, t=20, b=60),
                    ))
                    st.plotly_chart(fig, use_container_width=True)

                    # Agent details table
                    perf_rows = []
                    for name, perf in agent_perfs.items():
                        perf_rows.append({
                            "Agent": name,
                            "Duration (s)": round((perf.get("total_duration_ms") or 0) / 1000, 3),
                            "LLM Calls": perf.get("llm_calls", 0),
                            "Tool Calls": perf.get("tool_calls", 0),
                            "Tokens Total": perf.get("total_tokens_total", 0) or 0,
                            "Tokens Prompt": perf.get("total_tokens_prompt", 0) or 0,
                            "Tokens Compl.": perf.get("total_tokens_completion", 0) or 0,
                            "Models": ", ".join(perf.get("models_used", [])),
                        })
                    st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No agent performance data available.")

                st.divider()

                # ── Token Usage ──
                st.markdown("### Token Usage Breakdown")
                if agent_perfs:
                    fig_tok = go.Figure()
                    for name, perf in agent_perfs.items():
                        prompt = perf.get("total_tokens_prompt", 0) or 0
                        completion = perf.get("total_tokens_completion", 0) or 0
                        reasoning = perf.get("total_tokens_reasoning", 0) or 0
                        fig_tok.add_trace(go.Bar(
                            name=name,
                            x=["Prompt", "Completion", "Reasoning"],
                            y=[prompt, completion, reasoning],
                        ))
                    fig_tok.update_layout(**_lo(
                        barmode="group", xaxis_title="Token Type",
                        yaxis_title="Count", height=300,
                        legend=dict(orientation="h", y=-0.3, xanchor="center", x=0.5,
                                    font=dict(color="#1A1A1A", size=11)),
                        margin=dict(l=50, r=20, t=20, b=80),
                    ))
                    st.plotly_chart(fig_tok, use_container_width=True)

                # ── Tool Performance ──
                tool_perfs = session.get("tool_performances", {})
                if tool_perfs:
                    st.markdown("### Tool Performance")
                    tool_rows = []
                    for name, perf in tool_perfs.items():
                        tool_rows.append({
                            "Tool": name,
                            "Invocations": perf.get("invocations", 0),
                            "Avg Duration (ms)": round(perf.get("avg_duration_ms") or 0, 1),
                            "Success": perf.get("success_count", 0),
                            "Failure": perf.get("failure_count", 0),
                            "Calling Agents": ", ".join(perf.get("calling_agents", [])),
                        })
                    st.dataframe(pd.DataFrame(tool_rows), use_container_width=True, hide_index=True)

                # ── Load metric-specific results ──
                st.divider()
                st.markdown("### Detailed Metrics")

                metric_tabs = st.tabs(["Latency", "Throughput", "Resources", "Cost", "Scalability"])
                metric_files = {
                    "Latency": "performance_latency.json",
                    "Throughput": "performance_throughput.json",
                    "Resources": "performance_resource_utilization.json",
                    "Cost": "performance_cost_analysis.json",
                    "Scalability": "performance_scalability.json",
                }

                for mtab, (mname, mfile) in zip(metric_tabs, metric_files.items()):
                    with mtab:
                        mpath = sel.parent / mfile
                        if mpath.exists():
                            try:
                                mdata = json.loads(mpath.read_text())
                                if "error" in mdata:
                                    st.warning(f"Error: {mdata['error']}")
                                elif mname == "Latency":
                                    # Critical path
                                    cp = mdata.get("critical_path", [])
                                    if cp:
                                        st.markdown(f"**Critical Path:** {' → '.join(cp)}")
                                    st.metric("Parallelism Ratio", f"{mdata.get('parallelism_ratio', 1):.2f}x")
                                    hotspots = mdata.get("hotspots", [])
                                    if hotspots:
                                        st.markdown("**Latency Hotspots:**")
                                        for h in hotspots:
                                            st.warning(f"⚠ {h['agent']}: {h['duration_ms']:.0f}ms — {h.get('recommendation', '')}")
                                    # Per-model latency
                                    per_model = mdata.get("per_model_latency", {})
                                    if per_model:
                                        st.markdown("**Per-Model Latency:**")
                                        model_rows = []
                                        for model, vals in per_model.items():
                                            model_rows.append({
                                                "Model": model,
                                                "Avg (ms)": round(vals.get("avg_ms", 0), 1),
                                                "P50 (ms)": round(vals.get("p50_ms", 0), 1),
                                                "P95 (ms)": round(vals.get("p95_ms", 0), 1),
                                                "Calls": vals.get("calls", 0),
                                            })
                                        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)
                                elif mname == "Throughput":
                                    st.metric("Requests/sec", f"{mdata.get('requests_per_second', 0):.3f}")
                                    st.metric("Tokens/sec", f"{mdata.get('tokens_per_second', 0):.1f}")
                                    cc = mdata.get("concurrent_capacity", {})
                                    if cc:
                                        st.markdown(f"**Max Concurrent Agents:** {cc.get('max_concurrent_agents', 1)}")
                                        st.markdown(f"**Parallel Execution Ratio:** {cc.get('parallel_execution_ratio', 0):.2f}")
                                elif mname == "Resources":
                                    mode = mdata.get("mode", "trace_based")
                                    st.info(f"Mode: {mode}")
                                    if mode == "runtime_monitoring":
                                        cpu = mdata.get("cpu", {})
                                        mem = mdata.get("memory", {})
                                        st.metric("Avg CPU", f"{cpu.get('avg_cpu_percent', 'N/A')}%")
                                        st.metric("Peak CPU", f"{cpu.get('peak_cpu_percent', 'N/A')}%")
                                        st.metric("Avg Memory", f"{mem.get('avg_memory_mb', 'N/A')} MB")
                                        st.metric("Peak Memory", f"{mem.get('peak_memory_mb', 'N/A')} MB")
                                    else:
                                        cpu = mdata.get("cpu", {})
                                        mem = mdata.get("memory", {})
                                        st.metric("Avg Tokens/sec", f"{cpu.get('avg_tokens_per_second', 0):.1f}")
                                        st.metric("Peak Tokens/sec", f"{cpu.get('peak_tokens_per_second', 0):.1f}")
                                        st.metric("Est. Peak Memory", f"{mem.get('estimated_peak_memory_mb', 0):.1f} MB")
                                elif mname == "Cost":
                                    cost_data = mdata.get("estimated_cost_usd", {})
                                    st.metric("Total Cost", f"${cost_data.get('total', 0):.6f}")
                                    per_model_cost = cost_data.get("per_model", {})
                                    if per_model_cost:
                                        st.markdown("**Per-Model Cost:**")
                                        cost_rows = []
                                        for model, c in per_model_cost.items():
                                            cost_rows.append({"Model": model, "Cost (USD)": f"${c:.6f}"})
                                        st.dataframe(pd.DataFrame(cost_rows), use_container_width=True, hide_index=True)
                                    per_agent_cost = cost_data.get("per_agent", {})
                                    if per_agent_cost:
                                        st.markdown("**Per-Agent Cost:**")
                                        ac_rows = []
                                        for agent, c in per_agent_cost.items():
                                            ac_rows.append({"Agent": agent, "Cost (USD)": f"${c:.6f}"})
                                        st.dataframe(pd.DataFrame(ac_rows), use_container_width=True, hide_index=True)
                                    st.metric("Reasoning Token Ratio", f"{mdata.get('reasoning_token_ratio', 0):.1%}")
                                    st.metric("Cost per Task", f"${mdata.get('cost_per_task', {}).get('avg_cost_per_task_usd', 0):.6f}")
                                elif mname == "Scalability":
                                    runs = mdata.get("runs_compared", 1)
                                    st.metric("Runs Compared", runs)
                                    bottleneck = mdata.get("bottleneck_agent")
                                    st.metric("Bottleneck Agent", bottleneck or "None identified")
                                    scaling = mdata.get("scaling_metrics", {})
                                    if scaling:
                                        for key, val in scaling.items():
                                            if isinstance(val, dict) and "scaling_type" in val:
                                                st.metric(key.replace("_", " ").title(),
                                                          val["scaling_type"])
                                    recs = mdata.get("recommendations", [])
                                    if recs:
                                        st.markdown("**Recommendations:**")
                                        for r in recs:
                                            st.info(f"→ {r}")
                            except Exception as e:
                                st.warning(f"Could not load {mname}: {e}")
                        else:
                            st.info(f"No {mname.lower()} metric data found. Run: `python run_evaluation.py --layer performance -t <trace>`")
            else:
                st.info("No session data found in performance traces.")
    else:
        st.info("No performance evaluation results found. Run: `python run_evaluation.py --layer performance -t <trace>`")

# ── Run Evaluation ───────────────────────────────────────────────────────
with tab_run:
    hdr("Run Evaluation", "Execute evaluation on MAS traces")
    st.markdown("### Configuration")
    c1, c2 = st.columns(2)
    with c1:
        tf = load_trace_files()
        src = st.radio("Trace Source", ["Select Existing", "Upload New"],
                       horizontal=True, key="trace_src")
        if src == "Select Existing":
            selected_trace = (st.selectbox("Select Trace File", tf,
                                           format_func=lambda x: x.name, key="tr_sel")
                              if tf else None)
            if not tf: st.warning("No trace files found")
        else:
            up = st.file_uploader("Upload Trace JSON", type=["json"], key="tr_up")
            if up:
                p = Path("traces") / up.name
                p.parent.mkdir(exist_ok=True)
                with open(p, "wb") as f: f.write(up.getbuffer())
                selected_trace = p
                st.success(f"Uploaded: {up.name}")
            else:
                selected_trace = None
    with c2:
        st.markdown("**Options**")
        skip_h = st.checkbox("Skip Hallucination Analysis", value=False, key="skip_h")
        model = st.selectbox("LLM Model",
            ["google/gemma-3-4b-it:free", "openai/gpt-4o-mini",
             "anthropic/claude-3-haiku"], index=0, key="model_sel")
    st.divider()

    if st.button("Run Evaluation", use_container_width=True, key="run_btn"):
        if selected_trace:
            with st.spinner("Running evaluation..."):
                try:
                    st.markdown("### Step 1  Generating Fact Table")
                    prog = st.progress(0)
                    layout = ensure_run_layout(trace_file=selected_trace)
                    gen = FactTableGenerator(model=model)
                    ft = gen.generate_fact_table(str(selected_trace), str(layout.fact_table_path))
                    prog.progress(50)
                    st.success(f"Fact table: {len(ft.get('all_facts', []))} facts")
                    if not skip_h:
                        st.markdown("### Step 2  Hallucination Analysis")
                        try:
                            an = run_artifact_layer(
                                step="hallucination",
                                fact_table_path=layout.fact_table_path,
                                run_id=layout.example_name,
                                output_dir=config.DEFAULT_OUTPUT_DIR,
                            )
                            prog.progress(100)
                            gs = an.get("hallucination_analysis", {}).get("summary", {}).get("groundedness_score", 0)
                            st.success(f"Done — Groundedness: {gs:.1%}")
                        except ImportError:
                            st.warning("Requires: pip install sentence-transformers scikit-learn")
                            prog.progress(100)
                    else:
                        prog.progress(100)
                        st.info("Hallucination analysis skipped")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please select or upload a trace file")

# ── Footer ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding:2rem 0 1rem; animation: fadeIn 0.6s ease 0.5s both;">
    <hr style="border:none; height:1px; background:linear-gradient(90deg, transparent, #D5CEC4, transparent); margin-bottom:1rem;">
    <p style="font-size:0.7rem; color:#bbb !important; letter-spacing:0.05em;">
        MASEF v1.0.0  |  Multi-Agent System Eval Framework  |  2026
    </p>
</div>
""", unsafe_allow_html=True)
