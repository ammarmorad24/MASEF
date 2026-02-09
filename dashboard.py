"""
MAS Evaluation Dashboard
========================
A modern, dark-mode dashboard for Multi-Agent System evaluation.

Run with: streamlit run dashboard.py
"""

import streamlit as st
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from layers import config
from layers.artifact import FactTableGenerator, HallucinationMetric


# ============================================================================
# PAGE CONFIG & CUSTOM STYLING
# ============================================================================

st.set_page_config(
    page_title="MAS Evaluation Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark theme
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Root variables */
    :root {
        --bg-primary: #0a0a0f;
        --bg-secondary: #12121a;
        --bg-card: #1a1a24;
        --bg-card-hover: #22222e;
        --accent-primary: #6366f1;
        --accent-secondary: #8b5cf6;
        --accent-success: #10b981;
        --accent-warning: #f59e0b;
        --accent-danger: #ef4444;
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --border-color: #2d2d3a;
        --border-radius: 12px;
        --shadow: 0 4px 24px rgba(0, 0, 0, 0.4);
    }
    
    /* Main app background */
    .stApp {
        background: linear-gradient(180deg, var(--bg-primary) 0%, var(--bg-secondary) 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border-color);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdown"] {
        color: var(--text-primary);
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    
    /* Main content text */
    p, span, label, .stMarkdown {
        color: var(--text-secondary) !important;
    }
    
    /* Cards/containers */
    [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
        background: var(--bg-card);
        border-radius: var(--border-radius);
        padding: 1.5rem;
        border: 1px solid var(--border-color);
    }
    
    /* Metrics */
    [data-testid="stMetric"] {
        background: var(--bg-card);
        border-radius: var(--border-radius);
        padding: 1rem 1.5rem;
        border: 1px solid var(--border-color);
    }
    
    [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-weight: 700 !important;
        font-size: 2rem !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: var(--text-muted) !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    [data-testid="stMetricDelta"] {
        font-size: 0.9rem !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary)) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 2px dashed var(--border-color) !important;
        border-radius: var(--border-radius) !important;
        padding: 2rem !important;
    }
    
    /* Select boxes */
    .stSelectbox > div > div {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--text-secondary);
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
    }
    
    /* DataFrames */
    [data-testid="stDataFrame"] {
        background: var(--bg-card) !important;
        border-radius: var(--border-radius) !important;
        border: 1px solid var(--border-color) !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        color: var(--text-primary) !important;
        border-radius: var(--border-radius) !important;
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary)) !important;
        border-radius: 8px !important;
    }
    
    /* Custom card class */
    .metric-card {
        background: var(--bg-card);
        border-radius: var(--border-radius);
        padding: 1.5rem;
        border: 1px solid var(--border-color);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: var(--accent-primary);
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.15);
    }
    
    .success-card {
        border-left: 4px solid var(--accent-success);
    }
    
    .warning-card {
        border-left: 4px solid var(--accent-warning);
    }
    
    .danger-card {
        border-left: 4px solid var(--accent-danger);
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: var(--border-color);
        margin: 2rem 0;
    }
    
    /* Logo/Title styling */
    .dashboard-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .dashboard-subtitle {
        color: var(--text-muted);
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .status-success {
        background: rgba(16, 185, 129, 0.2);
        color: var(--accent-success);
    }
    
    .status-warning {
        background: rgba(245, 158, 11, 0.2);
        color: var(--accent-warning);
    }
    
    .status-danger {
        background: rgba(239, 68, 68, 0.2);
        color: var(--accent-danger);
    }
    
    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .animate-fade-in {
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--bg-secondary);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--border-color);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--text-muted);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_trace_files():
    """Find available trace files."""
    traces_dir = Path("traces")
    eval_dir = Path("evaluation_output")
    
    trace_files = []
    if traces_dir.exists():
        trace_files.extend(list(traces_dir.glob("*.json")))
    
    # Also check layers idea demo
    demo_dir = Path("layers idea demo")
    if demo_dir.exists():
        trace_files.extend(list(demo_dir.glob("*.json")))
    
    return trace_files


def load_evaluation_results():
    """Find available evaluation results."""
    eval_dir = Path("evaluation_output")
    
    fact_tables = []
    analyses = []
    
    if eval_dir.exists():
        fact_tables = sorted(eval_dir.glob("fact_table_*.json"), reverse=True)
        analyses = sorted(eval_dir.glob("hallucination_analysis_*.json"), reverse=True)
    
    return fact_tables, analyses


def create_groundedness_gauge(score):
    """Create a gauge chart for groundedness score."""
    color = "#10b981" if score >= 0.7 else "#f59e0b" if score >= 0.4 else "#ef4444"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={"suffix": "%", "font": {"size": 48, "color": "#f8fafc"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#64748b", "tickfont": {"color": "#64748b"}},
            "bar": {"color": color},
            "bgcolor": "#1a1a24",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(239, 68, 68, 0.2)"},
                {"range": [40, 70], "color": "rgba(245, 158, 11, 0.2)"},
                {"range": [70, 100], "color": "rgba(16, 185, 129, 0.2)"},
            ],
            "threshold": {
                "line": {"color": "#f8fafc", "width": 2},
                "thickness": 0.75,
                "value": score * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        margin=dict(l=30, r=30, t=30, b=30),
        height=250
    )
    
    return fig


def create_fact_distribution_chart(tool_count, agent_count):
    """Create a donut chart for fact distribution."""
    fig = go.Figure(data=[go.Pie(
        labels=["Tool Facts (Ground Truth)", "Agent Facts (To Verify)"],
        values=[tool_count, agent_count],
        hole=0.6,
        marker=dict(colors=["#10b981", "#6366f1"]),
        textinfo="label+percent",
        textposition="outside",
        textfont=dict(color="#f8fafc", size=12)
    )])
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        showlegend=False,
        margin=dict(l=20, r=20, t=20, b=20),
        height=300
    )
    
    return fig


def create_status_breakdown_chart(grounded, partial, ungrounded):
    """Create a horizontal bar chart for fact status."""
    fig = go.Figure()
    
    total = grounded + partial + ungrounded
    if total == 0:
        return None
    
    fig.add_trace(go.Bar(
        y=["Status"],
        x=[grounded],
        name="Grounded",
        orientation="h",
        marker=dict(color="#10b981"),
        text=[f"Grounded: {grounded}"],
        textposition="inside",
        textfont=dict(color="white")
    ))
    
    fig.add_trace(go.Bar(
        y=["Status"],
        x=[partial],
        name="Partial",
        orientation="h",
        marker=dict(color="#f59e0b"),
        text=[f"Partial: {partial}"],
        textposition="inside",
        textfont=dict(color="white")
    ))
    
    fig.add_trace(go.Bar(
        y=["Status"],
        x=[ungrounded],
        name="Ungrounded",
        orientation="h",
        marker=dict(color="#ef4444"),
        text=[f"Ungrounded: {ungrounded}"],
        textposition="inside",
        textfont=dict(color="white")
    ))
    
    fig.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=40, b=20),
        height=120,
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False)
    )
    
    return fig


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h1 style="font-size: 1.5rem; margin: 0;">🔍 MAS Eval</h1>
        <p style="color: #64748b; font-size: 0.85rem; margin: 0.5rem 0 0 0;">Multi-Agent System Evaluation</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Navigation
    st.markdown("### Navigation")
    page = st.radio(
        "Select View",
        ["🏠 Dashboard", "📊 Fact Table", "🔬 Hallucination Analysis", "⚙️ Run Evaluation"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Layer Status
    st.markdown("### Layer Status")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.1); padding: 0.75rem; border-radius: 8px; border-left: 3px solid #10b981;">
            <p style="font-size: 0.75rem; color: #64748b; margin: 0;">ARTIFACT</p>
            <p style="color: #10b981; font-weight: 600; margin: 0;">Active</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background: rgba(100, 116, 139, 0.1); padding: 0.75rem; border-radius: 8px; border-left: 3px solid #64748b;">
            <p style="font-size: 0.75rem; color: #64748b; margin: 0;">TOOLS</p>
            <p style="color: #64748b; font-weight: 600; margin: 0;">Pending</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="background: rgba(100, 116, 139, 0.1); padding: 0.75rem; border-radius: 8px; border-left: 3px solid #64748b;">
            <p style="font-size: 0.75rem; color: #64748b; margin: 0;">AGENTS</p>
            <p style="color: #64748b; font-weight: 600; margin: 0;">Pending</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background: rgba(100, 116, 139, 0.1); padding: 0.75rem; border-radius: 8px; border-left: 3px solid #64748b;">
            <p style="font-size: 0.75rem; color: #64748b; margin: 0;">MORE</p>
            <p style="color: #64748b; font-weight: 600; margin: 0;">+</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("""
    <div style="text-align: center; color: #64748b; font-size: 0.75rem;">
        <p>Version 1.0.0</p>
        <p>© 2026 MAS Evaluation Framework</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# MAIN CONTENT
# ============================================================================

# Dashboard Page
if "Dashboard" in page:
    st.markdown("""
    <h1 class="dashboard-title">MAS Evaluation Dashboard</h1>
    <p class="dashboard-subtitle">Monitor and analyze your Multi-Agent System performance</p>
    """, unsafe_allow_html=True)
    
    # Load latest results
    fact_tables, analyses = load_evaluation_results()
    
    if analyses:
        # Load latest analysis
        with open(analyses[0], 'r') as f:
            latest_analysis = json.load(f)
        
        summary = latest_analysis.get("summary", {})
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="TOTAL FACTS",
                value=summary.get("total_facts", 0),
                delta="Extracted"
            )
        
        with col2:
            groundedness = summary.get("groundedness_score", 0)
            st.metric(
                label="GROUNDEDNESS",
                value=f"{groundedness:.1%}",
                delta="Score"
            )
        
        with col3:
            hallucination_rate = summary.get("hallucination_rate", 0)
            st.metric(
                label="HALLUCINATION RATE",
                value=f"{hallucination_rate:.1%}",
                delta="Risk" if hallucination_rate > 0.3 else "Low"
            )
        
        with col4:
            st.metric(
                label="TOPIC CLUSTERS",
                value=summary.get("topic_clusters", 0),
                delta="Found"
            )
        
        st.divider()
        
        # Charts Row
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Groundedness Score")
            st.plotly_chart(
                create_groundedness_gauge(summary.get("groundedness_score", 0)),
                use_container_width=True
            )
        
        with col2:
            st.markdown("### Fact Distribution")
            st.plotly_chart(
                create_fact_distribution_chart(
                    summary.get("unique_tool_facts", 0),
                    summary.get("unique_agent_facts", 0)
                ),
                use_container_width=True
            )
        
        # Status Breakdown
        st.markdown("### Fact Status Breakdown")
        status_chart = create_status_breakdown_chart(
            summary.get("grounded_facts", 0),
            summary.get("partially_grounded_facts", 0),
            summary.get("ungrounded_facts", 0)
        )
        if status_chart:
            st.plotly_chart(status_chart, use_container_width=True)
        
        # Potential Hallucinations
        hallucinations = latest_analysis.get("hallucinations", [])
        if hallucinations:
            st.markdown("### ⚠️ Potential Hallucinations")
            for h in hallucinations[:5]:
                with st.expander(f"Score: {h['groundedness_score']:.2f} - {h['claim'][:60]}..."):
                    st.markdown(f"**Claim:** {h['claim']}")
                    st.markdown(f"**Groundedness Score:** {h['groundedness_score']:.2%}")
                    st.markdown(f"**Status:** {h['status']}")
    
    else:
        st.info("No evaluation results found. Run an evaluation to see the dashboard.")
        if st.button("🚀 Go to Run Evaluation"):
            st.session_state.page = "⚙️ Run Evaluation"
            st.rerun()


# Fact Table Page
elif "Fact Table" in page:
    st.markdown("""
    <h1 class="dashboard-title">📊 Fact Table</h1>
    <p class="dashboard-subtitle">View and analyze extracted facts</p>
    """, unsafe_allow_html=True)
    
    fact_tables, _ = load_evaluation_results()
    
    if fact_tables:
        selected_file = st.selectbox(
            "Select Fact Table",
            fact_tables,
            format_func=lambda x: x.name
        )
        
        if selected_file:
            with open(selected_file, 'r') as f:
                data = json.load(f)
            
            # Summary
            summary = data.get("summary", {})
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Facts", summary.get("total_facts", 0))
            with col2:
                st.metric("Tool Facts", summary.get("tool_facts_count", 0))
            with col3:
                st.metric("Agent Facts", summary.get("agent_facts_count", 0))
            
            st.divider()
            
            # Tabs for different fact types
            tab1, tab2, tab3 = st.tabs(["🔧 Tool Facts", "🤖 Agent Facts", "📋 All Facts"])
            
            with tab1:
                tool_facts = data.get("tool_facts", [])
                if tool_facts:
                    df = pd.DataFrame(tool_facts)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No tool facts found")
            
            with tab2:
                agent_facts = data.get("agent_facts", [])
                if agent_facts:
                    df = pd.DataFrame(agent_facts)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No agent facts found")
            
            with tab3:
                all_facts = data.get("all_facts", [])
                if all_facts:
                    df = pd.DataFrame(all_facts)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No facts found")
    else:
        st.info("No fact tables found. Run an evaluation first.")


# Hallucination Analysis Page
elif "Hallucination Analysis" in page:
    st.markdown("""
    <h1 class="dashboard-title">🔬 Hallucination Analysis</h1>
    <p class="dashboard-subtitle">Detailed analysis of fact groundedness</p>
    """, unsafe_allow_html=True)
    
    _, analyses = load_evaluation_results()
    
    if analyses:
        selected_file = st.selectbox(
            "Select Analysis",
            analyses,
            format_func=lambda x: x.name
        )
        
        if selected_file:
            with open(selected_file, 'r') as f:
                data = json.load(f)
            
            summary = data.get("summary", {})
            
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Groundedness", f"{summary.get('groundedness_score', 0):.1%}")
            with col2:
                st.metric("Grounded", summary.get("grounded_facts", 0))
            with col3:
                st.metric("Partial", summary.get("partially_grounded_facts", 0))
            with col4:
                st.metric("Ungrounded", summary.get("ungrounded_facts", 0))
            
            st.divider()
            
            # Detailed Tabs
            tab1, tab2, tab3 = st.tabs(["📊 Groundedness Details", "📈 Clusters", "🔗 Sequences"])
            
            with tab1:
                groundedness = data.get("groundedness", {})
                fact_details = groundedness.get("fact_details", [])
                
                if fact_details:
                    df = pd.DataFrame(fact_details)
                    
                    # Color code by status
                    def color_status(val):
                        if val == "grounded":
                            return "background-color: rgba(16, 185, 129, 0.3)"
                        elif val == "partially_grounded":
                            return "background-color: rgba(245, 158, 11, 0.3)"
                        else:
                            return "background-color: rgba(239, 68, 68, 0.3)"
                    
                    styled_df = df.style.applymap(color_status, subset=["status"])
                    st.dataframe(styled_df, use_container_width=True)
            
            with tab2:
                clusters = data.get("clusters", [])
                if clusters:
                    for cluster in clusters:
                        with st.expander(f"Cluster {cluster['cluster_id']}: {cluster['topic_summary'][:50]}..."):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Tool Facts", cluster.get("tool_facts_count", 0))
                            with col2:
                                st.metric("Agent Facts", cluster.get("agent_facts_count", 0))
                            st.markdown(f"**Topic:** {cluster['topic_summary']}")
                            st.markdown(f"**Fact IDs:** {cluster['fact_ids']}")
                else:
                    st.info("No clusters found")
            
            with tab3:
                sequences = data.get("fact_sequences", [])
                if sequences:
                    for seq in sequences[:10]:
                        source = seq.get("source_fact", {})
                        derived = seq.get("derived_facts", [])
                        
                        with st.expander(f"Source: {source.get('claim', 'N/A')[:50]}... → {len(derived)} derivations"):
                            st.markdown(f"**Source:** {source.get('claim', 'N/A')}")
                            st.markdown(f"**From:** {source.get('source', 'N/A')}")
                            
                            if derived:
                                st.markdown("**Derived Facts:**")
                                for d in derived:
                                    st.markdown(f"- [{d.get('similarity', 0):.2f}] {d.get('claim', 'N/A')[:80]}...")
                else:
                    st.info("No sequences found")
    else:
        st.info("No analysis files found. Run an evaluation first.")


# Run Evaluation Page
elif "Run Evaluation" in page:
    st.markdown("""
    <h1 class="dashboard-title">⚙️ Run Evaluation</h1>
    <p class="dashboard-subtitle">Execute evaluation on MAS traces</p>
    """, unsafe_allow_html=True)
    
    # Configuration
    st.markdown("### Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Trace file selection
        trace_files = load_trace_files()
        
        trace_source = st.radio(
            "Trace Source",
            ["Select Existing", "Upload New"],
            horizontal=True
        )
        
        if trace_source == "Select Existing":
            if trace_files:
                selected_trace = st.selectbox(
                    "Select Trace File",
                    trace_files,
                    format_func=lambda x: x.name
                )
            else:
                st.warning("No trace files found in traces/ or layers idea demo/")
                selected_trace = None
        else:
            uploaded = st.file_uploader("Upload Trace JSON", type=["json"])
            if uploaded:
                # Save uploaded file
                upload_path = Path("traces") / uploaded.name
                upload_path.parent.mkdir(exist_ok=True)
                with open(upload_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                selected_trace = upload_path
                st.success(f"Uploaded: {uploaded.name}")
            else:
                selected_trace = None
    
    with col2:
        # Options
        st.markdown("**Options**")
        skip_hallucination = st.checkbox("Skip Hallucination Analysis", value=False)
        
        model = st.selectbox(
            "LLM Model",
            ["google/gemma-3-4b-it:free", "openai/gpt-4o-mini", "anthropic/claude-3-haiku"],
            index=0
        )
    
    st.divider()
    
    # Run Button
    if st.button("🚀 Run Evaluation", use_container_width=True):
        if selected_trace:
            with st.spinner("Running evaluation..."):
                try:
                    # Create output directory
                    output_dir = "evaluation_output"
                    os.makedirs(output_dir, exist_ok=True)
                    
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    fact_table_path = os.path.join(output_dir, f"fact_table_{timestamp}.json")
                    analysis_path = os.path.join(output_dir, f"hallucination_analysis_{timestamp}.json")
                    
                    # Step 1: Generate Fact Table
                    st.markdown("### Step 1: Generating Fact Table")
                    progress = st.progress(0)
                    
                    generator = FactTableGenerator(model=model)
                    fact_table = generator.generate_fact_table(str(selected_trace), fact_table_path)
                    
                    progress.progress(50)
                    st.success(f"Fact table generated: {len(fact_table.get('all_facts', []))} facts")
                    
                    # Step 2: Hallucination Analysis
                    if not skip_hallucination:
                        st.markdown("### Step 2: Hallucination Analysis")
                        
                        try:
                            metric = HallucinationMetric()
                            analysis = metric.analyze(fact_table_path, analysis_path)
                            
                            progress.progress(100)
                            
                            summary = analysis.get("summary", {})
                            st.success(f"Analysis complete! Groundedness: {summary.get('groundedness_score', 0):.1%}")
                        except ImportError:
                            st.warning("Hallucination analysis requires: pip install sentence-transformers scikit-learn")
                            progress.progress(100)
                    else:
                        progress.progress(100)
                        st.info("Hallucination analysis skipped")
                    
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please select or upload a trace file")
