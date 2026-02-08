"""
Trace Viewer GUI - Visualizes parsed trace layers and metrics

Features:
- Load trace JSON files
- View 3 layers: Artifacts, Agent Steps, Tool Executions
- Calculate and display hallucination metrics
- Generate and view fact tables
- Run advanced hallucination analysis with expectations
"""

import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import uuid
import os
import threading
from datetime import datetime
from typing import Dict, List, Any

# Import fact table and hallucination metric modules
try:
    from fact_table_gen import FactTableGenerator, Fact
    FACT_TABLE_AVAILABLE = True
except ImportError:
    FACT_TABLE_AVAILABLE = False
    print("Warning: fact_table_gen module not available")

try:
    from hallucination_metric import HallucinationMetric
    HALLUCINATION_METRIC_AVAILABLE = True
except ImportError:
    HALLUCINATION_METRIC_AVAILABLE = False
    print("Warning: hallucination_metric module not available")


# ---------------------------------------------------------
# PARSER CLASSES (Embedded from PARSER.py)
# ---------------------------------------------------------

class EvaluationSystem:
    def __init__(self):
        self.artifacts = []       
        self.agent_steps = []     
        self.tool_executions = [] 

    def add_artifact(self, content, type, creator_id, source_ids=None, metadata=None):
        if source_ids is None:
            source_ids = []
            
        artifact = {
            "artifact_id": str(uuid.uuid4())[:8],
            "type": type,
            "content": content,
            "provenance": {
                "creator_id": creator_id,
                "source_artifact_ids": source_ids
            },
            "metadata": metadata or {}
        }
        self.artifacts.append(artifact)
        return artifact

    def add_tool_execution(self, tool_name, status, raw_output, called_by_step):
        artifact = self.add_artifact(
            content=raw_output, 
            type="raw_tool_output", 
            creator_id=f"tool:{tool_name}",
            source_ids=[] 
        )
        
        execution = {
            "execution_id": str(uuid.uuid4())[:8],
            "tool_name": tool_name,
            "status": status,
            "called_by_step_id": called_by_step,
            "produced_artifact_id": artifact['artifact_id']
        }
        self.tool_executions.append(execution)
        return execution

    def add_agent_step(self, agent_id, intent, input_artifact_ids, output_content):
        output_artifact = self.add_artifact(
            content=output_content,
            type="agent_output",
            creator_id=agent_id,
            source_ids=input_artifact_ids
        )

        step = {
            "step_id": str(uuid.uuid4())[:8],
            "agent_id": agent_id,
            "intent": intent,
            "context_window_inputs": input_artifact_ids, 
            "produced_artifact_id": output_artifact['artifact_id']
        }
        self.agent_steps.append(step)
        return step


def parse_trace(json_data: Dict) -> EvaluationSystem:
    """Parse trace JSON into evaluation system layers."""
    system = EvaluationSystem()
    
    span_to_step_map = {}
    all_previous_artifacts = [] 

    spans = sorted(json_data.get('spans', []), key=lambda x: x.get('start_time', 0))

    for span in spans:
        # 1. PARSE AGENT STEPS
        if span['name'] == 'MAS.agent.step':
            agent_id = span['attributes'].get('agent.role', 'unknown')
            intent = span['attributes'].get('mas.step.intent', 'unknown')
            input_context = list(all_previous_artifacts) 
            
            span_to_step_map[span['span_id']] = {
                "agent_id": agent_id, 
                "intent": intent, 
                "inputs": input_context,
                "span_id": span['span_id']
            }

        # 2. PARSE TOOL CALLS
        elif span['name'] == 'Tool.call':
            tool_name = span['attributes'].get('tool.name', 'unknown_tool')
            raw_output = span['attributes'].get('tool.output', '')
            parent_step_id = span['parent_span_id']
            
            status = "success"
            if isinstance(raw_output, str):
                try:
                    output_parsed = json.loads(raw_output)
                    if output_parsed.get('error') or output_parsed.get('fallback'):
                        status = "partial" if output_parsed.get('fallback') else "error"
                except:
                    pass
            
            exec_record = system.add_tool_execution(
                tool_name=tool_name,
                status=status,
                raw_output=raw_output,
                called_by_step=parent_step_id
            )
            
            all_previous_artifacts.append(exec_record['produced_artifact_id'])

        # 3. PARSE MAS.message
        elif span['name'] == 'MAS.message':
            parent_span = span['parent_span_id']
            message_content = span['attributes'].get('mas.message.content', '')
            sender = span['attributes'].get('mas.message.sender', 'unknown')
            receiver = span['attributes'].get('mas.message.receiver', 'unknown')
            message_type = span['attributes'].get('mas.message.type', 'unknown')
            
            if parent_span in span_to_step_map:
                step_info = span_to_step_map[parent_span]
                
                step_record = system.add_agent_step(
                    agent_id=step_info['agent_id'],
                    intent=step_info['intent'],
                    input_artifact_ids=step_info['inputs'],
                    output_content=message_content
                )
                
                step_record['message_type'] = message_type
                step_record['sender'] = sender
                step_record['receiver'] = receiver
                
                all_previous_artifacts.append(step_record['produced_artifact_id'])

        # 4. PARSE MAS.memory
        elif span['name'] == 'MAS.memory':
            parent_span = span['parent_span_id']
            operation = span['attributes'].get('mas.memory.operation', 'unknown')
            key = span['attributes'].get('mas.memory.key', '')
            value = span['attributes'].get('mas.memory.value', '')
            
            artifact = system.add_artifact(
                content=value,
                type=f"memory_{operation}",
                creator_id=f"memory:{operation}",
                source_ids=list(all_previous_artifacts),
                metadata={"key": key, "operation": operation}
            )
            
            if parent_span in span_to_step_map:
                step_info = span_to_step_map[parent_span]
                
                step_record = system.add_agent_step(
                    agent_id=step_info['agent_id'],
                    intent=step_info['intent'],
                    input_artifact_ids=step_info['inputs'],
                    output_content=f"Memory {operation}: {key} -> {value}"
                )
                
                all_previous_artifacts.append(step_record['produced_artifact_id'])

    return system


# ---------------------------------------------------------
# METRICS CALCULATION
# ---------------------------------------------------------

def calculate_basic_metrics(system: EvaluationSystem, trace_data: Dict) -> Dict[str, Any]:
    """Calculate basic metrics from parsed trace."""
    
    # Count artifacts by type
    tool_artifacts = [a for a in system.artifacts if a['type'] == 'raw_tool_output']
    agent_artifacts = [a for a in system.artifacts if a['type'] == 'agent_output']
    memory_artifacts = [a for a in system.artifacts if a['type'].startswith('memory_')]
    
    # Calculate lineage depth
    max_depth = 0
    for artifact in system.artifacts:
        depth = len(artifact['provenance']['source_artifact_ids'])
        max_depth = max(max_depth, depth)
    
    # Tool status breakdown
    tool_statuses = {}
    for exec in system.tool_executions:
        status = exec['status']
        tool_statuses[status] = tool_statuses.get(status, 0) + 1
    
    # Agent flow analysis
    agent_flow = []
    for step in system.agent_steps:
        agent_flow.append({
            'agent': step['agent_id'],
            'intent': step['intent'],
            'inputs_count': len(step['context_window_inputs'])
        })
    
    # Information flow score (how much context passes through)
    total_inputs = sum(len(step['context_window_inputs']) for step in system.agent_steps)
    avg_context_size = total_inputs / max(1, len(system.agent_steps))
    
    # Grounding ratio (tool outputs vs agent outputs)
    grounding_ratio = len(tool_artifacts) / max(1, len(agent_artifacts))
    
    # Calculate potential hallucination indicators
    # (agent outputs with no tool grounding)
    ungrounded_agents = sum(1 for a in agent_artifacts 
                           if len(a['provenance']['source_artifact_ids']) == 0)
    
    return {
        "summary": {
            "total_artifacts": len(system.artifacts),
            "tool_artifacts": len(tool_artifacts),
            "agent_artifacts": len(agent_artifacts),
            "memory_artifacts": len(memory_artifacts),
            "total_agent_steps": len(system.agent_steps),
            "total_tool_executions": len(system.tool_executions)
        },
        "lineage": {
            "max_depth": max_depth,
            "avg_context_size": round(avg_context_size, 2)
        },
        "tool_status": tool_statuses,
        "grounding": {
            "grounding_ratio": round(grounding_ratio, 2),
            "ungrounded_agent_outputs": ungrounded_agents,
            "grounding_score": round(1 - (ungrounded_agents / max(1, len(agent_artifacts))), 2)
        },
        "agent_flow": agent_flow,
        "task": trace_data.get('task', {}).get('description', 'N/A'),
        "run_id": trace_data.get('run_id', 'N/A')
    }


# ---------------------------------------------------------
# GUI APPLICATION
# ---------------------------------------------------------

class TraceViewerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Trace Layer Viewer & Metrics")
        self.root.geometry("1500x950")
        
        # Data storage
        self.trace_data = None
        self.parsed_system = None
        self.metrics = None
        self.current_filepath = None
        
        # Fact table and hallucination data
        self.fact_table = None
        self.hallucination_results = None
        
        self._setup_ui()
        
    def _setup_ui(self):
        """Setup the main UI components."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Top toolbar
        toolbar = ttk.Frame(main_frame)
        toolbar.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(toolbar, text="📂 Load Trace JSON", command=self._load_trace).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="💾 Export Layers", command=self._export_layers).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="🔄 Refresh", command=self._refresh_view).pack(side=tk.LEFT, padx=5)
        
        # Separator
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        # Fact table buttons (new)
        if FACT_TABLE_AVAILABLE:
            ttk.Button(toolbar, text="📝 Generate Fact Table", command=self._generate_fact_table).pack(side=tk.LEFT, padx=5)
        if HALLUCINATION_METRIC_AVAILABLE:
            ttk.Button(toolbar, text="🔍 Run Hallucination Analysis", command=self._run_hallucination_analysis).pack(side=tk.LEFT, padx=5)
        
        self.file_label = ttk.Label(toolbar, text="No file loaded", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=20)
        
        # Status indicator for async operations
        self.status_label = ttk.Label(toolbar, text="", foreground="blue")
        self.status_label.pack(side=tk.RIGHT, padx=10)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Layer Views (3 panels)
        layers_frame = ttk.Frame(self.notebook)
        self.notebook.add(layers_frame, text="📊 Layer Views")
        self._setup_layers_tab(layers_frame)
        
        # Tab 2: Metrics Dashboard
        metrics_frame = ttk.Frame(self.notebook)
        self.notebook.add(metrics_frame, text="📈 Metrics Dashboard")
        self._setup_metrics_tab(metrics_frame)
        
        # Tab 3: Fact Table (new)
        fact_frame = ttk.Frame(self.notebook)
        self.notebook.add(fact_frame, text="📋 Fact Table")
        self._setup_fact_table_tab(fact_frame)
        
        # Tab 4: Hallucination Analysis (new)
        halluc_frame = ttk.Frame(self.notebook)
        self.notebook.add(halluc_frame, text="🎯 Hallucination Analysis")
        self._setup_hallucination_tab(halluc_frame)
        
        # Tab 5: Raw Trace
        raw_frame = ttk.Frame(self.notebook)
        self.notebook.add(raw_frame, text="📄 Raw Trace")
        self._setup_raw_tab(raw_frame)
        
    def _setup_layers_tab(self, parent):
        """Setup the 3-panel layer view."""
        # Create 3 columns
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.columnconfigure(2, weight=1)
        parent.rowconfigure(0, weight=1)
        
        # Layer 1: Artifacts (Data Lineage)
        layer1_frame = ttk.LabelFrame(parent, text="Layer 1: Artifacts (Data Lineage)", padding="5")
        layer1_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        self.layer1_tree = ttk.Treeview(layer1_frame, columns=("type", "creator", "sources"), show="headings", height=20)
        self.layer1_tree.heading("type", text="Type")
        self.layer1_tree.heading("creator", text="Creator")
        self.layer1_tree.heading("sources", text="Sources")
        self.layer1_tree.column("type", width=100)
        self.layer1_tree.column("creator", width=100)
        self.layer1_tree.column("sources", width=120)
        
        layer1_scroll = ttk.Scrollbar(layer1_frame, orient="vertical", command=self.layer1_tree.yview)
        self.layer1_tree.configure(yscrollcommand=layer1_scroll.set)
        
        self.layer1_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        layer1_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.layer1_tree.bind("<<TreeviewSelect>>", self._on_artifact_select)
        
        # Layer 2: Agent Steps (Control Flow)
        layer2_frame = ttk.LabelFrame(parent, text="Layer 2: Agent Steps (Control Flow)", padding="5")
        layer2_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        
        self.layer2_tree = ttk.Treeview(layer2_frame, columns=("agent", "intent", "inputs"), show="headings", height=20)
        self.layer2_tree.heading("agent", text="Agent")
        self.layer2_tree.heading("intent", text="Intent")
        self.layer2_tree.heading("inputs", text="# Inputs")
        self.layer2_tree.column("agent", width=80)
        self.layer2_tree.column("intent", width=150)
        self.layer2_tree.column("inputs", width=60)
        
        layer2_scroll = ttk.Scrollbar(layer2_frame, orient="vertical", command=self.layer2_tree.yview)
        self.layer2_tree.configure(yscrollcommand=layer2_scroll.set)
        
        self.layer2_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        layer2_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.layer2_tree.bind("<<TreeviewSelect>>", self._on_step_select)
        
        # Layer 3: Tool Executions (Grounding)
        layer3_frame = ttk.LabelFrame(parent, text="Layer 3: Tool Executions (Grounding)", padding="5")
        layer3_frame.grid(row=0, column=2, sticky="nsew", padx=5, pady=5)
        
        self.layer3_tree = ttk.Treeview(layer3_frame, columns=("tool", "status", "artifact"), show="headings", height=20)
        self.layer3_tree.heading("tool", text="Tool")
        self.layer3_tree.heading("status", text="Status")
        self.layer3_tree.heading("artifact", text="Artifact ID")
        self.layer3_tree.column("tool", width=100)
        self.layer3_tree.column("status", width=70)
        self.layer3_tree.column("artifact", width=80)
        
        layer3_scroll = ttk.Scrollbar(layer3_frame, orient="vertical", command=self.layer3_tree.yview)
        self.layer3_tree.configure(yscrollcommand=layer3_scroll.set)
        
        self.layer3_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        layer3_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.layer3_tree.bind("<<TreeviewSelect>>", self._on_tool_select)
        
        # Detail panel at bottom
        detail_frame = ttk.LabelFrame(parent, text="Details", padding="5")
        detail_frame.grid(row=1, column=0, columnspan=3, sticky="nsew", padx=5, pady=5)
        parent.rowconfigure(1, weight=0)
        
        self.detail_text = scrolledtext.ScrolledText(detail_frame, height=8, wrap=tk.WORD)
        self.detail_text.pack(fill=tk.BOTH, expand=True)
        
    def _setup_metrics_tab(self, parent):
        """Setup the metrics dashboard."""
        # Summary cards at top
        summary_frame = ttk.Frame(parent)
        summary_frame.pack(fill=tk.X, pady=10, padx=10)
        
        # Create metric cards
        self.metric_cards = {}
        metrics_to_show = [
            ("Total Artifacts", "total_artifacts", "#3498db"),
            ("Tool Outputs", "tool_artifacts", "#27ae60"),
            ("Agent Outputs", "agent_artifacts", "#e74c3c"),
            ("Grounding Score", "grounding_score", "#9b59b6"),
            ("Max Lineage Depth", "max_depth", "#f39c12"),
            ("Avg Context Size", "avg_context_size", "#1abc9c")
        ]
        
        for i, (label, key, color) in enumerate(metrics_to_show):
            card = ttk.LabelFrame(summary_frame, text=label, padding="10")
            card.grid(row=0, column=i, padx=5, pady=5, sticky="nsew")
            summary_frame.columnconfigure(i, weight=1)
            
            value_label = ttk.Label(card, text="--", font=("Helvetica", 24, "bold"))
            value_label.pack()
            self.metric_cards[key] = value_label
        
        # Detailed metrics section
        details_frame = ttk.LabelFrame(parent, text="Detailed Metrics", padding="10")
        details_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.metrics_text = scrolledtext.ScrolledText(details_frame, wrap=tk.WORD, font=("Consolas", 10))
        self.metrics_text.pack(fill=tk.BOTH, expand=True)
        
    def _setup_raw_tab(self, parent):
        """Setup the raw trace view."""
        self.raw_text = scrolledtext.ScrolledText(parent, wrap=tk.WORD, font=("Consolas", 9))
        self.raw_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def _setup_fact_table_tab(self, parent):
        """Setup the fact table view tab."""
        # Top controls
        controls_frame = ttk.Frame(parent)
        controls_frame.pack(fill=tk.X, pady=5, padx=10)
        
        ttk.Label(controls_frame, text="Filter by type:").pack(side=tk.LEFT, padx=5)
        self.fact_type_filter = ttk.Combobox(controls_frame, values=["All", "tool", "agent", "expectation"], state="readonly", width=15)
        self.fact_type_filter.set("All")
        self.fact_type_filter.pack(side=tk.LEFT, padx=5)
        self.fact_type_filter.bind("<<ComboboxSelected>>", self._filter_facts)
        
        ttk.Button(controls_frame, text="📥 Load Fact Table", command=self._load_fact_table_file).pack(side=tk.LEFT, padx=10)
        ttk.Button(controls_frame, text="💾 Save Fact Table", command=self._save_fact_table).pack(side=tk.LEFT, padx=5)
        
        # Fact count label
        self.fact_count_label = ttk.Label(controls_frame, text="Facts: 0", font=("Helvetica", 10, "bold"))
        self.fact_count_label.pack(side=tk.RIGHT, padx=10)
        
        # Main content - PanedWindow for resizable sections
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Summary frame at top
        summary_frame = ttk.LabelFrame(parent, text="Fact Table Summary", padding="5")
        paned.add(summary_frame, weight=1)
        
        self.fact_summary_text = scrolledtext.ScrolledText(summary_frame, height=6, wrap=tk.WORD, font=("Consolas", 10))
        self.fact_summary_text.pack(fill=tk.BOTH, expand=True)
        
        # Fact tree view
        tree_frame = ttk.LabelFrame(parent, text="Facts", padding="5")
        paned.add(tree_frame, weight=3)
        
        # Create treeview with columns
        columns = ("id", "type", "source", "claim", "verified")
        self.fact_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=15)
        
        self.fact_tree.heading("id", text="ID")
        self.fact_tree.heading("type", text="Type")
        self.fact_tree.heading("source", text="Source")
        self.fact_tree.heading("claim", text="Claim")
        self.fact_tree.heading("verified", text="Verified")
        
        self.fact_tree.column("id", width=40)
        self.fact_tree.column("type", width=80)
        self.fact_tree.column("source", width=150)
        self.fact_tree.column("claim", width=500)
        self.fact_tree.column("verified", width=70)
        
        fact_scroll_y = ttk.Scrollbar(tree_frame, orient="vertical", command=self.fact_tree.yview)
        fact_scroll_x = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.fact_tree.xview)
        self.fact_tree.configure(yscrollcommand=fact_scroll_y.set, xscrollcommand=fact_scroll_x.set)
        
        self.fact_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        fact_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.fact_tree.bind("<<TreeviewSelect>>", self._on_fact_select)
        
        # Detail panel for selected fact
        detail_frame = ttk.LabelFrame(parent, text="Fact Details", padding="5")
        paned.add(detail_frame, weight=1)
        
        self.fact_detail_text = scrolledtext.ScrolledText(detail_frame, height=6, wrap=tk.WORD, font=("Consolas", 10))
        self.fact_detail_text.pack(fill=tk.BOTH, expand=True)
    
    def _setup_hallucination_tab(self, parent):
        """Setup the hallucination analysis tab."""
        # Top controls
        controls_frame = ttk.Frame(parent)
        controls_frame.pack(fill=tk.X, pady=5, padx=10)
        
        ttk.Label(controls_frame, text="Groundedness Threshold:").pack(side=tk.LEFT, padx=5)
        self.grounded_threshold_var = tk.StringVar(value="0.85")
        ttk.Entry(controls_frame, textvariable=self.grounded_threshold_var, width=8).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(controls_frame, text="Creative Threshold:").pack(side=tk.LEFT, padx=5)
        self.creative_threshold_var = tk.StringVar(value="0.65")
        ttk.Entry(controls_frame, textvariable=self.creative_threshold_var, width=8).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(controls_frame, text="📥 Load Analysis", command=self._load_hallucination_file).pack(side=tk.LEFT, padx=10)
        ttk.Button(controls_frame, text="💾 Save Analysis", command=self._save_hallucination_results).pack(side=tk.LEFT, padx=5)
        
        # Main content
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Score cards at top
        scores_frame = ttk.LabelFrame(parent, text="Hallucination Scores", padding="10")
        paned.add(scores_frame, weight=1)
        
        # Create score cards
        cards_frame = ttk.Frame(scores_frame)
        cards_frame.pack(fill=tk.X)
        
        self.halluc_cards = {}
        halluc_metrics = [
            ("Groundedness", "groundedness_score", "#27ae60"),
            ("Hallucination Rate", "hallucination_rate", "#e74c3c"),
            ("Grounded Facts", "grounded_facts", "#3498db"),
            ("Hallucinations", "hallucinations", "#e74c3c"),
            ("Creative Reasoning", "creative_reasoning", "#f39c12"),
            ("Transformation Errors", "transformation_errors", "#9b59b6"),
            ("Downstream Propagation", "downstream_propagation", "#1abc9c"),
        ]
        
        for i, (label, key, color) in enumerate(halluc_metrics):
            card = ttk.LabelFrame(cards_frame, text=label, padding="5")
            card.grid(row=0, column=i, padx=3, pady=3, sticky="nsew")
            cards_frame.columnconfigure(i, weight=1)
            
            value_label = ttk.Label(card, text="--", font=("Helvetica", 16, "bold"))
            value_label.pack()
            self.halluc_cards[key] = value_label
        
        # Classification breakdown
        classification_frame = ttk.LabelFrame(parent, text="Fact Classification", padding="5")
        paned.add(classification_frame, weight=2)
        
        # Classification treeview
        class_columns = ("fact_id", "claim", "status", "score", "evidence")
        self.classification_tree = ttk.Treeview(classification_frame, columns=class_columns, show="headings", height=10)
        
        self.classification_tree.heading("fact_id", text="ID")
        self.classification_tree.heading("claim", text="Claim")
        self.classification_tree.heading("status", text="Status")
        self.classification_tree.heading("score", text="Score")
        self.classification_tree.heading("evidence", text="Best Evidence")
        
        self.classification_tree.column("fact_id", width=40)
        self.classification_tree.column("claim", width=400)
        self.classification_tree.column("status", width=120)
        self.classification_tree.column("score", width=60)
        self.classification_tree.column("evidence", width=300)
        
        class_scroll = ttk.Scrollbar(classification_frame, orient="vertical", command=self.classification_tree.yview)
        self.classification_tree.configure(yscrollcommand=class_scroll.set)
        
        self.classification_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        class_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.classification_tree.bind("<<TreeviewSelect>>", self._on_classification_select)
        
        # Detailed analysis text
        analysis_frame = ttk.LabelFrame(parent, text="Detailed Analysis Report", padding="5")
        paned.add(analysis_frame, weight=2)
        
        self.halluc_analysis_text = scrolledtext.ScrolledText(analysis_frame, wrap=tk.WORD, font=("Consolas", 10))
        self.halluc_analysis_text.pack(fill=tk.BOTH, expand=True)
        
    def _load_trace(self):
        """Load a trace JSON file."""
        filepath = filedialog.askopenfilename(
            title="Select Trace JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
            
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.trace_data = json.load(f)
            
            # Parse the trace
            self.parsed_system = parse_trace(self.trace_data)
            
            # Calculate metrics
            self.metrics = calculate_basic_metrics(self.parsed_system, self.trace_data)
            
            # Update UI
            self._update_layers_view()
            self._update_metrics_view()
            self._update_raw_view()
            
            self.file_label.config(text=f"Loaded: {filepath.split('/')[-1].split(chr(92))[-1]}", foreground="green")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load trace: {str(e)}")
            
    def _update_layers_view(self):
        """Update the layer tree views."""
        if not self.parsed_system:
            return
            
        # Clear existing items
        for tree in [self.layer1_tree, self.layer2_tree, self.layer3_tree]:
            for item in tree.get_children():
                tree.delete(item)
        
        # Layer 1: Artifacts
        for artifact in self.parsed_system.artifacts:
            sources = artifact['provenance']['source_artifact_ids']
            sources_str = ", ".join(sources[:3]) + ("..." if len(sources) > 3 else "") if sources else "ROOT"
            self.layer1_tree.insert("", "end", iid=artifact['artifact_id'], values=(
                artifact['type'],
                artifact['provenance']['creator_id'][:20],
                sources_str
            ))
        
        # Layer 2: Agent Steps
        for step in self.parsed_system.agent_steps:
            self.layer2_tree.insert("", "end", iid=step['step_id'], values=(
                step['agent_id'],
                step['intent'][:30] + "..." if len(step['intent']) > 30 else step['intent'],
                len(step['context_window_inputs'])
            ))
        
        # Layer 3: Tool Executions
        for exec in self.parsed_system.tool_executions:
            self.layer3_tree.insert("", "end", iid=exec['execution_id'], values=(
                exec['tool_name'],
                exec['status'],
                exec['produced_artifact_id']
            ))
            
    def _update_metrics_view(self):
        """Update the metrics dashboard."""
        if not self.metrics:
            return
            
        # Update metric cards
        summary = self.metrics['summary']
        lineage = self.metrics['lineage']
        grounding = self.metrics['grounding']
        
        self.metric_cards['total_artifacts'].config(text=str(summary['total_artifacts']))
        self.metric_cards['tool_artifacts'].config(text=str(summary['tool_artifacts']))
        self.metric_cards['agent_artifacts'].config(text=str(summary['agent_artifacts']))
        self.metric_cards['grounding_score'].config(text=f"{grounding['grounding_score']:.0%}")
        self.metric_cards['max_depth'].config(text=str(lineage['max_depth']))
        self.metric_cards['avg_context_size'].config(text=str(lineage['avg_context_size']))
        
        # Update detailed metrics text
        self.metrics_text.delete(1.0, tk.END)
        
        report = f"""
═══════════════════════════════════════════════════════════════
                    TRACE ANALYSIS REPORT
═══════════════════════════════════════════════════════════════

📋 TASK: {self.metrics['task']}
🔖 RUN ID: {self.metrics['run_id']}

───────────────────────────────────────────────────────────────
                      SUMMARY STATISTICS
───────────────────────────────────────────────────────────────

📊 Artifact Counts:
   • Total Artifacts:     {summary['total_artifacts']}
   • Tool Outputs:        {summary['tool_artifacts']}
   • Agent Outputs:       {summary['agent_artifacts']}
   • Memory Operations:   {summary['memory_artifacts']}

🔗 Agent Steps:           {summary['total_agent_steps']}
🔧 Tool Executions:       {summary['total_tool_executions']}

───────────────────────────────────────────────────────────────
                      LINEAGE ANALYSIS
───────────────────────────────────────────────────────────────

📈 Max Lineage Depth:     {lineage['max_depth']}
   (How deep the artifact dependency chain goes)

📊 Avg Context Size:      {lineage['avg_context_size']}
   (Average number of input artifacts per agent step)

───────────────────────────────────────────────────────────────
                      GROUNDING METRICS
───────────────────────────────────────────────────────────────

🎯 Grounding Ratio:       {grounding['grounding_ratio']}
   (Tool outputs per agent output)

⚠️  Ungrounded Outputs:   {grounding['ungrounded_agent_outputs']}
   (Agent outputs with no tool sources)

✅ Grounding Score:       {grounding['grounding_score']:.0%}
   (% of agent outputs with tool grounding)

───────────────────────────────────────────────────────────────
                      TOOL STATUS BREAKDOWN
───────────────────────────────────────────────────────────────
"""
        for status, count in self.metrics['tool_status'].items():
            icon = "✅" if status == "success" else "⚠️" if status == "partial" else "❌"
            report += f"\n   {icon} {status.upper()}: {count}"
            
        report += """

───────────────────────────────────────────────────────────────
                      AGENT FLOW ANALYSIS
───────────────────────────────────────────────────────────────
"""
        for i, flow in enumerate(self.metrics['agent_flow'], 1):
            report += f"\n   {i}. {flow['agent'].upper()}"
            report += f"\n      Intent: {flow['intent']}"
            report += f"\n      Inputs: {flow['inputs_count']} artifacts\n"
            
        report += """
═══════════════════════════════════════════════════════════════
"""
        
        self.metrics_text.insert(tk.END, report)
        
    def _update_raw_view(self):
        """Update the raw trace view."""
        if not self.trace_data:
            return
            
        self.raw_text.delete(1.0, tk.END)
        self.raw_text.insert(tk.END, json.dumps(self.trace_data, indent=2))
        
    def _on_artifact_select(self, event):
        """Handle artifact selection."""
        selection = self.layer1_tree.selection()
        if not selection:
            return
            
        artifact_id = selection[0]
        artifact = next((a for a in self.parsed_system.artifacts if a['artifact_id'] == artifact_id), None)
        
        if artifact:
            self._show_detail("Artifact Details", artifact)
            
    def _on_step_select(self, event):
        """Handle agent step selection."""
        selection = self.layer2_tree.selection()
        if not selection:
            return
            
        step_id = selection[0]
        step = next((s for s in self.parsed_system.agent_steps if s['step_id'] == step_id), None)
        
        if step:
            self._show_detail("Agent Step Details", step)
            
    def _on_tool_select(self, event):
        """Handle tool execution selection."""
        selection = self.layer3_tree.selection()
        if not selection:
            return
            
        exec_id = selection[0]
        execution = next((e for e in self.parsed_system.tool_executions if e['execution_id'] == exec_id), None)
        
        if execution:
            self._show_detail("Tool Execution Details", execution)
            
    def _show_detail(self, title: str, data: Dict):
        """Show detail in the detail panel."""
        self.detail_text.delete(1.0, tk.END)
        self.detail_text.insert(tk.END, f"=== {title} ===\n\n")
        self.detail_text.insert(tk.END, json.dumps(data, indent=2, default=str))
        
    def _export_layers(self):
        """Export parsed layers to JSON files."""
        if not self.parsed_system:
            messagebox.showwarning("Warning", "No trace loaded. Please load a trace first.")
            return
            
        folder = filedialog.askdirectory(title="Select Export Folder")
        if not folder:
            return
            
        try:
            # Export Layer 1
            with open(f"{folder}/layer1_artifacts.json", 'w') as f:
                json.dump(self.parsed_system.artifacts, f, indent=2)
                
            # Export Layer 2
            with open(f"{folder}/layer2_agent_steps.json", 'w') as f:
                json.dump(self.parsed_system.agent_steps, f, indent=2)
                
            # Export Layer 3
            with open(f"{folder}/layer3_tool_executions.json", 'w') as f:
                json.dump(self.parsed_system.tool_executions, f, indent=2)
                
            # Export Metrics
            with open(f"{folder}/metrics.json", 'w') as f:
                json.dump(self.metrics, f, indent=2)
                
            messagebox.showinfo("Success", f"Layers exported to:\n{folder}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export: {str(e)}")
            
    def _refresh_view(self):
        """Refresh all views."""
        if self.trace_data:
            self.parsed_system = parse_trace(self.trace_data)
            self.metrics = calculate_basic_metrics(self.parsed_system, self.trace_data)
            self._update_layers_view()
            self._update_metrics_view()
            self._update_raw_view()
    
    # ---------------------------------------------------------
    # FACT TABLE METHODS
    # ---------------------------------------------------------
    
    def _generate_fact_table(self):
        """Generate fact table from current trace."""
        if not self.trace_data:
            messagebox.showwarning("Warning", "No trace loaded. Please load a trace first.")
            return
        
        if not FACT_TABLE_AVAILABLE:
            messagebox.showerror("Error", "Fact table generator module not available.")
            return
        
        # Run in thread to avoid blocking UI
        self.status_label.config(text="Generating fact table...", foreground="blue")
        self.root.update()
        
        def generate():
            try:
                # Save only artifact layer as JSONL (reduces tokens/cost)
                temp_path = os.path.join(os.path.dirname(self.current_filepath or "."), "_temp_trace_artifacts.jsonl")
                task_desc = self.trace_data.get('task', {}).get('description', '')
                run_id = self.trace_data.get('run_id', '')
                
                with open(temp_path, 'w', encoding='utf-8') as f:
                    seq_idx = 0
                    for artifact in self.parsed_system.artifacts:
                        # Skip memory artifacts (no meaningful facts)
                        if artifact['type'].startswith('memory_'):
                            continue
                        # Skip agent outputs about memory operations
                        if 'memory:' in artifact['provenance']['creator_id']:
                            continue
                        # Skip agent outputs that are just memory operation summaries
                        content = artifact.get('content', '')
                        if isinstance(content, str) and content.startswith('Memory ') and ' -> ' in content:
                            continue
                        
                        # Map artifact type to source_type
                        if artifact['type'] == 'raw_tool_output':
                            source_type = 'tool'
                            source = artifact['provenance']['creator_id']
                        else:
                            source_type = 'agent'
                            source = f"agent:{artifact['provenance']['creator_id']}"
                        
                        jsonl_entry = {
                            'response': artifact['content'],
                            'source': source,
                            'span_id': artifact['artifact_id'],
                            'sequence_index': seq_idx,  # Artifact order for causality filtering
                            'question': task_desc if seq_idx == 0 else '',
                            'run_id': run_id if seq_idx == 0 else ''
                        }
                        f.write(json.dumps(jsonl_entry, ensure_ascii=False) + '\n')
                        seq_idx += 1
                
                # Generate fact table from artifact layer only
                generator = FactTableGenerator()
                output_path = temp_path.replace('.jsonl', '_facts.json')
                self.fact_table = generator.generate_fact_table(temp_path, output_path, generate_expectations=True)
                
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                
                # Update UI on main thread
                self.root.after(0, self._update_fact_table_view)
                self.root.after(0, lambda: self.status_label.config(text="Fact table generated!", foreground="green"))
                self.root.after(0, lambda: self.notebook.select(2))  # Switch to fact table tab
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to generate fact table: {str(e)}"))
                self.root.after(0, lambda: self.status_label.config(text="", foreground="gray"))
        
        thread = threading.Thread(target=generate)
        thread.daemon = True
        thread.start()
    
    def _load_fact_table_file(self):
        """Load fact table from file."""
        filepath = filedialog.askopenfilename(
            title="Select Fact Table JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.fact_table = json.load(f)
            self._update_fact_table_view()
            self.status_label.config(text=f"Loaded: {os.path.basename(filepath)}", foreground="green")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load fact table: {str(e)}")
    
    def _save_fact_table(self):
        """Save fact table to file."""
        if not self.fact_table:
            messagebox.showwarning("Warning", "No fact table to save.")
            return
        
        filepath = filedialog.asksaveasfilename(
            title="Save Fact Table",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")]
        )
        
        if not filepath:
            return
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.fact_table, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Success", f"Fact table saved to: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save: {str(e)}")
    
    def _update_fact_table_view(self):
        """Update the fact table tab view."""
        if not self.fact_table:
            return
        
        # Update summary
        summary = self.fact_table.get('summary', {})
        self.fact_summary_text.delete(1.0, tk.END)
        
        summary_text = f"""
═══════════════════════════════════════════════════════════════
                       FACT TABLE SUMMARY
═══════════════════════════════════════════════════════════════

📋 Task: {self.fact_table.get('task', 'N/A')}
🔖 Run ID: {self.fact_table.get('run_id', 'N/A')}
📅 Generated: {self.fact_table.get('generated_at', 'N/A')}

───────────────────────────────────────────────────────────────
                         FACT COUNTS
───────────────────────────────────────────────────────────────

📊 Total Facts:              {summary.get('total_facts', 0)}
   🔧 Tool Facts:            {summary.get('tool_facts_count', 0)}
   🤖 Agent Facts:           {summary.get('agent_facts_count', 0)}
   📐 Expectation Facts:     {summary.get('expectation_facts_count', 0)}

───────────────────────────────────────────────────────────────
                     EXPECTATION STATUS
───────────────────────────────────────────────────────────────

   ✅ Verified:              {summary.get('expectations_verified', 0)}
   ❌ Violated:              {summary.get('expectations_violated', 0)}

═══════════════════════════════════════════════════════════════
"""
        self.fact_summary_text.insert(tk.END, summary_text)
        
        # Update fact count
        self.fact_count_label.config(text=f"Facts: {summary.get('total_facts', 0)}")
        
        # Populate fact tree
        self._filter_facts()
    
    def _filter_facts(self, event=None):
        """Filter and display facts based on type filter."""
        if not self.fact_table:
            return
        
        # Clear tree
        for item in self.fact_tree.get_children():
            self.fact_tree.delete(item)
        
        filter_type = self.fact_type_filter.get()
        
        # Get all facts
        all_facts = self.fact_table.get('all_facts', [])
        
        for fact in all_facts:
            fact_type = fact.get('source_type', '')
            
            # Apply filter
            if filter_type != "All" and fact_type != filter_type:
                continue
            
            # Determine verification status display
            verified = fact.get('verified')
            if verified is True:
                verified_str = "✅ Yes"
            elif verified is False:
                verified_str = "❌ No"
            else:
                verified_str = "-"
            
            # Get claim (truncate if too long)
            claim = fact.get('claim', '')
            if len(claim) > 80:
                claim = claim[:80] + "..."
            
            # Color coding by type
            tag = fact_type
            
            self.fact_tree.insert("", "end", iid=str(fact['fact_id']), values=(
                fact['fact_id'],
                fact_type,
                fact.get('source', '')[:25],
                claim,
                verified_str
            ), tags=(tag,))
        
        # Configure tag colors
        self.fact_tree.tag_configure('tool', foreground='#27ae60')
        self.fact_tree.tag_configure('agent', foreground='#3498db')
        self.fact_tree.tag_configure('expectation', foreground='#9b59b6')
    
    def _on_fact_select(self, event):
        """Handle fact selection in tree."""
        selection = self.fact_tree.selection()
        if not selection:
            return
        
        fact_id = int(selection[0])
        all_facts = self.fact_table.get('all_facts', [])
        fact = next((f for f in all_facts if f['fact_id'] == fact_id), None)
        
        if fact:
            self.fact_detail_text.delete(1.0, tk.END)
            self.fact_detail_text.insert(tk.END, json.dumps(fact, indent=2, default=str))
    
    # ---------------------------------------------------------
    # HALLUCINATION ANALYSIS METHODS
    # ---------------------------------------------------------
    
    def _run_hallucination_analysis(self):
        """Run hallucination analysis on current fact table."""
        if not self.fact_table:
            # Try to generate fact table first
            if self.trace_data and FACT_TABLE_AVAILABLE:
                result = messagebox.askyesno(
                    "Generate Fact Table", 
                    "No fact table available. Generate one first?"
                )
                if result:
                    self._generate_fact_table()
                return
            else:
                messagebox.showwarning("Warning", "No fact table available. Please generate or load one first.")
                return
        
        if not HALLUCINATION_METRIC_AVAILABLE:
            messagebox.showerror("Error", "Hallucination metric module not available.")
            return
        
        self.status_label.config(text="Running hallucination analysis...", foreground="blue")
        self.root.update()
        
        def analyze():
            try:
                # Save fact table temporarily
                temp_path = "_temp_facts.json"
                with open(temp_path, 'w', encoding='utf-8') as f:
                    json.dump(self.fact_table, f)
                
                # Run analysis
                grounded_thresh = float(self.grounded_threshold_var.get())
                creative_thresh = float(self.creative_threshold_var.get())
                
                metric = HallucinationMetric(
                    groundedness_threshold=grounded_thresh,
                    creative_threshold=creative_thresh
                )
                
                self.hallucination_results = metric.analyze(temp_path)
                
                # Clean up
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                
                # Update UI
                self.root.after(0, self._update_hallucination_view)
                self.root.after(0, lambda: self.status_label.config(text="Analysis complete!", foreground="green"))
                self.root.after(0, lambda: self.notebook.select(3))  # Switch to hallucination tab
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", f"Analysis failed: {str(e)}"))
                self.root.after(0, lambda: self.status_label.config(text="", foreground="gray"))
        
        thread = threading.Thread(target=analyze)
        thread.daemon = True
        thread.start()
    
    def _load_hallucination_file(self):
        """Load hallucination analysis from file."""
        filepath = filedialog.askopenfilename(
            title="Select Hallucination Analysis JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.hallucination_results = json.load(f)
            self._update_hallucination_view()
            self.status_label.config(text=f"Loaded: {os.path.basename(filepath)}", foreground="green")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load: {str(e)}")
    
    def _save_hallucination_results(self):
        """Save hallucination results to file."""
        if not self.hallucination_results:
            messagebox.showwarning("Warning", "No analysis results to save.")
            return
        
        filepath = filedialog.asksaveasfilename(
            title="Save Hallucination Analysis",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")]
        )
        
        if not filepath:
            return
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.hallucination_results, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Success", f"Analysis saved to: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save: {str(e)}")
    
    def _update_hallucination_view(self):
        """Update the hallucination analysis tab."""
        if not self.hallucination_results:
            return
        
        results = self.hallucination_results
        summary = results.get('summary', {})
        
        # Update score cards
        groundedness = summary.get('groundedness_score', 0)
        self.halluc_cards['groundedness_score'].config(
            text=f"{groundedness:.1%}" if isinstance(groundedness, float) else str(groundedness)
        )
        
        halluc_rate = summary.get('hallucination_rate', 0)
        self.halluc_cards['hallucination_rate'].config(
            text=f"{halluc_rate:.1%}" if isinstance(halluc_rate, float) else str(halluc_rate)
        )
        
        self.halluc_cards['grounded_facts'].config(text=str(summary.get('grounded_facts', '--')))
        self.halluc_cards['hallucinations'].config(text=str(summary.get('hallucinations', '--')))
        self.halluc_cards['creative_reasoning'].config(text=str(summary.get('creative_reasoning_facts', '--')))
        self.halluc_cards['transformation_errors'].config(text=str(summary.get('incorrect_transformations', '--')))
        self.halluc_cards['downstream_propagation'].config(text=str(summary.get('downstream_propagations', '--')))
        
        # Update classification tree
        for item in self.classification_tree.get_children():
            self.classification_tree.delete(item)
        
        groundedness_details = results.get('groundedness', {}).get('fact_details', [])
        for fact_score in groundedness_details:
            status = fact_score.get('status', 'unknown')
            score = fact_score.get('groundedness_score', 0)
            
            # Get best evidence
            evidence = fact_score.get('best_evidence', {})
            evidence_claim = evidence.get('claim', '')[:40] + "..." if evidence else "N/A"
            
            # Color based on status
            if status == 'grounded':
                tag = 'grounded'
            elif status == 'creative_reasoning':
                tag = 'creative'
            elif status == 'hallucination':
                tag = 'hallucination'
            elif status == 'causality_violation':
                tag = 'causality'
            else:
                tag = 'unknown'
            
            claim = fact_score.get('claim', '')
            if len(claim) > 60:
                claim = claim[:60] + "..."
            
            self.classification_tree.insert("", "end", iid=str(fact_score['fact_id']), values=(
                fact_score['fact_id'],
                claim,
                status,
                f"{score:.2f}",
                evidence_claim
            ), tags=(tag,))
        
        # Configure tag colors
        self.classification_tree.tag_configure('grounded', foreground='#27ae60')
        self.classification_tree.tag_configure('creative', foreground='#f39c12')
        self.classification_tree.tag_configure('hallucination', foreground='#e74c3c')
        self.classification_tree.tag_configure('causality', foreground='#9b59b6')
        
        # Update detailed analysis text
        self._generate_hallucination_report()
    
    def _generate_hallucination_report(self):
        """Generate detailed hallucination analysis report."""
        if not self.hallucination_results:
            return
        
        results = self.hallucination_results
        summary = results.get('summary', {})
        thresholds = results.get('thresholds', {})
        
        self.halluc_analysis_text.delete(1.0, tk.END)
        
        report = f"""
═══════════════════════════════════════════════════════════════════════════════
                    HALLUCINATION ANALYSIS REPORT
═══════════════════════════════════════════════════════════════════════════════

📋 TASK: {results.get('task', 'N/A')}
🔖 RUN ID: {results.get('run_id', 'N/A')}
📅 Analyzed: {results.get('analyzed_at', 'N/A')}

───────────────────────────────────────────────────────────────────────────────
                           THRESHOLDS USED
───────────────────────────────────────────────────────────────────────────────

   Groundedness Threshold:    {thresholds.get('groundedness_threshold', 0.85):.2f}
   Creative Threshold:        {thresholds.get('creative_threshold', 0.65):.2f}
   Similarity Threshold:      {thresholds.get('similarity_threshold', 0.85):.2f}

───────────────────────────────────────────────────────────────────────────────
                          GROUNDEDNESS METRICS
───────────────────────────────────────────────────────────────────────────────

🎯 Overall Groundedness Score:  {summary.get('groundedness_score', 0):.2%}

   ✅ Grounded Facts:           {summary.get('grounded_facts', 0):3d}  ({summary.get('grounded_rate', 0):.1%})
   🔶 Creative Reasoning:       {summary.get('creative_reasoning_facts', 0):3d}  ({summary.get('creative_reasoning_rate', 0):.1%})
   ❌ Hallucinations:           {summary.get('hallucinations', 0):3d}  ({summary.get('hallucination_rate', 0):.1%})
   ⚠️  Causality Violations:    {summary.get('causality_violations', 0):3d}

───────────────────────────────────────────────────────────────────────────────
                      EXPECTATION-AWARE CLASSIFICATION
───────────────────────────────────────────────────────────────────────────────
"""
        
        if summary.get('expectation_facts', 0) > 0:
            report += f"""
📐 Expectation Facts:           {summary.get('expectation_facts', 0)}
   ✅ Verified:                 {summary.get('expectations_verified', 0)}
   ❌ Violated:                 {summary.get('expectations_violated', 0)}

📊 Classification Results:
   ⚠️  Incorrect Transformations: {summary.get('incorrect_transformations', 0)}
   ➡️  Downstream Propagations:   {summary.get('downstream_propagations', 0)}
   ❌ True Hallucinations:        {summary.get('true_hallucinations', 0)}
   ✅ Correct Agent Facts:        {summary.get('correct_agent_facts', 0)}

🎯 Adjusted Hallucination Rate:  {summary.get('adjusted_hallucination_rate', 0):.2%}
   (Excludes downstream propagations from hallucination count)
"""
        else:
            report += "\n   No expectation facts available for enhanced classification.\n"
        
        report += f"""
───────────────────────────────────────────────────────────────────────────────
                         SYNTHESIS EFFICIENCY
───────────────────────────────────────────────────────────────────────────────

📈 Synthesis Ratio:    {summary.get('synthesis_ratio', 0):.2f}
   Interpretation:     {summary.get('synthesis_interpretation', 'N/A').replace('_', ' ').title()}

───────────────────────────────────────────────────────────────────────────────
                           TASK DRIFT
───────────────────────────────────────────────────────────────────────────────

🧭 Drift Detected:     {'Yes ⚠' if summary.get('drift_detected') else 'No ✓'}
   Avg Task Relevance: {summary.get('avg_task_relevance', 0):.2%}
   Drift Trend:        {summary.get('drift_trend_interpretation', 'N/A').replace('_', ' ').title()}

───────────────────────────────────────────────────────────────────────────────
                         HALLUCINATED FACTS
───────────────────────────────────────────────────────────────────────────────
"""
        
        # List hallucinations
        hallucinations = results.get('hallucinations', [])
        if hallucinations:
            for h in hallucinations[:10]:  # Show first 10
                report += f"\n   [#{h['fact_id']}] Score: {h.get('groundedness_score', 0):.2f}"
                report += f"\n         {h.get('claim', '')[:70]}..."
                evidence = h.get('best_evidence', {})
                if evidence and evidence.get('claim'):
                    report += f"\n         Closest: {evidence.get('claim', '')[:50]}...\n"
        else:
            report += "\n   ✅ No hallucinations detected!\n"
        
        # List transformation errors
        transformation_errors = results.get('incorrect_transformations', [])
        if transformation_errors:
            report += """
───────────────────────────────────────────────────────────────────────────────
                      TRANSFORMATION ERRORS
───────────────────────────────────────────────────────────────────────────────
"""
            for te in transformation_errors[:5]:
                report += f"\n   Constraint: {te.get('constraint', 'N/A')}"
                for impl in te.get('implicated_facts', [])[:2]:
                    report += f"\n      → Fact #{impl.get('fact_id', 'N/A')}: {impl.get('claim', '')[:50]}..."
        
        report += """
═══════════════════════════════════════════════════════════════════════════════
"""
        
        self.halluc_analysis_text.insert(tk.END, report)
    
    def _on_classification_select(self, event):
        """Handle classification selection."""
        selection = self.classification_tree.selection()
        if not selection or not self.hallucination_results:
            return
        
        fact_id = int(selection[0])
        groundedness_details = self.hallucination_results.get('groundedness', {}).get('fact_details', [])
        fact_detail = next((f for f in groundedness_details if f['fact_id'] == fact_id), None)
        
        if fact_detail:
            # Show in a popup or update detail panel
            detail_window = tk.Toplevel(self.root)
            detail_window.title(f"Fact #{fact_id} Details")
            detail_window.geometry("600x400")
            
            text = scrolledtext.ScrolledText(detail_window, wrap=tk.WORD, font=("Consolas", 10))
            text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            text.insert(tk.END, json.dumps(fact_detail, indent=2, default=str))


def main():
    root = tk.Tk()
    app = TraceViewerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
