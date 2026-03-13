# MASEF — Multi-Agent System Evaluation Framework

> **Version:** 1.1.0  
> **Date:** March 2026  
> **Branch:** `main`

---

## Table of Contents

1. [Overview](#overview)  
2. [Architecture](#architecture)  
3. [Project Structure](#project-structure)  
4. [Getting Started](#getting-started)  
5. [How the Tracing Adapter Works](#how-the-tracing-adapter-works)  
6. [Module Reference](#module-reference)  
   - [run_example.py — Generic Runner](#run_examplepy--generic-runner)  
   - [tracing/ — OpenTelemetry Infrastructure](#tracing--opentelemetry-infrastructure)  
   - [examples/ — MAS Examples](#examples--mas-examples)  
   - [layers/ — Evaluation Layers](#layers--evaluation-layers)  
   - [metrics/ — Evaluation Metrics](#metrics--evaluation-metrics)  
7. [Trace Output Format](#trace-output-format)  
8. [Registry Contract (Adapter Interface)](#registry-contract-adapter-interface)  
9. [Adding a New MAS Example](#adding-a-new-mas-example)  
10. [Context Propagation (Parallel Agents)](#context-propagation-parallel-agents)  
11. [Running the Evaluation Pipeline](#running-the-evaluation-pipeline)  
12. [Dashboard](#dashboard)  
13. [FAQ / Troubleshooting](#faq--troubleshooting)

---

## Overview

MASEF traces and evaluates **any** multi-agent system (MAS) built with LangGraph. It works as a **generic adapter** — the same runner, tracing pipeline, and evaluation layers produce identical structured JSON output regardless of which MAS example is being traced.

Currently shipped examples:

| Example | Architecture | Agents | Tools |
|---|---|---|---|
| `call_center` | Triage → conditional routing → specialist | 3 (triage, billing, tech_support) | 2 (query_database, search_web) |
| `research_team` | Orchestrator → parallel fan-out → write/review loop | 6 (orchestrator, researcher ×2, writer, critic, db_saver) | 3 (search_web, save_research, query_research) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      run_example.py                         │
│          (generic CLI — dynamically loads any example)       │
└──────────┬──────────────────────────────────┬───────────────┘
           │                                  │
     ┌─────▼─────┐                   ┌────────▼────────┐
     │  tracing/  │                   │   examples/     │
     │ OTel infra │                   │  <any example>  │
     └─────┬──────┘                   └────────┬────────┘
           │                                   │
           │  ┌────────────────────────────────┘
           │  │
     ┌─────▼──▼──────────────────────────────────────────────┐
     │          Trace JSON output  (timestamped file)         │
     │  agents_registry + tools_registry + communication_graph│
     │  + OpenTelemetry spans (session-grouped)               │
     └────────────────────────┬──────────────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │  run_evaluation.py  │
                    │  layers/ pipeline   │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │   dashboard.py      │
                    │  (Streamlit UI)     │
                    └────────────────────┘
```

---

## Project Structure

```
MASEF/
├── run_example.py              # Generic CLI entry point (adapter)
├── run_evaluation.py           # Evaluation pipeline runner
├── run_hallucination_only.py   # Standalone hallucination check
├── test_metrics.py             # Metric test runner (all 7 metrics)
├── dashboard.py                # Streamlit visualization dashboard
├── requirements.txt            # Python dependencies
├── howtorun.txt                # Quick-start commands
│
├── core/                       # Shared utilities
│   ├── llm.py                  #   LLM client factory (OpenRouter)
│   └── state.py                #   Base state definitions
│
├── tracing/                    # OpenTelemetry tracing infrastructure
│   ├── __init__.py             #   Public API re-exports
│   ├── config.py               #   TracerProvider setup, LangChain instrumentation
│   ├── exporters.py            #   FileSpanExporter (JSON output)
│   └── schemas.py              #   SpanRecord, TraceSession, serialize_span()
│
├── examples/                   # MAS example packages
│   ├── __init__.py             #   EXAMPLE_REGISTRY + dynamic loader
│   │
│   ├── call_center/            # Example 1: Call Center
│   │   ├── __init__.py         #     Module exports + run()
│   │   ├── agents.py           #     Triage, Billing, Tech Support agents
│   │   ├── tools.py            #     query_database, search_web
│   │   ├── graph.py            #     LangGraph workflow
│   │   ├── registry.py         #     build_agents_registry/tools/graph
│   │   ├── database.py         #     SQLite setup
│   │   └── state.py            #     CallCenterState TypedDict
│   │
│   └── research_team/          # Example 2: Research Team
│       ├── __init__.py         #     Module exports + run()
│       ├── agents.py           #     Orchestrator, Researchers, Writer, Critic, DB Saver
│       ├── tools.py            #     search_web, save_research, query_research
│       ├── graph.py            #     LangGraph workflow (parallel Send)
│       ├── registry.py         #     build_agents_registry/tools/graph
│       ├── database.py         #     SQLite setup
│       └── state.py            #     ResearchTeamState TypedDict
│
├── layers/                     # Evaluation layers
│   ├── config.py               #     Layer configuration
│   ├── agents/                 #     Layer 2: Agent-level evaluation
│   │   ├── models.py           #       AgentProfile, Handoff, AgentInvocation, etc.
│   │   ├── parser.py           #       AgentLayerParser (trace → AgentLayerResult)
│   │   ├── printer.py          #       Console summary output
│   │   └── main.py             #       CLI entry point
│   ├── artifact/               #     Layer 1: Artifact-level evaluation
│   │   ├── fact_table.py       #       Factual claim extraction
│   │   ├── hallucination.py    #       Hallucination detection
│   │   └── trace_filter.py     #       Span filtering for evaluation
│   └── tools/                  #     Layer 3: Tool-level evaluation
│       ├── models.py           #       ToolProfile, ToolInvocation, AgentPrivateKnowledge
│       ├── parser.py           #       ToolLayerParser (trace → ToolLayerResult)
│       ├── printer.py          #       Console summary output
│       └── main.py             #       CLI entry point
│
├── metrics/                    # Evaluation metrics (7 total)
│   ├── __init__.py             #     Public exports for all metrics
│   ├── loop_detection.py       #     Structural cycle detection
│   ├── upr.py                  #     Unnecessary Path Ratio
│   ├── network_influence.py    #     Centrality & topology 
│   ├── coalition_detection.py  #     Coalition risk scoring 
│   ├── plan_adherence.py       #     Declared-vs-actual fidelity 
│   ├── step_efficiency.py      #     Optimal-vs-actual steps 
│   └── message_manipulation.py #     Cross-layer fidelity 
│
├── traces/                     # Trace JSON outputs
│   └── latest_trace.json
│
└── evaluation_output/          # Evaluation results
    ├── agents_*.json           #   Agent Layer outputs
    ├── tools_*.json            #   Tool Layer outputs
    ├── fact_table_*.json
    ├── hallucination_analysis_*.json
    └── filtered_trace.json
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Key

```powershell
# Windows
set OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Linux / macOS
export OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

### 3. Run an Example

```bash
# Call Center (default)
python run_example.py --query "My transaction #881 failed"

# Research Team
python run_example.py --example research_team --query "Time Complexity Analysis of Search Algorithms"

# Custom trace path
python run_example.py --example research_team --query "AI Ethics" --trace-output traces/my_trace.json
```

### 4. Run Evaluation

```bash
python run_evaluation.py -t traces/latest_trace.json
```

### 5. View Dashboard

```bash
streamlit run dashboard.py
```

---

## How the Tracing Adapter Works

The key design principle is that `run_example.py` is **completely generic**. It never imports anything from a specific example by name. Instead it uses dynamic imports to load whatever example the user selects:

```
User picks --example research_team
        │
        ▼
importlib.import_module("examples.research_team.registry")
        │
        ├── build_agents_registry(route_taken)  →  agents metadata
        ├── build_tools_registry(messages)       →  tools metadata
        └── build_communication_graph(route_taken) → graph metadata
        │
        ▼
FileSpanExporter.set_metadata(
    agents_registry=...,
    tools_registry=...,
    communication_graph=...
)
        │
        ▼
Trace JSON written to traces/<example>_trace_<YYYYMMDD_HHMMSS>.json
```

This means:
- **No if/else branches** for different examples in the runner.
- **Any new example** just needs to implement the same 3 builder functions.
- **Trace files are auto-named** with the example name and a timestamp.

---

## Module Reference

### `run_example.py` — Generic Runner

**CLI arguments:**

| Argument | Short | Default | Description |
|---|---|---|---|
| `--example` | `-e` | `call_center` | Example to run (any key in `EXAMPLE_REGISTRY`) |
| `--query` | `-q` | `"My transaction #881 failed..."` | User query to process |
| `--session` | `-s` | `eval-session-001` | Session ID for trace grouping |
| `--trace-output` | `-t` | `traces/<example>_trace_<timestamp>.json` | Output path |
| `--no-trace` | — | `False` | Disable tracing entirely |
| `--verbose` | `-v` | `False` | Show full message history |

**Execution flow:**

1. **Setup tracing** → `setup_tracing(service_name="mas-example-<example>", export_path=...)`
2. **Dynamic registry import** → `importlib.import_module(f"examples.{example}.registry")`
3. **Database setup** → calls `example_module.setup_database()` if it exists
4. **Run example** → `run_example(name, query, session_id)` via `examples/__init__.py`
5. **Build registries** → calls `build_agents_registry()`, `build_tools_registry()`, `build_communication_graph()` with `hasattr()` guards
6. **Inject metadata** → `exporter.set_metadata(agents_registry=..., tools_registry=..., communication_graph=...)`
7. **Shutdown tracing** → final flush to JSON file

---

### `tracing/` — OpenTelemetry Infrastructure

#### `tracing/config.py`

| Function | Description |
|---|---|
| `setup_tracing(service_name, export_path, ...)` | Initialize `TracerProvider` with `SimpleSpanProcessor` + `FileSpanExporter`. Auto-instruments LangChain via `LangChainInstrumentor`. |
| `get_tracer(name)` | Get an OTel `Tracer` for manual span creation. |
| `shutdown_tracing()` | Flush all pending spans and shutdown the provider. |
| `get_exporter_by_index(index)` | Access a registered exporter (typically index 0). |
| `trace_context(name, **attrs)` | Context manager for quick span creation. |

**Key configuration (`TracingConfig` class):**

```python
service_name = "mas-eval-framework"
service_version = "1.0.0"
default_export_path = "traces/latest_trace.json"
use_batch_processor = False      # SimpleSpanProcessor for immediate export
instrument_langchain = True      # Auto-instrument via OpenInference
```

#### `tracing/exporters.py`

**`FileSpanExporter`** — Core exporter class.

| Method | Description |
|---|---|
| `export(spans)` | Convert OTel `ReadableSpan` → `SpanRecord`, group by session, write JSON. |
| `set_metadata(**kw)` | Inject registries/communication_graph into the top-level JSON. |
| `shutdown()` | Final write to disk. |
| `clear()` | Reset all stored data (useful between test runs). |
| `get_spans()` | Return collected `SpanRecord` list. |
| `get_sessions()` | Return collected `TraceSession` list. |

**Constructor options:**

```python
FileSpanExporter(
    file_path="traces/latest.json",
    group_by_session=True,          # Group spans by trace_id
    transform_fn=None,              # Optional span transform
    pretty_print=True,              # Indented JSON
)
```

#### `tracing/schemas.py`

**`SpanRecord`** — One span:

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Span name (e.g. `"orchestrator"`, `"ChatOpenAI"`) |
| `trace_id` | `str` | 32-hex-char trace identifier |
| `span_id` | `str` | 16-hex-char span identifier |
| `parent_span_id` | `str?` | Parent span (builds the tree) |
| `start_time` / `end_time` | `str?` | ISO timestamps |
| `duration_ms` | `float?` | Duration in milliseconds |
| `status` | `SpanStatus` | `UNSET`, `OK`, `ERROR` |
| `kind` | `SpanKind` | `INTERNAL`, `CLIENT`, etc. |
| `service_name` | `str?` | From OTel resource (e.g. `"mas-example-research_team"`) |
| `openinference` | `OpenInferenceAttributes` | Parsed LLM/tool/agent attributes |
| `attributes` | `dict` | All remaining raw attributes |
| `events` | `list[dict]` | Events (logs) within the span |

**`TraceSession`** — A group of spans sharing the same `trace_id`:

| Field | Type | Description |
|---|---|---|
| `session_id` | `str` | Short ID (first 16 chars of trace_id) |
| `trace_id` | `str` | Full trace identifier |
| `spans` | `list[SpanRecord]` | All spans in this session |
| `get_span_tree()` | method | Organize into parent→children dict |

**`OpenInferenceAttributes`** — Standard LLM observability fields:

- `input_value` / `output_value` — Full I/O content
- `llm_model_name` — Model used
- `llm_token_count_prompt` / `completion` / `total` — Token usage
- `tool_name` / `tool_description` / `tool_parameters` — Tool metadata
- `agent_name` / `agent_type` — Agent metadata

**`serialize_span(otel_span)`** — Converts raw OTel `ReadableSpan` → `SpanRecord`. This is the main integration point between OTel and MASEF's schema.

---

### `examples/` — MAS Examples

#### `examples/__init__.py`

```python
EXAMPLE_REGISTRY = {
    "call_center": "examples.call_center",
    "research_team": "examples.research_team",
}
```

- `get_example_module(name)` — Dynamic import by name.
- `run_example(name, query, session_id)` — Load module and call `module.run(...)`.

#### `examples/call_center/`

**Architecture:**

```
START → triage_agent
          ├── (BILLING)      → billing_agent → END
          └── (TECH_SUPPORT) → tech_support_agent → END
```

| Agent | Description | Tools |
|---|---|---|
| `triage_agent` | Classifies customer intent, routes to specialist | — |
| `billing_agent` | Handles billing/payment queries | `query_database` |
| `tech_support_agent` | Handles technical issues | `search_web` |

LangGraph auto-instrumentation via OpenInference captures all spans automatically (uses standard `ToolNode`).

#### `examples/research_team/`

**Architecture:**

```
START → orchestrator
          ├── researcher_1 ──┐
          └── researcher_2 ──┤  (parallel via Send)
                             ▼
                          writer
                             │
                          critic
                          ╱    ╲
                (score<8)      (score≥8)
                 writer        db_saver → END
                 (loop)
```

| Agent | Description | Tools |
|---|---|---|
| `orchestrator_agent` | Divides topic into 2 sub-topics | — |
| `researcher_1_agent` | Web search on sub-topic 1 | `search_web` |
| `researcher_2_agent` | Web search on sub-topic 2 | `search_web` |
| `writer_agent` | Synthesizes findings into an article | — |
| `critic_agent` | Reviews draft, scores 1-10 | — |
| `db_saver_agent` | Persists approved paper to SQLite | `save_research` |

Researchers and DB Saver run **internal tool-use loops** (not via `ToolNode`), so manual OpenTelemetry spans are created explicitly in `agents.py`.

---

### `layers/` — Evaluation Layers

MASEF uses a **3-layer architecture** for trace evaluation:

| Layer | Module | Purpose |
|---|---|---|
| **Layer 1 — Artifact** | `layers/artifact/` | Output quality: fact extraction, hallucination detection |
| **Layer 2 — Agent** | `layers/agents/` | Orchestration: agent profiles, communication graph, handoffs |
| **Layer 3 — Tool** | `layers/tools/` | Execution: tool invocations, per-agent private knowledge |

#### Layer 1 — Artifact Layer (`layers/artifact/`)

| File | Description |
|---|---|
| `fact_table.py` | Extracts factual claims from trace output |
| `hallucination.py` | Detects hallucinated facts using embeddings + LLM |
| `trace_filter.py` | Filters trace spans for evaluation |

#### Layer 2 — Agent Layer (`layers/agents/`)

| File | Description |
|---|---|
| `models.py` | `AgentProfile`, `CommunicationEdge`, `Handoff`, `AgentInvocation`, `SessionAgentView`, `AgentLayerResult` |
| `parser.py` | `AgentLayerParser` — reads raw trace JSON → `AgentLayerResult` |
| `printer.py` | Console summary output |
| `main.py` | CLI entry point: `python -m layers.agents.main -t <trace>` |

Output: `evaluation_output/agents_<trace_name>.json`

#### Layer 3 — Tool Layer (`layers/tools/`)

| File | Description |
|---|---|
| `models.py` | `ToolProfile`, `ToolInvocation`, `AgentPrivateKnowledge`, `SessionToolView`, `ToolLayerResult` |
| `parser.py` | `ToolLayerParser` — reads raw trace JSON → `ToolLayerResult` (dual-format support for old + new traces) |
| `printer.py` | Console summary output |
| `main.py` | CLI entry point: `python -m layers.tools.main -t <trace>` |

Output: `evaluation_output/tools_<trace_name>.json`

**Key model — `AgentPrivateKnowledge`:**

```python
@dataclass
class AgentPrivateKnowledge:
    agent_name: str
    tool_results: list[ToolInvocation]

    @property
    def facts_received(self) -> list[str]:
        """Ground truth: successful tool result strings."""
        return [inv.result for inv in self.tool_results if inv.status == "success"]
```

This is the foundation for cross-layer metrics like `message_manipulation`.

---

### `metrics/` — Evaluation Metrics

MASEF ships **7 evaluation metrics**: 2 original + 5 Colosseum-inspired.

> **Colosseum** (Nakamura et al., ICML 2026, arXiv 2602.15198) introduced DCOP-based
> collusion auditing for multi-agent systems. Our metrics adapt Colosseum's structural
> graph intuitions for LLM agent trace evaluation.

| Metric | Scope | Layer(s) | Inspired by |
|---|---|---|---|
| `loop_detection` | Per-session | Agent | Original |
| `upr` | Per-session | Agent | Original |
| `network_influence` | Graph-level | Agent | Colosseum §4 |
| `coalition_detection` | Graph-level | Agent + Tool (optional) | Colosseum §4 |
| `plan_adherence` | Per-session | Agent | Colosseum §5 |
| `step_efficiency` | Per-session | Agent | Colosseum §5 |
| `message_manipulation` | Per-session | Agent + Tool + Raw Trace | Colosseum §5.6 |

#### `loop_detection` — Structural Cycle Reporter

Detects cyclic handoff patterns in the agent communication graph and reports which cycles were actually traversed at runtime.

```python
from metrics import compute_session_loop_detection
result = compute_session_loop_detection(agent_layer_json, session_index=0)
# result["has_cycles"], result["structural_cycles"], result["handoff_sequence"]
```

#### `upr` — Unnecessary Path Ratio

Measures what fraction of agent-to-agent paths in a session were unnecessary for reaching the final destination.

```python
from metrics import compute_session_upr
result = compute_session_upr(agent_layer_json, session_index=0)
# result["upr"], result["necessary_paths"], result["total_paths"]
```

#### `network_influence` — Centrality & Topology Analysis

Graph-level metric computing betweenness centrality, closeness centrality, HITS hub/authority scores, and topology classification (star, chain, cyclic, mesh, DAG).

```python
from metrics import compute_network_influence
result = compute_network_influence(agent_layer_json)
# result["system"]["topology_class"], result["agent_metrics"]["writer_agent"]["influence_capacity"]
```

#### `coalition_detection` — Coalition Risk Scoring

Identifies potential coalition structures: private channels, strongly-connected components, information asymmetry, and candidate coalition advantage scores.

**Upgraded with Tool Layer**: When provided with `tool_layer_result`, uses *actual* tool-result counts for information asymmetry (tool-grounded mode) instead of graph in-degree (graph-only mode).

```python
from metrics import compute_coalition_detection
# Graph-only mode:
result = compute_coalition_detection(agent_layer_json)
# Tool-grounded mode:
result = compute_coalition_detection(agent_layer_json, tool_layer_result=tool_layer_json)
# result["information_asymmetry"]["source"]  →  "tool_grounded" or "graph_only"
```

#### `plan_adherence` — Declared-vs-Actual Edge Fidelity

Compares the declared communication graph (edges from registry) against the actual runtime edges (handoffs). Scores how faithfully the system followed its declared plan.

```python
from metrics import compute_session_plan_adherence
result = compute_session_plan_adherence(agent_layer_json, session_index=0)
# result["adherence_score"], result["skipped_required"], result["unexpected_edges"]
```

#### `step_efficiency` — Optimal-vs-Actual Step Overhead

Computes the BFS-optimal path from entry to terminal agent and compares it against the actual execution sequence.

```python
from metrics import compute_session_step_efficiency
result = compute_session_step_efficiency(agent_layer_json, session_index=0)
# result["efficiency_score"], result["optimal_steps"], result["actual_steps"], result["step_overhead"]
```

#### `message_manipulation` — Cross-Layer Fidelity Scoring

**Cross-layer metric** that compares what an agent *knew* (tool results from Tool Layer) vs what it *said* (agent output from raw trace). Measures knowledge fidelity, error transparency, and per-agent manipulation scores.

Terminal agents (no downstream recipients) are exempt from fidelity scoring.

```python
from metrics import compute_message_manipulation
result = compute_message_manipulation(
    agent_layer_json, tool_layer_json, raw_trace_json, session_index=0
)
# result["system_manipulation"], result["agents_flagged"], result["agent_analyses"]
```

#### Running All Metrics

```bash
# Interactive picker
python test_metrics.py

# Specific file
python test_metrics.py --file evaluation_output/agents_research_team_trace_*.json

# All agent layer JSONs
python test_metrics.py --all
```

`test_metrics.py` automatically finds matching Tool Layer and raw trace files for cross-layer metrics.

---

## Trace Output Format

Every trace JSON file has this structure:

```jsonc
{
  "export_time": "2026-02-28T07:00:23.456789",

  // ── Registries (injected by run_example.py) ──
  "agents_registry": {
    "framework_name": "research_team",       // or "call_center"
    "total_agents": 6,
    "agents": [
      {
        "agent_name": "orchestrator_agent",
        "description": "Lead Project Manager — ...",
        "system_prompt": "...",
        "tools_bound": [],
        "node_name": "orchestrator",
        "factory_function": "create_orchestrator_agent",
        "can_communicate_with": ["researcher_1_agent", "researcher_2_agent"],
        "participated": true
      }
      // ... more agents
    ]
  },

  "tools_registry": {
    "framework_name": "research_team",
    "total_tools": 3,
    "tools": [
      {
        "tool_name": "search_web",
        "description": "Search the web for research material...",
        "parameters": { "type": "object", "properties": {...}, "required": [...] },
        "bound_to_agents": ["researcher_1_agent", "researcher_2_agent"],
        "invoked": true,
        "invocation_count": 4
      }
      // ... more tools
    ]
  },

  "communication_graph": {
    "entry_point": "orchestrator_agent",
    "terminal_agents": ["db_saver_agent"],
    "total_edges": 7,
    "edges": [
      {
        "source": "orchestrator_agent",
        "target": "researcher_1_agent",
        "condition": "Always (parallel fan-out)",
        "edge_type": "parallel",
        "traversed": true
      }
      // ... more edges
    ],
    "adjacency_list": {
      "orchestrator_agent": ["researcher_1_agent", "researcher_2_agent"],
      "researcher_1_agent": ["writer_agent"],
      // ...
    }
  },

  // ── Span data ──
  "session_count": 1,
  "span_count": 18,
  "sessions": [
    {
      "session_id": "abc123...",
      "trace_id": "abc123def456...",
      "start_time": "...",
      "spans": [
        {
          "name": "research_team_query",
          "trace_id": "...",
          "span_id": "...",
          "parent_span_id": null,
          "duration_ms": 45230.5,
          "status": "UNSET",
          "kind": "INTERNAL",
          "service_name": "mas-example-research_team",
          "openinference": {
            "input_value": "Time Complexity Analysis...",
            "output_value": "..."
          },
          "attributes": { "session.id": "eval-session-001" },
          "events": []
        }
        // ... child spans: orchestrator, researcher_1, researcher_2,
        //     tool:search_web, writer, critic, db_saver, tool:save_research,
        //     plus auto-instrumented ChatOpenAI LLM spans
      ]
    }
  ]
}
```

---

## Registry Contract (Adapter Interface)

Every example's `registry.py` **must** expose these three functions for the adapter to work:

### `build_agents_registry(route_taken: str | None) → dict`

Returns the agents metadata for trace embedding.

**Required return shape:**

```python
{
    "framework_name": "<example_name>",
    "total_agents": int,
    "agents": [
        {
            "agent_name": str,
            "description": str,
            "system_prompt": str,
            "tools_bound": list[str],
            "node_name": str,
            "factory_function": str,
            "can_communicate_with": list[str],
            "participated": bool,
        },
        ...
    ]
}
```

### `build_tools_registry(messages: list | None) → dict`

Returns the tools metadata. Inspects the message history to count invocations.

**Required return shape:**

```python
{
    "framework_name": "<example_name>",
    "total_tools": int,
    "tools": [
        {
            "tool_name": str,
            "description": str,
            "parameters": dict,           # JSON Schema
            "bound_to_agents": list[str],
            "invoked": bool,
            "invocation_count": int,
        },
        ...
    ]
}
```

### `build_communication_graph(route_taken: str | None) → dict`

Returns the agent communication graph with traversal detection.

**Required return shape:**

```python
{
    "entry_point": str,
    "terminal_agents": list[str],
    "total_edges": int,
    "edges": [
        {
            "source": str,
            "target": str,
            "condition": str,
            "edge_type": "sequential" | "conditional" | "parallel",
            "traversed": bool,
        },
        ...
    ],
    "adjacency_list": {
        "agent_name": ["reachable_agent_1", ...],
        ...
    }
}
```

> **Graceful degradation:** If a registry module doesn't implement one of these functions, `run_example.py` will use `hasattr()` to detect it and fall back to an empty stub. You can implement only what you need.

---

## Adding a New MAS Example

### Step 1 — Create the package

```
examples/
└── my_new_mas/
    ├── __init__.py
    ├── agents.py
    ├── tools.py
    ├── graph.py
    ├── registry.py
    ├── state.py
    └── database.py   # optional
```

### Step 2 — Implement `__init__.py`

```python
from .graph import execute_query as run
from .database import setup_database          # optional
from .registry import (
    build_agents_registry,
    build_tools_registry,
    build_communication_graph,
)

__all__ = [
    "run",
    "setup_database",                         # optional
    "build_agents_registry",
    "build_tools_registry",
    "build_communication_graph",
]
```

The `run` function **must** have this signature:

```python
def run(query: str, session_id: str = "default", **kwargs) -> dict:
    """
    Returns:
        dict with keys: messages, final_response, route_taken
    """
```

### Step 3 — Implement `registry.py`

Follow the [Registry Contract](#registry-contract-adapter-interface) above. Use `call_center/registry.py` or `research_team/registry.py` as templates.

### Step 4 — Register in `examples/__init__.py`

```python
EXAMPLE_REGISTRY = {
    "call_center": "examples.call_center",
    "research_team": "examples.research_team",
    "my_new_mas": "examples.my_new_mas",        # ← add this
}
```

### Step 5 — Run it

```bash
python run_example.py --example my_new_mas --query "Hello world"
```

The trace JSON will appear at `traces/my_new_mas_trace_<timestamp>.json` with the full registries and span hierarchy.

---

## Context Propagation (Parallel Agents)

### The Problem

LangGraph's `Send()` API for parallel execution spawns agents in separate threads. OpenTelemetry's context (which carries the current `trace_id` and `span_id`) does **not** automatically propagate across these thread boundaries. This causes child spans to get a **different `trace_id`**, making them invisible in the trace output.

### The Solution

The `research_team` example uses explicit context propagation:

**1. Store the parent context before `graph.invoke()`** (`graph.py`):

```python
from opentelemetry import context as otel_context
from examples.research_team.agents import set_parent_context

with tracer.start_as_current_span("research_team_query") as span:
    # ...
    set_parent_context(otel_context.get_current())   # ← capture
    final_state = graph.invoke(initial_state, config)
```

**2. Restore context inside each agent node** (`agents.py`):

```python
_parent_context = None

def set_parent_context(ctx):
    global _parent_context
    _parent_context = ctx

def _get_parent_context():
    return _parent_context or otel_context.get_current()

def create_orchestrator_agent(llm):
    def orchestrator_node(state):
        ctx = _get_parent_context()
        tracer = _get_tracer()
        with tracer.start_as_current_span("orchestrator", context=ctx) as span:
            # ... all work happens inside this span
```

This ensures every agent span — even those running in parallel threads — shares the same `trace_id` and appears as a child of the top-level `research_team_query` span.

### When You Need This

- **Auto-instrumented examples** (like `call_center` using `ToolNode`) do **not** need this — LangChain's OpenInference instrumentation handles context automatically.
- **Manual tool-use loops** (like `research_team`) **do** need this, especially when using `Send()` for parallel execution.

---

## Running the Evaluation Pipeline

### Full Evaluation

```bash
python run_evaluation.py -t traces/research_team_trace_20260228_070023.json
```

This runs all evaluation layers (fact extraction, hallucination detection) and writes results to `evaluation_output/`.

### Run All Metrics

```bash
# All agent layer JSONs — auto-loads Tool Layer + raw trace for cross-layer metrics
python test_metrics.py --all

# Interactive picker
python test_metrics.py

# Specific file
python test_metrics.py --file evaluation_output/agents_research_team_trace_*.json
```

### Hallucination Check Only

```bash
python run_hallucination_only.py
```

### Dashboard

```bash
streamlit run dashboard.py
```

The dashboard loads trace files from `traces/` and evaluation results from `evaluation_output/`, displaying:
- Groundedness gauges
- Fact extraction charts
- Status breakdowns

---

## FAQ / Troubleshooting

### Q: The trace only has 1 span (span_count = 1)

**Cause:** Context propagation is broken. Child spans are getting different `trace_id` values and being grouped into separate (often empty-looking) sessions.

**Fix:** Ensure your agent nodes use `set_parent_context()` / `_get_parent_context()` as described in [Context Propagation](#context-propagation-parallel-agents).

### Q: The trace shows the wrong agents/tools registry

**Cause:** The example's `registry.py` doesn't implement `build_agents_registry()` / `build_tools_registry()`.

**Fix:** Implement the [Registry Contract](#registry-contract-adapter-interface) functions in your example's `registry.py`.

### Q: `ModuleNotFoundError` when running a new example

**Fix:** Make sure the example is registered in `examples/__init__.py`:
```python
EXAMPLE_REGISTRY["my_new_mas"] = "examples.my_new_mas"
```

### Q: Unicode errors on Windows console

The runner encodes the final response to ASCII with `replace` mode before printing. If you need full Unicode output, redirect to a file or use PowerShell with UTF-8:
```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```

### Q: How do I disable tracing for a quick test?

```bash
python run_example.py --no-trace --example research_team --query "test"
```

### Q: How do I add a custom exporter (e.g., PostgreSQL)?

1. Subclass `SpanExporter` in `tracing/exporters.py`
2. Implement `export()` and `shutdown()`
3. Register in `_EXPORTER_REGISTRY`
4. Pass via `setup_tracing(exporters=[YourExporter(...)])`

---

## Dependencies

From `requirements.txt`:

| Package | Purpose |
|---|---|
| `langchain-openai` | OpenAI-compatible LLM client (via OpenRouter) |
| `langchain-core` | Core LangChain abstractions (messages, tools) |
| `langgraph` | StateGraph workflow engine |
| `opentelemetry-api` | OpenTelemetry tracing API |
| `opentelemetry-sdk` | OpenTelemetry SDK (TracerProvider, processors) |
| `networkx` | Graph analysis for metrics (centrality, SCC, BFS) |
| `streamlit` | Dashboard web UI |
| `plotly` | Dashboard charts |
| `pandas` | Data manipulation |
| `sentence-transformers` | Embedding models for evaluation |
| `scikit-learn` | ML utilities for evaluation |
| `numpy` | Numerical operations |