# MASEF — Multi-Agent System Evaluation Framework

## Complete Codebase Documentation

> **Purpose**: This document is the single source of truth for understanding the entire MASEF codebase. Any LLM working on this project should read this file first.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Directory Structure](#2-directory-structure)
3. [Architecture & Data Flow](#3-architecture--data-flow)
4. [Core Module (`core/`)](#4-core-module)
5. [Tracing Module (`tracing/`)](#5-tracing-module)
6. [Examples Module (`examples/`)](#6-examples-module)
7. [Layers Module (`layers/`)](#7-layers-module)
8. [Agent Layer (`layers/agents/`)](#8-agent-layer)
9. [Tool Layer (`layers/tools/`)](#9-tool-layer)
10. [Artifact Layer (`layers/artifact/`)](#10-artifact-layer)
11. [Common Utilities (`layers/common/`)](#11-common-utilities)
12. [Entry Points & CLI](#12-entry-points--cli)
13. [Dashboard (`dashboard.py`)](#13-dashboard)
14. [Configuration Reference](#14-configuration-reference)
15. [Data Schemas & Formats](#15-data-schemas--formats)
16. [Key Design Patterns](#16-key-design-patterns)
17. [Dependencies](#17-dependencies)

---

## 1. Project Overview

MASEF is a **layer-first evaluation framework** for Multi-Agent Systems (MAS). It:

1. **Traces** MAS execution via OpenTelemetry + OpenInference instrumentation
2. **Parses** raw trace JSON into structured, per-layer views
3. **Evaluates** agent behavior across three independent layers:
   - **Agent Layer** — coordination, handoffs, routing decisions
   - **Tool Layer** — tool invocations, arguments, results, costs
   - **Artifact Layer** — fact extraction, hallucination detection, reasoning quality (ROSCOE)
4. **Visualizes** results in a Streamlit dashboard

**Tech stack**: Python 3.10+, LangGraph, LangChain, OpenTelemetry, OpenRouter (LLM), sentence-transformers, scikit-learn, PyTorch, Streamlit, Plotly.

**LLM providers**: OpenRouter (default), OpenAI, Azure OpenAI, local Ollama. Configured via `core/llm.py`.

---

## 2. Directory Structure

```
MASEF/
├── dashboard.py              # Streamlit UI
├── run_evaluation.py         # Top-level CLI: run one or all layers
├── run_example.py            # Run an example MAS and export a trace
├── requirements.txt          # Python dependencies
├── howtorun.txt              # Quick-start CLI commands
├── README.md                 # Project overview
│
├── core/                     # Shared utilities
│   ├── __init__.py           # Exports: get_llm, LLMConfig, BaseAgentState
│   ├── llm.py                # LLM configuration & factory
│   └── state.py              # Base TypedDict states for LangGraph
│
├── tracing/                  # OpenTelemetry instrumentation
│   ├── __init__.py           # Exports all tracing utilities
│   ├── config.py             # TracerProvider setup, LangChain auto-instrumentation
│   ├── exporters.py          # FileSpanExporter → JSON file output
│   └── schemas.py            # SpanRecord, TraceSession, serialize_span()
│
├── examples/                 # Self-contained MAS demos
│   ├── __init__.py           # EXAMPLE_REGISTRY, run_example(), get_example_module()
│   ├── call_center/          # Triage → Billing / Tech Support
│   │   ├── __init__.py       # run(), setup_database()
│   │   ├── agents.py         # Agent node functions (triage, billing, tech_support)
│   │   ├── database.py       # SQLite in-memory DB with sample data
│   │   ├── graph.py          # LangGraph StateGraph builder + execute_query()
│   │   ├── registry.py       # build_agents_registry(), build_tools_registry(), build_communication_graph()
│   │   ├── state.py          # CallCenterState TypedDict
│   │   └── tools.py          # Tool definitions (query_database, search_web, etc.)
│   └── research_team/        # Orchestrator → parallel researchers → synthesizer
│       ├── __init__.py       # run()
│       ├── agents.py         # Agent node functions (orchestrator, researchers, synthesizer)
│       ├── database.py       # Research knowledge base (if any)
│       ├── graph.py          # LangGraph StateGraph with fan-out/fan-in
│       ├── registry.py       # build_agents_registry(), build_tools_registry(), build_communication_graph()
│       ├── state.py          # ResearchTeamState TypedDict
│       └── tools.py          # Tool definitions (search_arxiv, search_web, etc.)
│
├── layers/                   # Evaluation layers
│   ├── __init__.py           # Re-exports key artifact classes
│   ├── config.py             # Global config: models, thresholds, output dirs
│   │
│   ├── common/               # Shared layer utilities
│   │   ├── __init__.py       # Exports RunLayout, ensure_run_layout, write_json, etc.
│   │   └── output_layout.py  # RunLayout dataclass, directory creation, manifest
│   │
│   ├── agents/               # Agent Layer (Layer 2 — Orchestration View)
│   │   ├── __init__.py       # Exports (currently empty __all__)
│   │   ├── models.py         # AgentProfile, CommunicationEdge, Handoff, AgentInvocation, SessionAgentView, AgentLayerResult
│   │   ├── parser.py         # AgentLayerParser: raw trace → AgentLayerResult
│   │   ├── printer.py        # print_summary(AgentLayerResult) — human-readable output
│   │   ├── main.py           # run_agent_layer() entry point, metric execution
│   │   └── metrics/
│   │       ├── __init__.py   # Exports compute_session_loop_detection, compute_session_upr
│   │       ├── loop_detection.py  # Cycle/loop detection in handoff sequences
│   │       └── upr.py        # Unnecessary Path Ratio metric
│   │
│   ├── tools/                # Tool Layer (Layer 3 — Execution View)
│   │   ├── __init__.py       # Exports all models + ToolLayerParser
│   │   ├── models.py         # ToolProfile, ToolInvocation, AgentPrivateKnowledge, SessionToolView, ToolLayerResult
│   │   ├── parser.py         # ToolLayerParser: raw trace → ToolLayerResult
│   │   ├── printer.py        # print_summary(ToolLayerResult)
│   │   ├── main.py           # run_tool_layer() entry point
│   │   └── metrics/
│   │       └── __init__.py   # Empty — no tool-specific metrics yet
│   │
│   └── artifact/             # Artifact Layer (Layer 4 — Fact & Quality View)
│       ├── __init__.py       # Exports models, parser, FactTableGenerator, metrics
│       ├── models.py         # ArtifactInteraction, SessionArtifactView, ArtifactLayerResult
│       ├── parser.py         # ArtifactLayerParser: raw trace → ArtifactLayerResult
│       ├── printer.py        # print_summary(ArtifactLayerResult)
│       ├── main.py           # run_artifact_layer() entry point with steps: parse/facts/hallucination/roscoe/all
│       ├── trace_filter.py   # LEGACY — original TraceFilter (no longer imported, kept for reference)
│       ├── fact_table.py     # LLMFactExtractor + FactTableGenerator (uses ArtifactLayerParser)
│       ├── process_facts_prompt.txt  # LLM prompt for fact extraction
│       ├── hallucination.py  # HallucinationMetric: embeddings, dedup, clustering, groundedness
│       ├── roscoe_scorer.py  # RoscoeFactScorer: ROSCOE reasoning quality metrics
│       └── metrics/
│           └── __init__.py   # Exports HallucinationMetric, RoscoeFactScorer
│
├── traces/                   # Generated trace JSON files
│   ├── latest_trace.json
│   └── *.json
│
└── evaluation_output/        # Evaluation results
    └── runs/
        └── <run_id>/
            ├── manifest.json
            ├── trace_info.json
            ├── agents/
            │   ├── layer_output.json
            │   └── metrics/
            │       ├── loop_detection.json
            │       └── upr.json
            ├── tools/
            │   ├── layer_output.json
            │   └── metrics/
            └── artifact/
                ├── layer_output.json      # Parsed artifact result
                ├── facts/
                │   ├── fact_table.json
                │   └── parsed_artifact.json  # Saved by fact extractor for inspection
                └── metrics/
                    ├── hallucination.json
                    └── roscoe.json
```

---

## 3. Architecture & Data Flow

### End-to-end Pipeline

```
User Query
    │
    ▼
┌──────────────────────────┐
│  MAS Example (LangGraph) │   ← examples/call_center/ or examples/research_team/
│  + OpenTelemetry tracing │   ← tracing/ module auto-instruments LangChain
└──────────┬───────────────┘
           │
           ▼
    traces/latest_trace.json    ← Raw trace JSON with spans, registries, communication graph
           │
           ├──────────────────────────────────────────────┐
           │                                              │
           ▼                                              ▼
┌─────────────────────┐  ┌──────────────────────┐  ┌──────────────────────────────┐
│  Agent Layer Parser │  │  Tool Layer Parser   │  │  Artifact Layer Parser       │
│  (parser.py)        │  │  (parser.py)         │  │  (parser.py)                 │
│                     │  │                      │  │                              │
│  → AgentLayerResult │  │  → ToolLayerResult   │  │  → ArtifactLayerResult       │
│  → AgentProfile     │  │  → ToolProfile       │  │  → ArtifactInteraction       │
│  → Handoff          │  │  → ToolInvocation    │  │  → SessionArtifactView       │
│  → AgentInvocation  │  │  → AgentPrivateKnow. │  │                              │
└────────┬────────────┘  └────────┬─────────────┘  └──────────┬───────────────────┘
         │                        │                            │
         ▼                        ▼                            ▼
┌────────────────┐    ┌─────────────────┐    ┌─────────────────────────────────────┐
│ Agent Metrics  │    │ (no metrics yet)│    │ Fact Extraction (LLM-based)         │
│ • loop_detect  │    │                 │    │ → fact_table.json                   │
│ • UPR          │    │                 │    │                                     │
└────────────────┘    └─────────────────┘    │ Hallucination Detection (embeddings)│
                                             │ → hallucination.json                │
                                             │                                     │
                                             │ ROSCOE Reasoning Metrics            │
                                             │ → roscoe.json                       │
                                             └─────────────────────────────────────┘
```

### Layer Independence

Each layer operates **independently** on the raw trace. They share:
- The same **trace JSON** as input
- The same **RunLayout** for consistent output paths
- The same **manifest.json** to track what has been computed

They do NOT share parsed results between layers (no cross-layer dependency during parsing).

---

## 4. Core Module

**Path**: `core/`

### `core/llm.py` — LLM Configuration

| Class/Function | Purpose |
|---|---|
| `LLMConfig` | Dataclass holding model name, temperature, API key env var, base URL, headers, retries, timeout |
| `LLMConfig.openrouter(model)` | Factory for OpenRouter config (default base URL, OPENROUTER_API_KEY) |
| `LLMConfig.openai(model)` | Factory for direct OpenAI config |
| `LLMConfig.local_ollama(model)` | Factory for local Ollama config |
| `get_llm(config) → ChatOpenAI` | Creates a LangChain `ChatOpenAI` instance from config. Reads API key from env var. |

**Default model**: `openai/gpt-4o-mini` via OpenRouter.

### `core/state.py` — Base State Definitions

| Class | Fields | Purpose |
|---|---|---|
| `BaseAgentState` | `messages`, `session_id`, `metadata` | Base TypedDict for LangGraph agents |
| `RoutingState` | `messages`, `next_action` | Minimal state for routing/triage |
| `ToolCallState` | `messages`, `tool_calls`, `tool_results` | State for tool execution tracking |

`messages` uses `Annotated[list, add_messages]` so LangGraph merges messages correctly.

---

## 5. Tracing Module

**Path**: `tracing/`

### `tracing/config.py` — Setup

| Function | Purpose |
|---|---|
| `setup_tracing(service_name, export_path, exporters, ...)` | Creates `TracerProvider`, attaches exporters, auto-instruments LangChain via `LangChainInstrumentor` |
| `get_tracer(name)` | Returns an OpenTelemetry `Tracer` (auto-initializes if needed) |
| `shutdown_tracing()` | Flushes all pending spans, shuts down provider and exporters |
| `get_exporter_by_index(index)` | Get a registered exporter (used to inject metadata like registries) |
| `trace_context(name, **attrs)` | Context manager for easy manual span creation |

**Global state**: `_tracer_provider`, `_exporters`, `_is_initialized` — module-level singletons.

### `tracing/exporters.py` — FileSpanExporter

| Class | Purpose |
|---|---|
| `FileSpanExporter` | Receives OTel spans via `export()`, converts to `SpanRecord`, writes JSON. Supports `group_by_session` (groups by trace_id). Has `set_metadata(**kwargs)` to inject registries. |
| `get_exporter(type, **kwargs)` | Factory function. Only `"file"` type currently registered. |

**Key methods on FileSpanExporter**:
- `export(spans)` — called by OTel span processor. Converts each span via `serialize_span()`, stores internally, writes file.
- `set_metadata(**metadata)` — injects top-level keys (e.g. `agents_registry`, `tools_registry`, `communication_graph`) into the exported JSON.
- `_write_to_file()` — serializes all sessions + metadata to JSON.

### `tracing/schemas.py` — Data Schemas

| Class | Purpose |
|---|---|
| `SpanKind` | Enum: INTERNAL, CLIENT, SERVER, PRODUCER, CONSUMER |
| `SpanStatus` | Enum: UNSET, OK, ERROR |
| `OpenInferenceAttributes` | Dataclass for parsed OI attributes: input/output values, LLM model/tokens, tool name, agent name |
| `SpanRecord` | Dataclass: name, trace_id, span_id, parent_span_id, timing, status, kind, `openinference` (OpenInferenceAttributes), `attributes` (raw dict), events |
| `TraceSession` | Dataclass: session_id, trace_id, timing, input_query, final_output, route_taken, spans (list of SpanRecord) |
| `serialize_span(otel_span) → SpanRecord` | Converts a raw OpenTelemetry `ReadableSpan` into a `SpanRecord`. Extracts timing, status, parses OpenInference attributes out of raw attributes. |

---

## 6. Examples Module

**Path**: `examples/`

### Registry System

`examples/__init__.py` has:
- `EXAMPLE_REGISTRY`: maps example name → module path (`{"call_center": "examples.call_center", ...}`)
- `get_example_module(name)`: dynamic import
- `run_example(name, query, session_id)`: calls `module.run(query, session_id)`

### Call Center Example (`examples/call_center/`)

**Architecture**: Triage Agent → routes to Billing Agent (SQL) or Tech Support Agent (web search).

| File | Key Contents |
|---|---|
| `state.py` | `CallCenterState(BaseAgentState)` with `next_action: str` |
| `database.py` | `setup_database()` creates SQLite in-memory DB with `customers`, `transactions`, `support_tickets` tables. Sample data included. |
| `tools.py` | `query_database(query: str)`: executes SQL. `search_web(query: str)`: simulated web search. `escalate_to_human(reason: str)`: escalation tool. |
| `agents.py` | `triage_agent(state)`: classifies intent → sets `next_action`. `billing_agent(state)`: uses LLM + SQL tools. `tech_support_agent(state)`: uses LLM + web search. Each is a LangGraph node function. |
| `graph.py` | `build_graph()`: creates `StateGraph` with conditional routing from triage. `execute_query(query, session_id)`: runs graph, returns `{messages, final_response, route_taken}`. |
| `registry.py` | `build_agents_registry(route_taken)`: builds static agent metadata dict. `build_tools_registry(messages)`: builds tool metadata + invocation counts. `build_communication_graph(route_taken)`: builds edges with `traversed` flags. |

### Research Team Example (`examples/research_team/`)

**Architecture**: Orchestrator → fan-out to parallel Researcher agents → Synthesizer agent.

Same file structure as call_center but with parallel execution pattern.

### How Registries Get Into Traces

In `run_example.py`, after the MAS executes:
1. `registry_module.build_agents_registry()` is called
2. `registry_module.build_tools_registry()` is called
3. `registry_module.build_communication_graph()` is called
4. All are injected into the `FileSpanExporter` via `exporter.set_metadata(...)`
5. The exporter writes them as top-level keys in the JSON alongside sessions/spans

---

## 7. Layers Module

**Path**: `layers/`

### `layers/__init__.py`

Re-exports from artifact layer: `Fact`, `FactTableGenerator`, `HallucinationMetric`, `RoscoeFactScorer`.

### `layers/config.py` — Global Configuration

| Constant | Default | Purpose |
|---|---|---|
| `EXTRACTION_MODE` | `"llm"` | Fact extraction method |
| `FACT_LLM_MODEL` | `"openai/gpt-oss-120b"` | LLM for fact extraction (env: `FACT_LLM_MODEL`) |
| `SIMILARITY_THRESHOLD` | `0.85` | Cosine similarity threshold for fact deduplication |
| `GROUNDEDNESS_THRESHOLD` | `0.7` | Minimum similarity for a fact to be considered "grounded" |
| `EMBEDDING_MODEL` | `"all-MiniLM-L6-v2"` | Sentence transformer model |
| `DEFAULT_OUTPUT_DIR` | `"evaluation_output"` | Root output directory |

---

## 8. Agent Layer

**Path**: `layers/agents/`
**Purpose**: Extracts the orchestration/coordination view — who are the agents, how they route, handoff sequences, decision DAG.

### `layers/agents/models.py` — Data Models

| Dataclass | Key Fields | Purpose |
|---|---|---|
| `AgentProfile` | `agent_name`, `description`, `system_prompt`, `tools_bound`, `framework_node`, `can_communicate_with`, `participated` | Static agent description from registry |
| `CommunicationEdge` | `source`, `target`, `condition`, `edge_type`, `traversed` | A possible communication link |
| `Handoff` | `source_agent`, `target_agent`, `timestamp`, `step` | An actual handoff that occurred |
| `AgentInvocation` | `step_id`, `agent_name`, `step`, `start_time`, `end_time`, `duration_ms`, `status`, `intent`, `next_agent`, `available_agents` | One step in the execution DAG |
| `SessionAgentView` | `session_id`, `trace_id`, `input_query`, `final_output`, `route_taken`, timing, `handoffs` (list), `agent_invocations` (list), `active_agents` | Agent-flow view of one session |
| `AgentLayerResult` | `framework_name`, `export_time`, `agent_profiles` (dict), `communication_edges`, `adjacency_list`, `entry_point`, `terminal_agents`, `sessions`, counts | Complete agent layer extraction |

**Serialization**: `to_dict()` uses `dataclasses.asdict()`. `to_json()` wraps it with `json.dumps()`.

### `layers/agents/parser.py` — AgentLayerParser

**Class**: `AgentLayerParser`

**Public API**:
- `parse_file(path) → AgentLayerResult`
- `parse(raw: dict) → AgentLayerResult`

**Parsing pipeline**:
1. `_parse_agent_profiles(raw, result)` — reads `agents_registry.agents[]` → `AgentProfile` dict
2. `_parse_communication_graph(raw, result)` — reads `communication_graph` → edges, entry_point, terminal_agents, adjacency_list
3. For each `sessions[]`: `_parse_session(raw_session, result)` → `SessionAgentView`

**Session parsing (2 passes)**:
- **Pass 1**: Collects routing decisions from `route_*` spans → handoffs + routing_targets map
- **Pass 2**: Builds `AgentInvocation` list from CHAIN spans (agent node spans)
- **Fallback**: If no span-based invocations found, derives from communication graph traversed edges via BFS

**Key helpers**:
- `_resolve_agent(span, node_to_agent)`: Maps span → agent_name via metadata keys (`langgraph_node`, `node`, `agent_node`). Handles `_tools` suffix stripping.
- `_extract_intent(span)`: Extracts CoT from CHAIN span output. Prefers `next_action` field, falls back to AI message content.
- `_get_metadata(span)`: Parses `attributes.metadata` JSON string.
- `_get_step(span)`: Gets step number from metadata (`langgraph_step`, `step`, `workflow_step`).
- `_build_node_map(result)`: Maps `framework_node` → `agent_name`.

### `layers/agents/printer.py`

`print_summary(result: AgentLayerResult)` — prints profiles, communication graph, per-session handoffs and invocations.

### `layers/agents/main.py` — Entry Point

| Function | Purpose |
|---|---|
| `run_agent_layer(trace_file, output_dir, run_id, metrics, print_json)` | Full pipeline: parse → save layer_output.json → compute metrics → save metric JSONs → print summary |
| `_build_metric_payload(metric_name, agent_layer_data)` | Computes a metric for all sessions |
| `main(argv)` | CLI entry point |

**Available metrics**: `loop_detection`, `upr`.

### `layers/agents/metrics/loop_detection.py`

**Function**: `compute_session_loop_detection(agent_layer_result, session_index) → dict`

**What it reports**:
- `handoff_sequence`: ordered list of agent names
- `has_cycles`, `cycle_count`, `cycles`: repeated patterns in the sequence
- `structural_cycles`: cycles in the adjacency graph regardless of execution
- `execution_flow_str`: human-readable flow with parallel groups (e.g., `"A → (B ∥ C) → D"`)
- `parallel_groups`, `fan_in_points`

**Key distinction**: Same agent consecutively (A→A→A) is NOT a cycle. A→B→A IS a cycle. A→B→A→C is correction, not a stuck loop.

**Internal helpers**: `_extract_handoff_sequence()`, `_find_cycles()`, `_find_structural_cycles()`, `_build_execution_flow()`, `_detect_parallel_groups()`, `_detect_fan_in()`.

### `layers/agents/metrics/upr.py` — Unnecessary Path Ratio

**Functions**:
- `compute_upr(adjacency_list, agent_answers, ground_truth, threshold) → dict` — core UPR computation
- `compute_session_upr(agent_layer_result, session_index, ...) → dict` — session-level wrapper

**Algorithm**:
1. Build directed graph from adjacency list (networkx)
2. Enumerate all simple paths between every pair of nodes
3. Score each path by `contribution_score`: fraction of agents whose answer == ground_truth
4. Filter necessary paths (score >= threshold, default 0.5)
5. UPR = 1 - (necessary / total)

**Two modes**:
- **Benchmark mode**: explicit `agent_answers` + `ground_truth` provided
- **Trace mode** (default): derives answers from handoffs/invocations, ground_truth from `route_taken`

---

## 9. Tool Layer

**Path**: `layers/tools/`
**Purpose**: Extracts every tool invocation with arguments, results, timing, success/failure, tokens, costs.

### `layers/tools/models.py` — Data Models

| Dataclass | Key Fields | Purpose |
|---|---|---|
| `ToolProfile` | `tool_name`, `description`, `parameters`, `bound_to_agents`, `invoked`, `invocation_count` | Static tool description |
| `ToolInvocation` | `invocation_id`, `tool_name`, `calling_agent`, `arguments` (dict), `result` (str), `status`, timing, LLM token/cost fields, `span_id`, `step` | One tool call |
| `AgentPrivateKnowledge` | `agent_name`, `tool_results` (list of ToolInvocation). Properties: `facts_received`, `total_calls`, `successful_calls`, `failed_calls` | What an agent received from tools |
| `SessionToolView` | `session_id`, `trace_id`, `tool_invocations` (list), `agent_knowledge` (dict), aggregates | Tool view of one session |
| `ToolLayerResult` | `framework_name`, `export_time`, `tool_profiles` (dict), `sessions`, totals (tools, calls, time, tokens, cost) | Complete tool layer extraction |

### `layers/tools/parser.py` — ToolLayerParser

**Class**: `ToolLayerParser`

**Public API**:
- `parse_file(path) → ToolLayerResult`
- `parse(raw: dict) → ToolLayerResult`

**Parsing pipeline**:
1. `_parse_tool_profiles(raw, result)` — reads `tools_registry.tools[]` → `ToolProfile` dict
2. `_build_node_map(raw)` — `framework_node` → `agent_name` from agents_registry
3. For each `sessions[]`: `_parse_session(raw_session, result, node_to_agent)` → `SessionToolView`

**Session parsing**:
1. Build `span_map` (span_id → span) for parent lookups
2. Collect all TOOL spans (detects two formats: `openinference.span.kind == "TOOL"` or `name starts with "tool:"`)
3. Collect LLM spans that triggered tool calls → map `tool_call_id → LLM span info`
4. For each TOOL span: `_parse_tool_span()` → `ToolInvocation`
5. Build `AgentPrivateKnowledge` per calling agent

**Key helpers**:
- `_is_tool_span(span)`: Detects tool spans across formats A (OI kind) and B (name prefix)
- `_is_llm_span(span)`: Detects LLM spans across formats
- `_parse_tool_arguments(raw_input)`: Parses JSON or Python literal dicts
- `_parse_tool_result(raw_output)`: Extracts content + status. Detects errors by keywords.
- `_resolve_calling_agent(span, ...)`: Strategy 1: metadata node name → agent. Strategy 2: walk parent span chain.
- `_extract_tool_call_id(raw_output)`: Gets `tool_call_id` from output JSON
- `_extract_llm_tool_calls(parsed, span, map)`: Links tool_call_id to LLM token/cost info
- `_extract_cost(span)`: Gets cost from `llm_output.token_usage.cost`

### `layers/tools/printer.py`

`print_summary(result: ToolLayerResult)` — prints tool profiles, per-session invocations, per-agent private knowledge.

### `layers/tools/main.py` — Entry Point

| Function | Purpose |
|---|---|
| `run_tool_layer(trace_file, output_dir, run_id, print_json)` | Parse → save layer_output.json → print summary |
| `main(argv)` | CLI entry point |

---

## 10. Artifact Layer

**Path**: `layers/artifact/`
**Purpose**: Extracts agent/tool I/O interactions, generates fact tables via LLM, detects hallucinations, computes ROSCOE reasoning metrics.

### `layers/artifact/models.py` — Data Models

| Dataclass | Key Fields | Purpose |
|---|---|---|
| `ArtifactInteraction` | `step`, `interaction_type` (`'tool_call'` or `'agent_response'`), `source`, `input_text`, `output_text` | A single interaction for fact analysis |
| `SessionArtifactView` | `session_id`, `trace_id`, `input_query`, `final_output`, `interactions` (list), counts | Artifact view of one session |
| `ArtifactLayerResult` | `framework_name`, `export_time`, `trace_format`, `sessions`, totals | Complete artifact layer extraction |

**Key method**: `ArtifactLayerResult.all_interactions_flat() → list[dict]` — Returns all interactions across all sessions as a flat list of `{"step", "type", "source", "input", "output"}` dicts. This is the format consumed by the LLM fact-extraction prompt.

### `layers/artifact/parser.py` — ArtifactLayerParser

**Class**: `ArtifactLayerParser`

**Constructor params**:
- `exclude_sources`: set of source names to skip (default: `{"fan_out_to_researchers", "orchestrator", "LangGraph", "__start__", "__end__", "StateGraph"}`)
- `min_tool_output_len`: minimum output length for tool interactions (default: 5)
- `min_agent_output_len`: minimum output length for agent interactions (default: 10)

**Public API**:
- `parse_file(path) → ArtifactLayerResult`
- `parse(raw: dict) → ArtifactLayerResult`

**Parsing pipeline**:
1. Detect format: `_detect_format()` → `'otel'` or `'mas'`
2. For OpenTelemetry format: iterate sessions → `_parse_otel_session()`
   - For each span: classify by `openinference.span.kind` (TOOL / LLM / CHAIN)
   - Extract interaction via `_parse_tool_span_otel()`, `_parse_llm_span_otel()`, `_parse_chain_span_otel()`
   - Each returns `ArtifactInteraction` or `None` if filtered out
3. For MAS format: `_parse_mas()` — flat spans, TOOL and message types
4. Deduplicate within each session: `_dedup_entries()`
5. Aggregate totals

**Text cleaning** (same logic previously in `trace_filter.py`):
- `_clean_text(raw, is_input)`: Tries JSON parse → looks for `content`/`text`/`answer`/`summary` keys. Handles LLM `generations` format. Shortens long inputs.
- `_clean_llm_input(raw)`: Extracts last user message from LLM prompt. Hides system prompt.
- `_should_include_length(text, min_len)`: Checks min length, always includes short status words.
- `_is_excluded_source(source)`: Checks against `exclude_sources` set.

### `layers/artifact/trace_filter.py` — LEGACY

**Status**: No longer imported by any code. Kept for backward compatibility reference.

Previously used by `fact_table.py`. Replaced by `ArtifactLayerParser` which provides the same cleaning/filtering logic but structured per-session with proper models.

Contains: `InteractionEntry`, `FilteredTrace`, `TraceFilter` class with same text-cleaning logic now in the parser.

### `layers/artifact/fact_table.py` — Fact Extraction

| Class | Purpose |
|---|---|
| `Fact` | Dataclass: `fact_id`, `claim`, `source`, `source_type` (`'tool'`/`'agent'`), `confidence` (`'direct'`/`'inferred'`/`'ambiguous'`) |
| `LLMFactExtractor` | Core extraction logic |
| `FactTableGenerator` | Main entry point for generating fact tables from trace files |

**`LLMFactExtractor` pipeline**:
1. `extract_facts_from_trace(data, output_dir)`:
   - Parses trace via `ArtifactLayerParser.parse(data)` → `ArtifactLayerResult`
   - Calls `all_interactions_flat()` to get LLM-ready interaction dicts
   - Batches interactions (max 3 per batch via `MAX_INTERACTIONS_PER_BATCH`)
   - For each batch: `_extract_batch()` → `List[Fact]`
   - Deduplicates by claim text (case-insensitive)
2. `_extract_batch(interactions)`:
   - Builds full prompt = `process_facts_prompt.txt` + interactions JSON
   - Calls LLM via `core/llm.py` (`LLMConfig.openrouter()`)
   - Parses JSON response → `Fact` objects
3. `_parse_llm_response(raw_text)`:
   - Extracts JSON from markdown fences or raw text
   - Handles truncated JSON with quick patching
   - Regex fallback for salvaging individual fact objects
   - Each fact must have claim >= 5 chars, ends with period

**LLM model**: `config.FACT_LLM_MODEL` (default `openai/gpt-oss-120b`)

**`FactTableGenerator`**:
- `generate_fact_table(input_file, output_file) → dict`
- Loads trace JSON, detects format, calls `LLMFactExtractor`
- Splits facts into `tool_facts` and `agent_facts`
- Saves JSON with: `run_id`, `task`, `generated_at`, `summary`, `tool_facts`, `agent_facts`, `all_facts`

### `layers/artifact/process_facts_prompt.txt` — LLM Prompt

Instructs the LLM to extract ALL atomic facts from MAS trace interactions. Defines:
- **9 fact types**: Explicit, Numeric/Math, Coding/Technical, Status/State, Relational, Temporal, Negative, Implicit/Inferred, Ambiguous
- **7 extraction rules**: Atomicity, Preserve Exact Values, Source Attribution, Structured Data Decomposition, Every Agent Claim, Tool Inputs Matter, Don't Skip Short Facts
- **Output format**: JSON with `extraction_summary` and `facts[]` array
- **Hard limit**: Max 50 facts per response to prevent truncation

### `layers/artifact/hallucination.py` — Hallucination Detection

| Class/Dataclass | Purpose |
|---|---|
| `FactWithEmbedding` | Fact + embedding vector, cluster_id, is_redundant, groundedness_score, grounded_by |
| `GroundednessResult` | overall_score, grounded/ungrounded/partial counts, fact_scores |
| `ClusterInfo` | cluster_id, topic_summary, fact_ids, centroid, tool/agent counts |
| `HallucinationMetric` | Main metric class |

**`HallucinationMetric` configuration**:
- `embedding_model`: default `all-MiniLM-L6-v2` (from `config.EMBEDDING_MODEL`)
- `similarity_threshold`: default `0.85` (for deduplication)
- `groundedness_threshold`: default `0.7` (for grounding)
- `n_clusters`: auto-detected or specified

**Analysis pipeline** (`analyze(fact_table_path, output_path) → dict`):
1. Load fact table JSON
2. Embed all facts using sentence-transformers
3. Deduplicate by source type (tool facts separately from agent facts)
4. Cluster all facts by topic (KMeans on embeddings)
5. Compute groundedness: each agent fact scored against all tool facts (cosine similarity)
   - `>= threshold` → grounded
   - `>= threshold * 0.7` → partially grounded
   - Below → **ungrounded (potential hallucination)**
6. Track fact sequences (tool → agent provenance chains)
7. Calculate **hallucination_rate** = ungrounded / total_agent_facts

**Output JSON keys**: `summary`, `deduplication`, `clusters`, `groundedness`, `fact_sequences`, `hallucinations`.

### `layers/artifact/roscoe_scorer.py` — ROSCOE Reasoning Metrics

**Class**: `RoscoeFactScorer`

Maps fact table to ROSCOE:
- **Context** = tool_facts (ground truth)
- **Hypothesis** = agent_facts (claims to evaluate)

**Three score groups** (all reference-free / unsupervised):

| Group | Scores | Models Used |
|---|---|---|
| **Semantic** | `faithfulness`, `faithfulness_ww`, `repetition_word`, `repetition_step`, `informativeness_step`, `informativeness_chain` | `all-MiniLM-L6-v2` (sentence), `nreimers/MiniLM-L6-H384-uncased` (word) |
| **Inference** | `discourse_representation`, `coherence_step_vs_step` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (NLI) |
| **Language** | `perplexity_step`, `perplexity_chain`, `perplexity_step_max`, `grammar_step`, `grammar_step_max` | `distilgpt2` (PPL), `cointegrated/roberta-large-cola-krishna2020` (grammar) |

**Key methods**:
- `score_fact_table(fact_table_path, output_path) → dict` — loads JSON, calls `score_fact_table_data()`
- `score_fact_table_data(data) → dict` — builds `FactChain` from tool/agent facts, computes selected groups
- `_compute_semantic(context, hypo)` — embedding alignment and repetition scores
- `_compute_inference(context, hypo)` — NLI-based discourse and coherence
- `_compute_language(hypo)` — perplexity and grammar scores
- `print_report(result)` — human-readable ROSCOE report

**Lazy loading**: All models (sentence, word, NLI, PPL, grammar) are loaded on first use.

### `layers/artifact/main.py` — Entry Point

| Function | Purpose |
|---|---|
| `parse_artifact_trace(trace_file, ...)` | Parse trace → save `layer_output.json` → print summary |
| `generate_fact_table(trace_file, ...)` | Generate fact table from trace |
| `run_artifact_metrics(fact_table_path, ...)` | Run hallucination + ROSCOE on existing fact table |
| `run_artifact_layer(step, ...)` | Dispatcher for all steps |
| `main(argv)` | CLI entry point |

**Steps**: `parse`, `facts`, `hallucination`, `roscoe`, `all`

---

## 11. Common Utilities

**Path**: `layers/common/`

### `layers/common/output_layout.py`

| Class/Function | Purpose |
|---|---|
| `RunLayout` | Frozen dataclass with all output paths for a run (agents, tools, artifact dirs + file paths) |
| `build_run_id(trace_file, run_id)` | Generates `<trace_stem>_<timestamp>` or uses provided run_id |
| `ensure_run_layout(output_root, trace_file, run_id) → RunLayout` | Creates directory structure and returns layout |
| `infer_run_layout(artifact_path, ...)` | Infers run layout from an existing file path by walking up to find `runs/` parent |
| `write_json(path, payload) → Path` | Writes JSON with parent dir creation |
| `update_run_manifest(layout, trace_file, selected_layers, extra)` | Updates `manifest.json` with current state |

**RunLayout paths**:
```
evaluation_output/runs/<run_id>/
├── manifest.json
├── trace_info.json
├── agents/
│   ├── layer_output.json
│   └── metrics/
├── tools/
│   ├── layer_output.json
│   └── metrics/
└── artifact/
    ├── layer_output.json
    ├── facts/
    │   └── fact_table.json
    └── metrics/
        ├── hallucination.json
        └── roscoe.json
```

---

## 12. Entry Points & CLI

### `run_example.py` — Run a MAS Example

```bash
python run_example.py --example call_center --query "My transaction #881 failed"
python run_example.py --example research_team --query "Time Complexity Analysis"
```

Pipeline:
1. Setup tracing → `traces/<example>_trace_<timestamp>.json`
2. Import example's registry module
3. Run `setup_database()` if available
4. Call `examples.run_example(name, query, session_id)`
5. Build & inject registries into FileSpanExporter metadata
6. Shutdown tracing (flushes trace file)

### `run_evaluation.py` — Run Evaluation Layers

```bash
# All layers
python run_evaluation.py --layer all -t traces/latest_trace.json

# Single layer
python run_evaluation.py --layer agents -t traces/latest_trace.json
python run_evaluation.py --layer tools -t traces/latest_trace.json

# Artifact with specific step
python run_evaluation.py --layer artifact --artifact-step facts -t traces/latest_trace.json
python run_evaluation.py --layer artifact --artifact-step hallucination -f path/to/fact_table.json
python run_evaluation.py --layer artifact --artifact-step roscoe -f path/to/fact_table.json
python run_evaluation.py --layer artifact --artifact-step parse -t traces/latest_trace.json

# Options
--run-id <id>              # Reuse specific run directory
-o <dir>                   # Output root (default: evaluation_output)
-m <model>                 # LLM model override
--agent-metrics loop_detection upr
--roscoe-groups semantic inference language
```

When `--layer all`: runs agents → tools → artifact in sequence, sharing the same `run_id`.

### Direct Module Commands

```bash
python -m layers.agents.main --trace traces/latest_trace.json
python -m layers.tools.main --trace traces/latest_trace.json
python -m layers.artifact.main parse --trace traces/latest_trace.json
python -m layers.artifact.main facts --trace traces/latest_trace.json
python -m layers.artifact.main hallucination --fact-table path/to/fact_table.json
python -m layers.artifact.main roscoe --fact-table path/to/fact_table.json
python -m layers.artifact.main all --trace traces/latest_trace.json
```

---

## 13. Dashboard

**File**: `dashboard.py`
**Run**: `streamlit run dashboard.py`

Streamlit-based UI with:
- Trace file upload or selection from `evaluation_output/runs/`
- Run selection browser
- Agent layer visualization (profiles, communication graph, handoffs, metrics)
- Tool layer visualization (profiles, invocations, token/cost summary)
- Artifact layer visualization (fact table, hallucination analysis, ROSCOE scores)
- Plotly charts for metrics

---

## 14. Configuration Reference

### Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | API key for OpenRouter LLM calls | Required for fact extraction |
| `FACT_LLM_MODEL` | Override model for fact extraction | `openai/gpt-oss-120b` |

### `layers/config.py` Constants

| Constant | Value | Used By |
|---|---|---|
| `FACT_LLM_MODEL` | `openai/gpt-oss-120b` | `LLMFactExtractor` |
| `SIMILARITY_THRESHOLD` | `0.85` | `HallucinationMetric` (dedup) |
| `GROUNDEDNESS_THRESHOLD` | `0.7` | `HallucinationMetric` (grounding) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `HallucinationMetric` |
| `DEFAULT_OUTPUT_DIR` | `evaluation_output` | All layers |

---

## 15. Data Schemas & Formats

### Raw Trace JSON (OpenTelemetry format)

```json
{
  "export_time": "2026-02-28T07:49:22",
  "agents_registry": {
    "framework_name": "call_center",
    "total_agents": 3,
    "agents": [
      {
        "agent_name": "triage_agent",
        "description": "...",
        "system_prompt": "...",
        "tools_bound": [],
        "node_name": "triage",
        "can_communicate_with": ["billing_agent", "tech_support_agent"],
        "participated": true
      }
    ]
  },
  "tools_registry": {
    "total_tools": 3,
    "tools": [
      {
        "tool_name": "query_database",
        "description": "...",
        "parameters": {},
        "bound_to_agents": ["billing_agent"],
        "invoked": true,
        "invocation_count": 2
      }
    ]
  },
  "communication_graph": {
    "entry_point": "triage_agent",
    "terminal_agents": ["billing_agent", "tech_support_agent"],
    "adjacency_list": {"triage_agent": ["billing_agent", "tech_support_agent"]},
    "edges": [
      {"source": "triage_agent", "target": "billing_agent", "condition": "billing", "edge_type": "conditional", "traversed": true}
    ]
  },
  "sessions": [
    {
      "session_id": "abcd1234",
      "trace_id": "abcd1234...",
      "spans": [
        {
          "name": "span_name",
          "trace_id": "...",
          "span_id": "...",
          "parent_span_id": "...",
          "start_time": "2026-02-28T07:49:22",
          "end_time": "2026-02-28T07:49:23",
          "duration_ms": 1000,
          "status": "OK",
          "openinference": {
            "input_value": "...",
            "output_value": "...",
            "llm_model_name": "gpt-4o-mini",
            "llm_token_count_prompt": 100,
            "llm_token_count_completion": 50,
            "tool_name": "query_database"
          },
          "attributes": {
            "openinference.span.kind": "TOOL",
            "metadata": "{\"langgraph_node\": \"billing\", \"langgraph_step\": 2}"
          }
        }
      ]
    }
  ]
}
```

### Fact Table JSON

```json
{
  "run_id": "...",
  "task": "",
  "generated_at": "2026-...",
  "trace_format": "otel",
  "extraction_mode": "llm",
  "extraction_model": "openai/gpt-oss-120b",
  "summary": {
    "total_facts": 25,
    "tool_facts_count": 12,
    "agent_facts_count": 13,
    "ambiguous_count": 2,
    "inferred_count": 3
  },
  "tool_facts": [
    {"fact_id": 1, "claim": "Transaction 881 has amount 99.99.", "source": "tool:query_database", "source_type": "tool", "confidence": "direct"}
  ],
  "agent_facts": [
    {"fact_id": 13, "claim": "The agent stated the payment failed.", "source": "agent:gpt-4o-mini", "source_type": "agent", "confidence": "direct"}
  ],
  "all_facts": [...]
}
```

### Hallucination Analysis JSON

```json
{
  "summary": {
    "total_facts": 25,
    "unique_tool_facts": 10,
    "unique_agent_facts": 11,
    "redundant_tool_facts": 2,
    "redundant_agent_facts": 2,
    "topic_clusters": 4,
    "groundedness_score": 0.72,
    "grounded_facts": 8,
    "partially_grounded_facts": 1,
    "ungrounded_facts": 2,
    "hallucination_rate": 0.18
  },
  "deduplication": {...},
  "clusters": [...],
  "groundedness": {"overall_score": 0.72, "fact_details": [...]},
  "fact_sequences": [...],
  "hallucinations": [{"fact_id": 15, "claim": "...", "groundedness_score": 0.3, "status": "ungrounded"}]
}
```

### ROSCOE Scores JSON

```json
{
  "scores": {
    "faithfulness": 0.85,
    "faithfulness_ww": 0.78,
    "repetition_word": 0.92,
    "repetition_step": 0.88,
    "informativeness_step": 0.65,
    "informativeness_chain": 0.71,
    "discourse_representation": 0.80,
    "coherence_step_vs_step": 0.75,
    "perplexity_step": 0.60,
    "perplexity_chain": 0.55,
    "grammar_step": 0.95,
    "grammar_step_max": 0.90
  },
  "descriptions": {...},
  "metadata": {...}
}
```

---

## 16. Key Design Patterns

### Parser Pattern (All Three Layers)

Every layer follows the same pattern:
1. **`models.py`**: Dataclasses for the layer's data structures, with `to_dict()` and `to_json()`
2. **`parser.py`**: A `*LayerParser` class with `parse_file(path)` and `parse(raw_dict)` public methods
3. **`printer.py`**: A `print_summary(result)` function for human-readable output
4. **`main.py`**: A `run_*_layer()` function that orchestrates: parse → save JSON → compute metrics → print
5. **`__init__.py`**: Exports key classes

### Span Classification

All parsers identify span types via:
- `attributes["openinference.span.kind"]`: `"TOOL"`, `"LLM"`, `"CHAIN"`
- Fallback: span name patterns (`"tool:*"`, `"ChatOpenAI"`, etc.)
- Metadata: `attributes["metadata"]` is a JSON string with `langgraph_node`, `langgraph_step`, etc.

### Agent Resolution

Agents are identified by mapping `framework_node` (from agent registry) to `agent_name`. The `_tools` suffix pattern (`billing_tools` → `billing` → `billing_agent`) is handled everywhere.

### Dual Format Support

All parsers handle:
- **OpenTelemetry format**: `sessions[].spans[]` with OpenInference attributes
- **Custom MAS format**: flat `spans[]` with `span_kind` and `attributes.tool.*` / `attributes.mas.*`

Detection: if `"sessions"` key exists → otel; if first span has `"span_kind"` → mas.

### Output Layout Convention

All layers write to a shared `RunLayout` under `evaluation_output/runs/<run_id>/`. A `manifest.json` tracks which layers have been computed.

### Lazy Loading

Heavy dependencies (sentence-transformers, sklearn, torch, NLI models) are loaded on first use, not at import time. This keeps the import fast when only running specific layers.

---

## 17. Dependencies

From `requirements.txt`:

| Package | Used By |
|---|---|
| `streamlit`, `plotly`, `pandas` | Dashboard |
| `langchain-openai`, `langchain-core`, `langgraph` | Examples (MAS execution) + fact extraction LLM |
| `opentelemetry-api`, `opentelemetry-sdk` | Tracing module |
| `sentence-transformers` | Hallucination metric (embeddings) |
| `scikit-learn` | Hallucination metric (KMeans clustering) |
| `numpy` | Embeddings, similarity computation |
| `transformers`, `torch` | ROSCOE scorer (NLI, perplexity, grammar models) |
| `tqdm` | Progress bars in ROSCOE scoring |

**Optional** (for tracing auto-instrumentation): `openinference-instrumentation-langchain`

**Optional** (for UPR metric): `networkx`
