# MASEF — Multi-Agent System Evaluation Framework

> **Version:** 2.0.0  
> **Date:** March 2026  
> **Branch:** `main`

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Getting Started](#getting-started)
5. [Configuration (one YAML, one judge, one NLI, one embedder)](#configuration-one-yaml-one-judge-one-nli-one-embedder)
6. [How the Tracing Adapter Works](#how-the-tracing-adapter-works)
7. [Module Reference](#module-reference)
   - [run_example.py — Generic Runner](#run_examplepy--generic-runner)
   - [tracing/ — OpenTelemetry Infrastructure](#tracing--opentelemetry-infrastructure)
   - [examples/ — MAS Examples](#examples--mas-examples)
   - [layers/ — Evaluation Layers](#layers--evaluation-layers)
8. [Trace Output Format](#trace-output-format)
9. [Registry Contract (Adapter Interface)](#registry-contract-adapter-interface)
10. [Adding a New MAS Example](#adding-a-new-mas-example)
11. [Context Propagation (Parallel Agents)](#context-propagation-parallel-agents)
12. [Running the Evaluation Pipeline](#running-the-evaluation-pipeline)
13. [Dashboard](#dashboard)
14. [FAQ / Troubleshooting](#faq--troubleshooting)

---

## Overview

MASEF traces and evaluates **any** multi-agent system (MAS) built with LangGraph. It works as a **generic adapter** — the same runner, tracing pipeline, and evaluation layers produce identical structured JSON output regardless of which MAS example is being traced.

Currently shipped examples:

| Example         | Architecture                                        | Agents                                                    | Tools                                         |
| --------------- | --------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| `call_center`       | Triage → conditional routing → specialist           | 3 (triage, billing, tech_support)                                              | 2 (query_database, search_web)                          |
| `research_team`     | Orchestrator → parallel fan-out → write/review loop | 6 (orchestrator, researcher ×2, writer, critic, db_saver)                      | 3 (search_web, save_research, query_research)           |
| `consensus_council` | Peer-to-peer deliberation → consensus synthesis     | 6 (optimist, pessimist, pragmatist, analyst, devil_advocate, consensus_agent)  | 3 (search_web, query_deliberation, save_deliberation)   |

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
              ┌───────────────┼───────────────┐
              │               │               │
    ┌──────────▼───────┐  ┌────▼─────┐  ┌──────▼────────┐
    │ dashboard/main.py │  │ Perf     │  │ evaluation_   │
    │  (Streamlit UI)   │  │ JSONs    │  │ output/       │
    └───────────────────┘  └──────────┘  └───────────────┘
```

---

## Project Structure

```
MASEF/
├── run_example.py              # Generic CLI entry point (adapter)
├── run_evaluation.py           # Unified evaluation pipeline runner (layer-first)
├── dashboard/                  # Streamlit visualization dashboard (package)
│   ├── main.py                 #   Entry point (streamlit run dashboard/main.py)
│   └── app/                    #   Components, stages, config, validation, results
├── requirements.txt            # Python dependencies
├── howtorun.txt                # Quick-start commands
│
├── core/                       # Shared utilities & runtime registry
│   ├── __init__.py
│   ├── config.py               #   Pydantic MASEFConfig (typed YAML schema)
│   ├── registry.py             #   MASEFRegistry — shared judge/NLI/embedder
│   ├── logging.py              #   ``masef`` logger + --quiet / --log-level
│   ├── llm.py                  #   LLM client factory (OpenAI-compatible)
│   ├── models/                 #   Shared lazy-loading model manager
│   │   ├── __init__.py
│   │   └── model_manager.py    #     Embedder + NLI + ReCEval (VRAM lifecycle)
│   ├── resource_monitor.py     #   psutil-based runtime CPU/memory/GPU monitor
│   └── state.py                #   Base state definitions
│
├── configs/                    # YAML presets (single source of truth)
│   ├── default.yaml            #   Nvidia z-ai/glm4.7 + bge-large + nli-deberta
│   ├── cerebras.yaml           #   Cerebras Cloud judge preset
│   └── openrouter.yaml         #   OpenRouter judge preset
│
├── tests/                      # Fast unit tests
│   └── test_registry.py        #   Config + MASEFRegistry lifecycle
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
│   └── consensus_council/      # Example 3: Consensus Council
│       ├── __init__.py         #     Module exports + run()
│       ├── agents.py           #     Optimist, Pessimist, Pragmatist, Analyst, Devil's Advocate, Consensus
│       ├── tools.py            #     search_web, query_deliberation, save_deliberation
│       ├── graph.py            #     LangGraph workflow (peer-to-peer deliberation)
│       ├── registry.py         #     build_agents_registry/tools/graph
│       ├── database.py         #     SQLite setup
│       └── state.py            #     ConsensusCouncilState TypedDict
│
├── layers/                     # Evaluation layers (layer-first architecture)
│   ├── __init__.py             #   Public exports
│   ├── config.py               #   Layer configuration (thresholds, models)
│   │
│   ├── common/                 #   Shared evaluation utilities
│   │   ├── __init__.py
│   │   ├── output_layout.py    #     RunLayout, ensure_run_layout, write_json
│   │   └── mast.py             #     MAST cross-layer LLM-as-judge evaluation
│   │
│   ├── agents/                 #   Layer 2: Agent-level evaluation
│   │   ├── __init__.py
│   │   ├── models.py           #     AgentProfile, Handoff, AgentInvocation, etc.
│   │   ├── parser.py           #     AgentLayerParser (trace → AgentLayerResult)
│   │   ├── printer.py          #     Console summary output
│   │   ├── main.py             #     CLI entry point + run_agent_layer()
│   │   └── metrics/            #     Agent-level metrics (8 total)
│   │       ├── __init__.py
│   │       ├── loop_detection.py
│   │       ├── upr.py
│   │       ├── network_influence.py
│   │       ├── coalition_detection.py
│   │       ├── plan_adherence.py
│   │       ├── step_efficiency.py
│   │       ├── message_manipulation.py
│   │       └── td_credit.py    #     TD(λ) credit assignment (cross-layer)
│   │
│   ├── artifact/               #   Layer 1: Artifact-level evaluation
│   │   ├── __init__.py
│   │   ├── models.py           #     ArtifactInteraction, SessionArtifactView, etc.
│   │   ├── main.py             #     CLI entry point + run_artifact_layer() with 9 sub-steps
│   │   ├── processing/         #     Trace parsing, claim extraction, FAISS filtering
│   │   │   ├── parser.py       #       ArtifactLayerParser (trace → ArtifactLayerResult)
│   │   │   ├── trace_claims.py #       Deterministic claim extraction + embedding dedup
│   │   │   ├── trace_filter.py #       Span filtering for evaluation
│   │   │   ├── faiss_filter.py #       FAISS ANN pre-filtering for O(N log N) NLI
│   │   │   └── extractor.py    #       Code block extraction (fenced/indented)
│   │   ├── reasoning_eval/     #     Reasoning evaluation engine
│   │   │   ├── fact_scorer.py  #       Semantic + inference scores (BGE + DeBERTa-NLI)
│   │   │   ├── mas_scorer.py   #       MAS extension: per-agent + inter-agent + RQS
│   │   │   ├── cognitive.py    #       PVI (T5), InfoGain (GPT-2-XL), reasoning depth
│   │   │   ├── trace_metrics.py#       Tool success, claim diversity, info flow, echo chamber
│   │   │   ├── format_compliance.py #  JSON/XML/markdown/vocab directive validation
│   │   │   ├── graph_coherence.py   #  Fiedler spectral coherence
│   │   │   ├── reasoning_graph.py   #  Entailment-graph score
│   │   │   └── scoring_report.py    #  Score aggregation + reporting
│   │   └── code_eval/          #     Code evaluation (LLM-as-judge + test gen + benchmarks)
│   │       └── base.py         #       CodeJudgeEvaluator, CodeTestEvaluator, CodeBenchmarkScorer
│   │
│   └── tools/                  #   Layer 3: Tool-level evaluation
│       ├── __init__.py
│       ├── models.py           #     ToolProfile, ToolInvocation, AgentPrivateKnowledge
│       ├── parser.py           #     ToolLayerParser (trace → ToolLayerResult)
│       ├── printer.py          #     Console summary output
│       ├── main.py             #     CLI entry point + run_tool_layer()
│       └── metrics/            #     Tool-level metrics
│           ├── __init__.py
│           ├── knowledge_fidelity.py  # Semantic alignment of tool results → agent outputs
│           └── tft.py          #       Tool Failure Taxonomy (rule + embedding + LLM judge)
│
│   └── performance/            #   Layer 4: Performance & Resource evaluation
│       ├── __init__.py         #     Public exports
│       ├── models.py           #     SpanTiming, AgentPerformance, ToolPerformance, SessionPerformance, PerformanceLayerResult
│       ├── parser.py           #     PerformanceLayerParser (trace → PerformanceLayerResult)
│       ├── printer.py          #     Console summary output
│       ├── main.py             #     CLI entry point + run_performance_layer()
│       ├── pricing.py          #     Model pricing table + cost estimation
│       └── metrics/            #     Performance metrics (5 total)
│           ├── __init__.py     #       Metric registry + re-exports
│           ├── latency.py      #       E2E latency, per-agent/tool/model, critical path, hotspots
│           ├── throughput.py   #       Requests/sec, tokens/sec, concurrent capacity
│           ├── resource_utilization.py  # CPU/memory proxy (trace) or runtime (psutil)
│           ├── cost_analysis.py         # Token usage, cost estimation per model/agent
│           └── scalability.py           # Multi-run scaling analysis
│
├── traces/                     # Trace JSON outputs
│   └── latest_trace.json
│
├── evaluation_output/          # Evaluation results (organized per-example)
│   └── <example_name>/         #   e.g. call_center/ or research_team/
│       ├── manifest.json       #     Run metadata + file paths
│       └── ...                 #     Per-layer/metric JSON outputs
│
└── analysis/                   # MMLU experiment analysis pipeline
    ├── load_data.py            #   Merge 100 MMLU traces → trace_level.csv + agent_level.csv
    ├── run_analysis.py         #   6 analyses → 25 plots + 12 tables + summary.md
    ├── summary.md              #   Auto-generated experiment narrative
    ├── plots/                  #   Output PNGs (300 dpi)
    └── tables/                 #   Output CSVs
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
# Run all layers (agents + tools + artifact)
python run_evaluation.py --layer all -t traces/latest_trace.json

# Run only the agent layer
python run_evaluation.py --layer agents -t traces/latest_trace.json
```

### 5. View Dashboard

```bash
streamlit run dashboard/main.py
```

---

## Configuration (one YAML, one judge, one NLI, one embedder)

MASEF reads **one** YAML file at startup and uses it for every layer of the
pipeline. There is exactly **one** LLM-as-a-Judge, **one** NLI model and
**one** sentence embedder per run — they are loaded lazily and shared across
the artifact / agents / tools / performance layers via the
[`MASEFRegistry`](core/registry.py).

### The single source of truth

```
configs/default.yaml      ← edit this
       │
       ▼
core.config.load_config()
       │
       ▼
core.registry.MASEFRegistry  (singleton)
       │
       ├── registry.judge(role="fact_polish" | "code_judge" | "code_test"
       │                  | "tool_opportunity" | "tft" | None)
       ├── registry.nli          (cross-encoder/nli-deberta-v3-large)
       └── registry.embed(...)   (BAAI/bge-large-en-v1.5)
```

Key blocks in `configs/default.yaml`:

```yaml
judge: # one LLM for every layer
  provider: nvidia # nvidia | openrouter | groq | cerebras | …
  model: z-ai/glm4.7
  temperature: 0.0
  max_tokens: 8192
  api_key_env: NVIDIA_API_KEY
  base_url: https://integrate.api.nvidia.com/v1
  overrides: # per-role override; missing fields inherit
    code_judge: { provider: openrouter, model: openai/gpt-oss-120b, ... }
    code_test: { provider: openrouter, model: openai/gpt-oss-120b, ... }
    fact_polish: {} # inherits the base judge
    tool_opportunity: {} # inherits the base judge
    tft: {} # inherits the base judge

nli: # one NLI model
  model: cross-encoder/nli-deberta-v3-large
  device: auto # auto | cpu | cuda | cuda:0
  fp16: true
  enabled: true

embedder: # one sentence embedder
  model: BAAI/bge-large-en-v1.5
  device: auto
  fp16: true
```

### Pick a different config file

```bash
# Use a packaged preset (no editing required)
python run_evaluation.py --config configs/openrouter.yaml --layer all -t traces/latest_trace.json
python run_evaluation.py --config configs/cerebras.yaml   --layer all -t traces/latest_trace.json

# Or point env var once
export MASEF_CONFIG=$PWD/configs/cerebras.yaml
python run_evaluation.py --layer all -t traces/latest_trace.json
```

### Override individual fields from the CLI

Every field in the YAML can also be overridden through a flat flag — these
take precedence over the YAML and `$MASEF_CONFIG`:

```bash
python run_evaluation.py \
  --judge-provider groq \
  --judge-model openai/gpt-oss-120b \
  --judge-max-tokens 4096 \
  --embedder-model sentence-transformers/all-MiniLM-L6-v2 \
  --nli-enabled false \
  --similarity-threshold 0.9 \
  --layer all -t traces/latest_trace.json
```

Run `python run_evaluation.py --help` for the full list (the helpers live in
[`core/config.py:add_config_args`](core/config.py) and
[`core/logging.py:add_logging_args`](core/logging.py)).

### Logging

```bash
python run_evaluation.py --quiet       # errors only
python run_evaluation.py --log-level DEBUG
MASEF_LOG_LEVEL=WARNING python run_evaluation.py ...
```

### Programmatic use

```python
from core.registry import init_registry, get_registry

# Init once at the top of your script (CLI entry points do this for you).
init_registry("configs/openrouter.yaml")

reg = get_registry()
llm   = reg.judge(role="code_judge")    # LangChain ChatOpenAI for code_judge
nli, tok = reg.nli.get()                # (model, tokenizer)
vecs  = reg.embed(["hello", "world"])   # numpy.ndarray

# Free VRAM between phases on constrained GPUs (T4 / Colab):
with reg.scope("nli"):
    run_nli_phase()                     # nli unloaded on exit
```

### Legacy environment variables

These continue to work for backwards-compat and are merged on top of the
YAML payload:

| Env var           | Maps to                                  |
| ----------------- | ---------------------------------------- |
| `LLM_MAX_TOKENS`  | `judge.max_tokens`                       |
| `CODE_EVAL_MODEL` | `judge.overrides.{code_judge,code_test}` |
| `FACT_LLM_MODEL`  | `judge.overrides.fact_polish.model`      |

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

| Argument         | Short | Default                                   | Description                                    |
| ---------------- | ----- | ----------------------------------------- | ---------------------------------------------- |
| `--example`      | `-e`  | `call_center`                             | Example to run (any key in `EXAMPLE_REGISTRY`) |
| `--query`        | `-q`  | `"My transaction #881 failed..."`         | User query to process                          |
| `--session`      | `-s`  | `eval-session-001`                        | Session ID for trace grouping                  |
| `--trace-output` | `-t`  | `traces/<example>_trace_<timestamp>.json` | Output path                                    |
| `--no-trace`     | —     | `False`                                   | Disable tracing entirely                       |
| `--verbose`      | `-v`  | `False`                                   | Show full message history                      |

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

| Function                                        | Description                                                                                                                          |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `setup_tracing(service_name, export_path, ...)` | Initialize `TracerProvider` with `SimpleSpanProcessor` + `FileSpanExporter`. Auto-instruments LangChain via `LangChainInstrumentor`. |
| `get_tracer(name)`                              | Get an OTel `Tracer` for manual span creation.                                                                                       |
| `shutdown_tracing()`                            | Flush all pending spans and shutdown the provider.                                                                                   |
| `get_exporter_by_index(index)`                  | Access a registered exporter (typically index 0).                                                                                    |
| `trace_context(name, **attrs)`                  | Context manager for quick span creation.                                                                                             |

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

| Method               | Description                                                               |
| -------------------- | ------------------------------------------------------------------------- |
| `export(spans)`      | Convert OTel `ReadableSpan` → `SpanRecord`, group by session, write JSON. |
| `set_metadata(**kw)` | Inject registries/communication_graph into the top-level JSON.            |
| `shutdown()`         | Final write to disk.                                                      |
| `clear()`            | Reset all stored data (useful between test runs).                         |
| `get_spans()`        | Return collected `SpanRecord` list.                                       |
| `get_sessions()`     | Return collected `TraceSession` list.                                     |

#### `tracing/schemas.py`

**`SpanRecord`** — One span:

| Field                     | Type                      | Description                                             |
| ------------------------- | ------------------------- | ------------------------------------------------------- |
| `name`                    | `str`                     | Span name (e.g. `"orchestrator"`, `"ChatOpenAI"`)       |
| `trace_id`                | `str`                     | 32-hex-char trace identifier                            |
| `span_id`                 | `str`                     | 16-hex-char span identifier                             |
| `parent_span_id`          | `str?`                    | Parent span (builds the tree)                           |
| `start_time` / `end_time` | `str?`                    | ISO timestamps                                          |
| `duration_ms`             | `float?`                  | Duration in milliseconds                                |
| `status`                  | `SpanStatus`              | `UNSET`, `OK`, `ERROR`                                  |
| `kind`                    | `SpanKind`                | `INTERNAL`, `CLIENT`, etc.                              |
| `service_name`            | `str?`                    | From OTel resource (e.g. `"mas-example-research_team"`) |
| `openinference`           | `OpenInferenceAttributes` | Parsed LLM/tool/agent attributes                        |
| `attributes`              | `dict`                    | All remaining raw attributes                            |
| `events`                  | `list[dict]`              | Events (logs) within the span                           |

**`TraceSession`** — A group of spans sharing the same `trace_id`:

| Field             | Type               | Description                           |
| ----------------- | ------------------ | ------------------------------------- |
| `session_id`      | `str`              | Short ID (first 16 chars of trace_id) |
| `trace_id`        | `str`              | Full trace identifier                 |
| `spans`           | `list[SpanRecord]` | All spans in this session             |
| `get_span_tree()` | method             | Organize into parent→children dict    |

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
    "consensus_council": "examples.consensus_council",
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

| Agent                | Description                                      | Tools            |
| -------------------- | ------------------------------------------------ | ---------------- |
| `triage_agent`       | Classifies customer intent, routes to specialist | —                |
| `billing_agent`      | Handles billing/payment queries                  | `query_database` |
| `tech_support_agent` | Handles technical issues                         | `search_web`     |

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

| Agent                | Description                          | Tools           |
| -------------------- | ------------------------------------ | --------------- |
| `orchestrator_agent` | Divides topic into 2 sub-topics      | —               |
| `researcher_1_agent` | Web search on sub-topic 1            | `search_web`    |
| `researcher_2_agent` | Web search on sub-topic 2            | `search_web`    |
| `writer_agent`       | Synthesizes findings into an article | —               |
| `critic_agent`       | Reviews draft, scores 1-10           | —               |
| `db_saver_agent`     | Persists approved paper to SQLite    | `save_research` |

Researchers and DB Saver run **internal tool-use loops** (not via `ToolNode`), so manual OpenTelemetry spans are created explicitly in `agents.py`.

#### `examples/consensus_council/`

**Architecture:**

```
optimist     ──┐
pessimist    ──┤
pragmatist   ──┼──► (N debate rounds, all peers) ──► consensus_agent ──► db_saver ──► END
analyst      ──┤
devil_adv    ──┘
```

| Agent              | Description                                            | Tools                |
| ------------------ | ------------------------------------------------------ | -------------------- |
| `optimist_agent`   | Champions opportunities and best-case paths            | `search_web`         |
| `pessimist_agent`  | Surfaces risks and worst-case scenarios                | `search_web`         |
| `pragmatist_agent` | Stress-tests feasibility against constraints           | `search_web`         |
| `analyst_agent`    | Grounds debate in evidence and metrics                 | `search_web`         |
| `devil_agent`      | Attacks emerging consensus to expose blind spots       | `search_web`         |
| `consensus_agent`  | Synthesises final verdict from all peer positions      | `save_deliberation`  |

Peer-to-peer deliberation architecture — no orchestrator, no hierarchy. Each agent receives the full debate transcript before composing its reply.

---

### `layers/` — Evaluation Layers

MASEF uses a **4-layer architecture** for trace evaluation, with a shared `common/` module for output management:

| Layer                     | Module                | Purpose                                                                            |
| ------------------------- | --------------------- | ---------------------------------------------------------------------------------- |
| **Layer 1 — Artifact**    | `layers/artifact/`    | Output quality: fact extraction, hallucination detection, ROSCOE reasoning scores  |
| **Layer 2 — Agent**       | `layers/agents/`      | Orchestration: agent profiles, communication graph, handoffs, 8 metrics            |
| **Layer 3 — Tool**        | `layers/tools/`       | Execution: tool invocations, per-agent private knowledge                           |
| **Layer 4 — Performance** | `layers/performance/` | Performance: latency, throughput, resource utilization, cost analysis, scalability |
| **Common**                | `layers/common/`      | Shared output layout, run management, JSON utilities                               |

#### `layers/common/` — Shared Utilities

Provides standardized output management across all layers.

| Class / Function                                     | Description                                                                   |
| ---------------------------------------------------- | ----------------------------------------------------------------------------- |
| `RunLayout`                                          | Dataclass holding all output paths for a run (per-example directory)          |
| `ensure_run_layout(output_root, trace_file, run_id)` | Create or locate a run directory, extracting example name from trace metadata |
| `infer_run_layout(artifact_path, ...)`               | Infer layout from an existing artifact file path                              |
| `write_json(path, payload)`                          | Write JSON with directory creation                                            |
| `update_run_manifest(layout, ...)`                   | Update `manifest.json` with layer results and metadata                        |

**Output organization:**

```
evaluation_output/
└── <example_name>/             # Derived from trace's framework_name
    ├── manifest.json           # Run metadata, timestamps, layer paths
    ├── trace_info.json         # Source trace file reference
    ├── agents_layer_traces.json
    ├── tools_layer_traces.json
    ├── artifact_layer_traces.json
    ├── fact_table.json
    ├── hallucination.json
    ├── roscoe.json
    ├── agents_<metric>.json    # One file per computed metric
    ├── performance_layer_traces.json
    ├── performance_latency.json
    ├── performance_throughput.json
    ├── performance_resource_utilization.json
    ├── performance_cost_analysis.json
    └── performance_scalability.json
```

#### Layer 1 — Artifact Layer (`layers/artifact/`)

| File                       | Description                                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `models.py`                | `ArtifactInteraction`, `SessionArtifactView`, `ArtifactLayerResult` — data models for trace I/O extraction          |
| `processing/parser.py`     | `ArtifactLayerParser` — reads raw trace JSON → `ArtifactLayerResult` with tool calls and agent responses            |
| `processing/trace_claims.py`| Deterministic sentence splitting + embedding dedup + optional LLM polish for claim extraction                      |
| `processing/faiss_filter.py`| FAISS ANN pre-filtering for O(N log N) NLI                                                                         |
| `main.py`                  | CLI entry point + `run_artifact_layer()` with 9 sub-steps                                                           |
| `reasoning_eval/fact_scorer.py` | Semantic scores (faithfulness, repetition, informativeness) + inference scores (discourse, coherence)           |
| `reasoning_eval/mas_scorer.py`  | MAS extension: per-agent consistency/compliance/feasibility, inter-agent coherence, RQS composite                |
| `reasoning_eval/cognitive.py`   | PVI (T5-large ×2), InfoGain (GPT-2-XL), reasoning depth, knowledge dump detection                              |
| `reasoning_eval/trace_metrics.py` | Tool success rate, claim diversity, echo chamber, information flow, thinking/output ratio                      |
| `reasoning_eval/format_compliance.py` | JSON/XML/markdown/vocab directive validation against system prompts                                         |
| `code_eval/base.py`       | `CodeJudgeEvaluator` (LLM), `CodeTestEvaluator` (test gen+exec), `CodeBenchmarkScorer` (static analysis)            |

**Artifact sub-steps:**

| Step               | Requires       | Description                                                                   |
| ------------------ | -------------- | ----------------------------------------------------------------------------- |
| `parse`            | `--trace-file` | Parse trace into `artifact_layer_traces.json` with I/O and span linkage       |
| `facts`            | `--trace-file` | Generate `fact_table.json` via deterministic claim extraction                 |
| `polish`           | `--fact-table` | LLM-based polish of extracted claims                                          |
| `tool_opp`         | `--fact-table` | Embedding + LLM detection of missed tool opportunities                        |
| `format_compliance`| `--trace-file` | Validate outputs against system prompt directives (JSON/XML/markdown/vocab)   |
| `scores`           | `--fact-table` | ROSCOE semantic + inference + MAS extension + cognitive metrics (PVI/InfoGain) |
| `code_eval`        | `--trace-file` | LLM-as-judge code quality + test generation + static benchmarks               |
| `reasoning`        | `--fact-table` | Graph coherence + entailment graph + reasoning depth analysis                 |
| `all`              | `--trace-file` | Run all sub-steps in sequence                                                 |

**Score Groups (reasoning_eval/fact_scorer.py):**

| Group       | Scores                                                                                          | Models Required                 |
| ----------- | ----------------------------------------------------------------------------------------------- | ------------------------------- |
| `semantic`  | faithfulness, repetition_step, informativeness_step, informativeness_chain                       | BGE-large-en-v1.5 embeddings   |
| `inference` | discourse_representation, coherence_step_vs_step                                                 | NLI (DeBERTa-v3-large)         |

**MAS Extension (reasoning_eval/mas_scorer.py):**

| Score                      | Description                                                              |
| -------------------------- | ------------------------------------------------------------------------ |
| `consistency`              | alignment × non_contradiction per agent                                  |
| `compliance`               | NLI alignment with system prompt directives                              |
| `feasibility`              | Reasoning step achievability                                             |
| `graph_coherence`          | Entailment graph longest path                                            |
| `inter_agent_coherence`    | FAISS + NLI contradiction rate across agents                             |
| `conclusion_groundedness`  | Reference-free, last fact vs premises                                    |
| `mas_combined_score`       | 0.75 × intra + 0.15 × inter_coherence + 0.10 × global_reasoning         |

**Cognitive Metrics (reasoning_eval/cognitive.py):**

| Metric                    | Model          | Description                                    |
| ------------------------- | -------------- | ---------------------------------------------- |
| PVI (Pointwise V-Info)    | T5-large ×2    | Information usability per reasoning step        |
| InfoGain                  | GPT-2-XL       | Surprisal-based information gain per step       |
| Reasoning Depth           | Derived        | Cognitive depth from PVI distribution           |
| Knowledge Dump Detection  | Derived        | Flags agents that dump facts without reasoning  |

**Reasoning Quality Score (RQS):** `0.35×sigmoid(pvi) + 0.25×sigmoid(infogain) + 0.25×groundedness + 0.15×consistency`

#### Layer 2 — Agent Layer (`layers/agents/`)

| File         | Description                                                                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------------------- |
| `models.py`  | `AgentProfile`, `CommunicationEdge`, `Handoff`, `AgentInvocation`, `SessionAgentView`, `AgentLayerResult`           |
| `parser.py`  | `AgentLayerParser` — reads raw trace JSON → `AgentLayerResult`                                                      |
| `printer.py` | Console summary output                                                                                              |
| `main.py`    | CLI entry point: `python -m layers.agents.main -t <trace>` + `run_agent_layer()` with integrated metric computation |

Output: `evaluation_output/<example>/agents_layer_traces.json` + per-metric JSON files

**Agent-level Metrics (8 total):**

| Metric                 | Scope       | Layer(s)                 | Inspired by         |
| ---------------------- | ----------- | ------------------------ | ------------------- |
| `loop_detection`       | Per-session | Agent                    | Original            |
| `upr`                  | Per-session | Agent                    | Original            |
| `network_influence`    | Graph-level | Agent                    | Colosseum §4        |
| `coalition_detection`  | Graph-level | Agent + Tool (optional)  | Colosseum §4        |
| `plan_adherence`       | Per-session | Agent                    | Colosseum §5        |
| `step_efficiency`      | Per-session | Agent                    | Colosseum §5        |
| `message_manipulation` | Per-session | Agent + Tool + Artifact  | Colosseum §5.6      |
| `td_credit`            | Per-session | Agent + Tool + Raw Trace | Original (RL-based) |

> **Colosseum** (Nakamura et al., ICML 2026, arXiv 2602.15198) introduced DCOP-based
> collusion auditing for multi-agent systems. Our metrics adapt Colosseum's structural
> graph intuitions for LLM agent trace evaluation.

##### `td_credit` — TD(λ) Credit Assignment

The newest metric. Treats a multi-agent conversation as a reinforcement-learning trajectory and applies Temporal Difference learning with eligibility traces to assign credit to each agent based on their causal contribution to the episode outcome.

**7 reward dimensions** (all embedding-based, no LLM judge):

1. **Relevance** — did this turn move conversation toward the task?
2. **Novelty** — did this agent introduce new information?
3. **Precision** — how directed / substantial was the state change?
4. **Consistency** — is this turn coherent with recent context?
5. **Self-progress** — for repeated agents: did they improve over prior output?
6. **Tool bonus** — reward for successful tool use, penalty for failure
7. **Groundedness** — does output stay grounded in tool results?

Features task-profile inference (research/factual/creative/balanced), Monte Carlo returns, λ-ensemble confidence, and per-turn credit normalization.

#### Layer 3 — Tool Layer (`layers/tools/`)

| File         | Description                                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------- |
| `models.py`  | `ToolProfile`, `ToolInvocation`, `AgentPrivateKnowledge`, `SessionToolView`, `ToolLayerResult`          |
| `parser.py`  | `ToolLayerParser` — reads raw trace JSON → `ToolLayerResult` (dual-format support for old + new traces) |
| `printer.py` | Console summary output                                                                                  |
| `main.py`    | CLI entry point: `python -m layers.tools.main -t <trace>` + `run_tool_layer()`                          |

Output: `evaluation_output/<example>/tools_layer_traces.json`

**Tool-level Metrics:**

| Metric              | Scope       | Description                                                                                    |
| ------------------- | ----------- | ---------------------------------------------------------------------------------------------- |
| `knowledge_fidelity`| Per-session | Chunked semantic alignment of tool results → agent outputs, random-baseline calibration        |
| `tft`               | Per-session | Tool Failure Taxonomy: T1.1 Loud, T1.2 Silent, T1.3 Partial (rule); T2.1 Semantic, T2.2 Stale (embedding); T3.1 Param Hallucination, T3.2 Misselection (LLM judge) |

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

This is the foundation for cross-layer metrics like `message_manipulation` and `td_credit`.

#### Layer 4 — Performance Layer (`layers/performance/`)

| File         | Description                                                                                                                                  |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `models.py`  | `SpanTiming`, `AgentPerformance`, `ToolPerformance`, `SessionPerformance`, `PerformanceLayerResult` — data models for performance extraction |
| `parser.py`  | `PerformanceLayerParser` — reads raw trace JSON → `PerformanceLayerResult` with span timing, token counts, and agent/tool attribution        |
| `printer.py` | Console summary output                                                                                                                       |
| `main.py`    | CLI entry point + `run_performance_layer()` with metric selection                                                                            |
| `pricing.py` | Model pricing table (USD per 1K tokens) + `estimate_cost()` and `extract_cost_from_trace()` for cost estimation                              |

Output: `evaluation_output/<example>/performance_layer_traces.json` + per-metric JSON files

**Performance Metrics (5 total):**

| Metric                 | Scope       | Description                                                                                                  |
| ---------------------- | ----------- | ------------------------------------------------------------------------------------------------------------ |
| `latency`              | Per-session | E2E latency, per-agent/tool/model latency, critical path, parallelism ratio, hotspot detection (σ-based)     |
| `throughput`           | Per-session | Requests/sec, tokens/sec, per-agent/tool throughput, concurrent span overlap analysis                        |
| `resource_utilization` | Per-session | Two modes: trace-based (token throughput proxy) or runtime monitoring (psutil CPU/memory/GPU)                |
| `cost_analysis`        | Per-session | Token counts per model/agent, estimated cost (trace-embedded or pricing table), reasoning token ratio        |
| `scalability`          | Cross-run   | Multi-run comparison via linear regression on agent count vs duration/tokens/cost, bottleneck identification |

**Cost estimation strategy:**

1. **Primary:** Extract cost from trace `output_value` when present (OpenRouter traces include `response_metadata.token_usage.cost`)
2. **Fallback:** Use a pricing table (`pricing.py`) with known per-1K-token rates for common models (Gemini, GPT-oss, Claude, etc.). Users can override via `COST_PRICING_OVERRIDES` env var.
3. **Token verification:** When `tiktoken` is installed, verify reported token counts against actual text content for supported models.

**Runtime monitoring mode:**

When `--enable-runtime-monitoring` is passed to `run_example.py`, a `ResourceMonitor` background thread (`core/resource_monitor.py`) samples CPU%/memory MB every 500ms via `psutil`. GPU sampling is also supported when `pynvml` or `GPUtil` is installed. Samples are injected into the trace JSON and used by the `resource_utilization` metric.

**Direct layer command:**

```bash
python -m layers.performance.main --trace traces/latest_trace.json
```

#### `layers/config.py` — Centralized Configuration

```python
EXTRACTION_MODE = "llm"                          # Fact extraction mode
FACT_LLM_MODEL = "openai/gpt-oss-120b"          # LLM model (via FACT_LLM_MODEL env var)
SIMILARITY_THRESHOLD = 0.85                       # Duplicate detection threshold
GROUNDEDNESS_THRESHOLD = 0.7                      # Groundedness score threshold
EMBEDDING_MODEL = "all-MiniLM-L6-v2"            # Sentence embedding model
DEFAULT_OUTPUT_DIR = "evaluation_output"          # Output root directory

# ── Performance Layer Configuration ──
PERFORMANCE_METRICS = ["latency", "throughput", "resource_utilization", "cost_analysis", "scalability"]
LATENCY_HOTSPOT_SIGMA = 2.0                        # Agents > mean + 2σ flagged as hotspots
RESOURCE_MONITOR_INTERVAL_MS = 500                 # psutil sampling interval
ENABLE_RUNTIME_MONITORING = False                  # Enable psutil monitoring during MAS execution
```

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
        // ... child spans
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

### `run_evaluation.py` — Unified CLI

The evaluation pipeline uses a **layer-first** architecture. You choose which layer(s) to run via the `--layer` flag:

```bash
# Run all layers in one command
python run_evaluation.py --layer all -t traces/latest_trace.json

# Run only the agent layer + its metrics
python run_evaluation.py --layer agents -t traces/latest_trace.json

# Run only the tool layer
python run_evaluation.py --layer tools -t traces/latest_trace.json

# Run only the performance layer (latency, throughput, resource, cost, scalability)
python run_evaluation.py --layer performance -t traces/latest_trace.json

# Run specific performance metrics
python run_evaluation.py --layer performance --performance-metrics latency cost -t traces/latest_trace.json

# Run artifact layer (fact extraction only)
python run_evaluation.py --layer artifact --artifact-step facts -t traces/latest_trace.json

# Run scoring (ROSCOE + MAS + cognitive metrics) on an existing fact table
python run_evaluation.py --layer artifact --artifact-step scores -f evaluation_output/<example>/fact_table.json

# Run format compliance validation
python run_evaluation.py --layer artifact --artifact-step format_compliance -t traces/latest_trace.json

# Run code evaluation
python run_evaluation.py --layer artifact --artifact-step code_eval -t traces/latest_trace.json

# Run full artifact pipeline
python run_evaluation.py --layer artifact --artifact-step all -t traces/latest_trace.json
```

**CLI arguments:**

| Argument                | Default                       | Description                                                                                                     |
| ----------------------- | ----------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `--layer`               | `all`                         | Which layer to run: `agents`, `tools`, `artifact`, `performance`, `all`                                         |
| `--artifact-step`       | `all`                         | Artifact sub-step: `parse`, `facts`, `polish`, `tool_opp`, `format_compliance`, `scores`, `code_eval`, `reasoning`, `all` |
| `-t / --trace-file`     | —                             | Trace JSON path (required for agents/tools/performance/all)                                                     |
| `-f / --fact-table`     | —                             | Existing fact table JSON path (for hallucination/roscoe)                                                        |
| `-o / --output-dir`     | `evaluation_output`           | Output root directory                                                                                           |
| `--run-id`              | —                             | Reuse or force a specific run directory name                                                                    |
| `--roscoe-groups`       | `semantic inference language` | ROSCOE score groups to compute                                                                                  |
| `--agent-metrics`       | all 7 default                 | Agent metrics to compute                                                                                        |
| `--performance-metrics` | all 5 default                 | Performance metrics to compute: `latency`, `throughput`, `resource_utilization`, `cost_analysis`, `scalability` |
| `-m / --model`          | —                             | LLM model override for fact extraction                                                                          |

### Direct Layer Commands

Each layer can also be run independently via `python -m`:

```bash
python -m layers.agents.main --trace traces/latest_trace.json
python -m layers.tools.main --trace traces/latest_trace.json
python -m layers.artifact.main facts --trace traces/latest_trace.json
python -m layers.artifact.main scores --fact-table evaluation_output/<example>/fact_table.json
python -m layers.performance.main --trace traces/latest_trace.json
```

### Runtime Resource Monitoring

To capture actual CPU/memory/GPU usage during MAS execution:

```bash
# Install psutil (required for runtime monitoring)
pip install psutil

# Run with runtime monitoring enabled
python run_example.py --example research_team --query "AI Ethics" --enable-runtime-monitoring

# Then evaluate with the performance layer (runtime data is embedded in the trace)
python run_evaluation.py --layer performance -t traces/latest_trace.json
```

The `ResourceMonitor` (`core/resource_monitor.py`) starts a background thread that samples CPU%/memory MB every 500ms via `psutil`. GPU monitoring is also available when `pynvml` or `GPUtil` is installed. Samples are injected into the trace JSON and consumed by the `resource_utilization` metric.

### Dashboard

```bash
streamlit run dashboard/main.py
```

The dashboard is a multi-stage Streamlit wizard (upload → validate → configure → run → results) that reads evaluation outputs from `evaluation_output/`.

---

## MMLU Analysis Pipeline

The `analysis/` directory contains a standalone experiment pipeline that evaluates MASEF's diagnostic power against MAST binary failure annotations on 100 MMLU multi-agent reasoning traces.

### Data Preparation

```bash
python analysis/load_data.py
```

Merges per-trace `artifact_scores.json` + `artifact_per_agent_scoring.json` + MAST annotations from 100 traces into two CSVs:
- `analysis/tables/trace_level.csv` — one row per trace (6 primary metrics, 2 composites, 14 MAST binary columns, derived fields)
- `analysis/tables/agent_level.csv` — one row per agent per trace (reasoning scores, consistency, compliance, groundedness)

### Analysis

```bash
python analysis/run_analysis.py
```

Runs 6 analyses producing 25 plots + 12 tables + `summary.md`:

1. **Distributions** — histograms for 6 primary metrics + 2 composites (8 PNGs)
2. **Discrimination** — Cohen's d effect sizes for all (MAST code × metric) pairs; per-metric boxplots split by MAST code presence/absence; same-label-different-scores pairs
3. **Localization** — weakest agent/component frequency analysis; agent × metric heatmap
4. **Correlation** — point-biserial (MAST × metric) + Pearson (metric × metric) heatmaps
5. **Metric Informativeness** — metrics ranked by mean |Cohen's d| and coefficient of variation
6. **Case Studies** — auto-selected traces demonstrating metric disagreement, same-label divergence, and strong metrics despite MAST failures

**Primary metrics:** consistency, conclusion_groundedness, PVI (mean), InfoGain (mean), inter-agent coherence, information flow.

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

| Package                 | Purpose                                                                           |
| ----------------------- | --------------------------------------------------------------------------------- |
| `langchain-openai`      | OpenAI-compatible LLM client (via OpenRouter)                                     |
| `langchain-core`        | Core LangChain abstractions (messages, tools)                                     |
| `langgraph`             | StateGraph workflow engine                                                        |
| `opentelemetry-api`     | OpenTelemetry tracing API                                                         |
| `opentelemetry-sdk`     | OpenTelemetry SDK (TracerProvider, processors)                                    |
| `networkx`              | Graph analysis for metrics (centrality, SCC, BFS)                                 |
| `streamlit`             | Dashboard web UI                                                                  |
| `plotly`                | Dashboard charts                                                                  |
| `pandas`                | Data manipulation                                                                 |
| `sentence-transformers` | Embedding models for evaluation + ROSCOE                                          |
| `scikit-learn`          | ML utilities for hallucination clustering                                         |
| `numpy`                 | Numerical operations                                                              |
| `transformers`          | NLI, perplexity, and grammar models (ROSCOE)                                      |
| `torch`                 | PyTorch backend for transformers models                                           |
| `tqdm`                  | Progress bars for batch processing                                                |
| `psutil`                | CPU/memory monitoring for runtime resource tracking (optional, graceful fallback) |
| `tiktoken`              | Token counting verification for cost analysis (optional, graceful fallback)       |
