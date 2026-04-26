# Performance & Resource Evaluation Layer — Layer 4

> **What does this layer evaluate?**
> The operational efficiency of the multi-agent system — how fast it runs, how many resources it consumes, how much it costs, and how it scales.

The Performance & Resource Evaluation Layer is the fourth and final layer of MASEF. It extracts timing, token, and model data from OpenTelemetry-compatible traces, aggregates them per-agent and per-tool, and computes five metrics: latency, throughput, resource utilization, cost, and scalability.

---

## Architecture

```
Trace JSON
    │
    ▼
┌─────────────────────────┐
│  PerformanceLayerParser │  5-phase pipeline:
│                         │  1. Extract SpanTimings
│  parse_file() ────────► │  2. Resolve agent attribution (parent-chain walk)
│  parse()               │  3. Aggregate per-agent
│                         │  4. Aggregate per-tool
│                         │  5. Session totals
└─────────┬───────────────┘
          │ PerformanceLayerResult
          ▼
┌─────────────────────────────────────┐
│         Metric Computations         │
│                                     │
│  latency.py        throughput.py    │
│  resource_util.py  cost_analysis.py │
│  scalability.py                    │
└─────────────────────────────────────┘
          │
          ▼
   JSON output files
```

---

## Agent Attribution Strategy

A key challenge is mapping OpenTelemetry spans to their originating agents. Spans from LangGraph-based systems often lack explicit `agent_name` attributes. The parser resolves attribution through a 5-step fallback chain:

1. **`openinference.agent_name`** — direct attribute on the span
2. **`attributes.agent_name` / `openinference.agent.name`** — from span attributes
3. **`attributes.metadata.langgraph_node`** — LangGraph callback handler embeds the node name in metadata JSON
4. **Cross-layer span-agent map** — `span_id → agent_name` from the agents layer traces
5. **Span name vs. registry** — match the span's `name` field against the `agents_registry` node names and agent names

Steps 3–5 resolve node names (e.g., `researcher_1`) to full agent names (e.g., `researcher_1_agent`) via a `node_name → agent_name` mapping built from the `agents_registry`.

After per-span extraction, a **parent-chain walk** propagates resolved agent names downward: LLM and TOOL spans that lack direct attribution inherit the agent name of their nearest ancestor CHAIN span.

Framework-level spans (e.g., root `research_team_query`, callback handler `LangGraph`) that remain unattributed after all steps are excluded from agent aggregation.

---

## Data Models

### SpanTiming

Per-span performance record extracted from trace data.

| Field | Type | Description |
|-------|------|-------------|
| `span_id` | `str` | Unique span identifier |
| `span_name` | `str` | Span name (e.g., `GenerateContent`, `orchestrator`) |
| `span_kind` | `str` | `LLM`, `TOOL`, or `CHAIN` |
| `duration_ms` | `float` | Span duration in milliseconds |
| `agent_name` | `str` | Resolved agent name (or `None` if unattributed) |
| `tool_name` | `str` | Tool name (TOOL spans only) |
| `model_name` | `str` | LLM model name (LLM spans only) |
| `token_prompt` | `int` | Prompt tokens consumed |
| `token_completion` | `int` | Completion tokens produced |
| `token_total` | `int` | Total tokens (prompt + completion) |
| `token_reasoning` | `int` | Reasoning/thinking tokens |
| `status` | `str` | `OK` or `ERROR` |
| `parent_span_id` | `str` | Parent span ID for hierarchy |

### AgentPerformance

Aggregated metrics per agent.

| Field | Type | Description |
|-------|------|-------------|
| `agent_name` | `str` | Agent identifier |
| `invocations` | `int` | Number of CHAIN-kind spans |
| `total_duration_ms` | `float` | Sum of all span durations |
| `avg/min/max/p50/p95_duration_ms` | `float` | Duration statistics |
| `total_tokens_prompt/completion/total/reasoning` | `int` | Token consumption |
| `llm_calls` | `int` | Number of LLM-kind spans |
| `tool_calls` | `int` | Number of TOOL-kind spans |
| `models_used` | `list[str]` | Distinct LLM models invoked |

### ToolPerformance

Aggregated metrics per tool.

| Field | Type | Description |
|-------|------|-------------|
| `tool_name` | `str` | Tool identifier |
| `invocations` | `int` | Total TOOL-kind spans |
| `total/avg/min/max_duration_ms` | `float` | Duration statistics |
| `success_count` | `int` | Spans with `status == "OK"` |
| `failure_count` | `int` | Spans with `status == "ERROR"` |
| `calling_agents` | `list[str]` | Agents that invoked this tool |

---

## Metrics Summary

| Metric | File | Key Outputs |
|--------|------|-------------|
| **Latency Analysis** | `latency.py` | E2E latency, per-agent/tool/model breakdowns, critical path, parallelism ratio, hotspot detection |
| **Throughput Analysis** | `throughput.py` | Requests/sec, tokens/sec, per-agent/tool throughput, concurrent capacity |
| **Resource Utilization** | `resource_utilization.py` | CPU/memory/GPU metrics (trace proxies or runtime monitoring), per-agent intensity |
| **Cost Analysis** | `cost_analysis.py` | Per-model/agent/task cost, reasoning ratio, dual strategy (trace-embedded + pricing table) |
| **Scalability Analysis** | `scalability.py` | Linear regression on agent count vs. duration/tokens/cost, scaling classification, bottleneck ID |

See individual metric docs for detailed formulas and output schemas:

- [Latency Analysis](latency_analysis_metric.md)
- [Throughput Analysis](throughput_analysis_metric.md)
- [Resource Utilization](resource_utilization_metric.md)
- [Cost Analysis](cost_analysis_metric.md)
- [Scalability Analysis](scalability_analysis_metric.md)

---

## Runtime Monitoring

When enabled, a background `ResourceMonitor` thread samples CPU, memory, and GPU metrics during execution:

```
Interval: RESOURCE_MONITOR_INTERVAL_MS (default: 500ms)

CPU:     psutil.Process.cpu_percent()  → per-process CPU %
Memory:  psutil.Process.memory_info().rss  → RSS in MB
GPU:     pynvml.nvmlDeviceGetUtilizationRates()  → GPU %
         pynvml.nvmlDeviceGetMemoryInfo()  → GPU memory in MB
```

Collected samples are embedded in the trace output under `runtime_monitoring` and consumed by the resource utilization metric.

```bash
python run_example.py --enable-runtime-monitoring
```

---

## CLI Usage

```bash
# Run all performance metrics
python run_evaluation.py --trace traces/research_team_trace.json --layer performance

# Run specific metrics
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics latency cost_analysis

# With runtime monitoring
python run_example.py --enable-runtime-monitoring
```

---

## Output Structure

```
evaluation_output/<run_id>/
├── performance_layer_traces.json       # Extracted performance data
├── performance_latency.json            # Latency analysis results
├── performance_throughput.json         # Throughput analysis results
├── performance_resource_utilization.json
├── performance_cost_analysis.json
└── performance_scalability.json
```

---

## Dependencies

- **Required**: None (trace-based metrics use only standard library)
- **Optional**: `psutil` (runtime CPU/memory), `pynvml` or `GPUtil` (runtime GPU), `tiktoken` (token counting)
