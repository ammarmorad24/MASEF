# MASEF — Phase 2 (revised): Architecture & Data Flow Mapping (C4 — text only)

> **Revision note.** Per user correction, `examples/` (`call_center`, `research_team`, `consensus_council`) are **out of scope** — they are test fixtures, not framework components. In this document the **target MAS is treated strictly as an external system** that the user supplies. MASEF is described as a *generic adapter* over any LangGraph MAS that satisfies the registry contract.

> Grounded entirely on the Phase-1-approved skeleton; no diagrams yet.

---

## 1. The System in One Paragraph

MASEF is an **offline, layer-based evaluation framework for LangGraph-based multi-agent systems**.  
It operates in **two passes**:

- **Pass 1 — Trace Production.** A user runs a target MAS (any LangGraph application that implements the registry contract) under MASEF's generic CLI runner. Tracing is set up at process start (`tracing.config.setup_tracing`), LangChain calls inside LangGraph nodes are auto-instrumented (`LangChainInstrumentor`), spans flow into `FileSpanExporter`, and at shutdown the exporter writes a single self-contained trace JSON file (`traces/<...>.json`) that bundles **registry metadata** (agents, tools, communication graph) **+ session-grouped OTel spans**.
- **Pass 2 — Evaluation.** That JSON is the **only input** to `run_evaluation.py`. It dispatches to four **independent evaluation layers** (Agents, Tools, Artifact, Performance). Each layer parses the trace into its own data model (`models.py`), runs a configurable set of metric calculators (`metrics/*.py`), and writes per-metric JSON outputs into `evaluation_output/<example>/`. A Streamlit dashboard reads those outputs.

The evaluation pipeline **does not call the target MAS at runtime** — it only reads the trace artifact. Several evaluation metrics, however, **do call external LLMs and HuggingFace/Drive-hosted models** (LLM-as-judge for MAST, TFT, fact polish, code judge, tool-opportunity; ML models for sentence embeddings, NLI, PVI, GPT-2-XL InfoGain).

---

## 2. The Registry Contract — MASEF's Adapter Interface to the Target MAS

The target MAS is treated as a **black box** by MASEF. The only thing MASEF requires is that the user provide an **adapter module** whose path is registered with the runner. That module must expose three builder functions and (optionally) a database setup hook. From `run_example.py`:

```python
build_agents_registry(...)       -> { framework_name, total_agents, agents: [...] }
build_tools_registry(...)        -> { framework_name, total_tools,  tools:  [...] }
build_communication_graph(...)   -> { entry_point, terminal_agents, total_edges,
                                      edges, adjacency_list }
setup_database(...)              -> str  # optional, for MAS examples that need persistence
```

`run_example.py._invoke_registry_builder` introspects each builder via `inspect.signature` and passes only the kwargs the builder declares. This is **the** boundary between MASEF and the world; MASEF never imports anything else from the target.

---

## 3. End-to-End Data Flow (Bulleted)

### 3.1 Pass 1 — Trace Production

1. **CLI invocation.** User runs `python run_example.py --example <adapter-name> --query <q> [--trace-output ...] [--enable-runtime-monitoring]`. `<adapter-name>` is a key the user has registered in the runner's example registry (or, in practice, the path of the adapter module).
2. **Tracing bootstrap.** `tracing.config.setup_tracing(service_name="mas-example-<name>", export_path=...)`:
   - Creates a global `TracerProvider` with a `Resource` carrying service name/version.
   - Registers `FileSpanExporter` via `SimpleSpanProcessor` (synchronous; `use_batch_processor=False` by default).
   - Calls `LangChainInstrumentor().instrument(...)` — every LangChain runnable inside the target's LangGraph emits OpenInference-compliant spans automatically.
3. **Optional runtime resource monitor.** If `--enable-runtime-monitoring` is set, `core.resource_monitor.ResourceMonitor` starts a background thread sampling psutil CPU/memory every `RESOURCE_MONITOR_INTERVAL_MS` (default 500 ms).
4. **Dynamic adapter load.** The runner's adapter loader resolves the registered name and `importlib.import_module(...)` to load the user-provided adapter package.
5. **DB setup (if any).** If the adapter exposes `setup_database()`, the runner calls it.
6. **MAS execution.** The adapter's `run(...)` builds and invokes the target's LangGraph. Each agent node, each tool call, and each LLM call emits an OTel span; `LangChainInstrumentor` populates the OpenInference attributes (`llm.model_name`, `llm.token_count.*`, `tool.name`, `agent.name`, etc.). Spans are converted to `tracing.schemas.SpanRecord` via `serialize_span(...)`.
7. **Session grouping.** `FileSpanExporter` aggregates spans into `TraceSession` objects keyed by `session.id`, capturing per-session `input_query`, `final_output`, `route_taken`, span list, and metadata.
8. **Registry introspection.** After MAS execution returns, `run_example.py` calls (with signature-aware kwargs filtering via `inspect.signature`):
   - `build_agents_registry(...)` — declared agent metadata.
   - `build_tools_registry(...)` — declared tool metadata.
   - `build_communication_graph(...)` — declared topology + adjacency list.
9. **Metadata injection.** `exporter.set_metadata(agents_registry=..., tools_registry=..., communication_graph=...)` attaches the three registries to the exporter. This is the bridge between the **declared** topology (registry) and the **observed** execution (spans).
10. **Shutdown / flush.** `shutdown_tracing()` triggers `FileSpanExporter._write_to_file()`. The on-disk JSON envelope (verified against a real trace under `traces/`) has the following top-level shape:
    ```
    { export_time, agents_registry, tools_registry, communication_graph,
      session_count, span_count, sessions: [TraceSession.to_dict(), ...] }
    ```
    Plus a side-effect markdown file under `traces/final_outputs/<trace>.md` with per-session extracted final outputs (`_write_final_outputs_markdown`).

### 3.2 Pass 2 — Evaluation Pipeline

1. **CLI invocation.** `python run_evaluation.py --layer {agents|tools|artifact|performance|all} -t traces/<file>.json [...]`.
2. **Output layout setup.** `layers.common.output_layout.ensure_run_layout(...)` derives `RunLayout` for `evaluation_output/<example>/` and writes/updates `manifest.json` with a stable `run_id`, the trace path, and the set of selected layers.
3. **Layer dispatch.** Each layer's `main.py` exposes `run_<layer>_layer(trace_file, *, output_dir, run_id, metrics, ...)`. Layers are independent — none of them imports another layer's *runtime* code; cross-layer reads happen via JSON files in the same `RunLayout`.
4. **Layer-specific parsing.** Each layer instantiates its own parser:
   - `AgentLayerParser.parse_file(...) → AgentLayerResult`. Collapses spans into `AgentInvocation`s, builds `Handoff`s + `SessionAgentView`s, fills `agent_profiles` from `agents_registry`, fills `communication_edges` + `adjacency_list` from `communication_graph`, and marks edges `traversed=True` based on observed handoffs. Distinguishes participating vs declared-only agents.
   - `ToolLayerParser.parse_file(...) → ToolLayerResult`. Detects tool spans (`_is_tool_span`, format-tolerant) and LLM spans (`_is_llm_span`); resolves the **calling agent** via `parent_span_id` walk + `node_to_agent` map; extracts arguments, result, status, tokens, model, cost (via OpenRouter metadata when present); aggregates `AgentPrivateKnowledge` per agent.
   - `ArtifactLayerParser.parse_file(...) → ArtifactLayerResult`. Format-tolerant: dispatches `_parse_otel` vs `_parse_mas` (legacy). Per span, splits out **agent output**, **tool input/output**, **thinking/reasoning** (`_extract_llm_output` + `_looks_like_thinking`). Cleans/normalises text. Filters internal routing spans (`_ROUTING_PATTERNS`). Yields a flat list of `ArtifactInteraction`s plus per-session views and a `system_prompts` dict (extracted from `agents_registry`).
   - `PerformanceLayerParser.parse_file(...) → PerformanceLayerResult`. Extracts `SpanTiming` per span (kind, agent_name, tool_name, model_name, tokens, status). Walks parent chains (`_resolve_agent_for_child_spans`) so LLM/tool spans inherit agent attribution from their CHAIN parents. Aggregates per-agent (`AgentPerformance`) and per-tool (`ToolPerformance`); rolls up to `SessionPerformance` and `PerformanceLayerResult`. Optionally folds in psutil samples.
5. **Layer trace persistence.** Each layer writes a deterministic intermediate file used both by metrics and by other layers:
   - `agents_layer_traces.json`, `tools_layer_traces.json`, `artifact_layer_traces.json`, `performance_layer_traces.json`.
   These are the **only cross-layer interface** — e.g. the `message_manipulation` agent metric reads `tools_layer_traces.json`; the `mast.py` cross-layer judge reads all four.
6. **Metric execution.** Each layer's `main.py` looks up requested metrics and computes them:
   - **Agent layer:** `compute_session_loop_detection`, `compute_session_upr` (FastText-based), `compute_session_network_influence`, `compute_session_coalition_detection` (with optional tool-layer link), `compute_session_plan_adherence`, `compute_session_message_manipulation` (cross-layer), `compute_information_diversity` (sentence embeddings + TF-IDF).
   - **Tool layer:** `compute_session_knowledge_fidelity` (sentence embeddings, optional artifact-layer link), `compute_session_tft` (LLM-as-judge over tool failure taxonomy).
   - **Artifact layer (multi-step pipeline):**
     1. `parse_artifact_trace` → `artifact_layer_traces.json`.
     2. `generate_fact_table` → `roscoe.trace_claims.extract_claims_from_traces(...)` produces `fact_table.json` (per-agent claims, tool facts, system facts, all_facts, trace_format, extraction_mode/model).
     3. `run_polish_step` (optional) — LLM polish on existing fact table.
     4. `run_artifact_metrics` → `RoscoeFactScorer.score_fact_table(...)` runs ROSCOE semantic + inference groups; `MASRoscoeScorer` adds per-agent + inter-agent scores; `roscoe.trace_metrics.compute_trace_metrics(...)` runs Tier-1 trace-direct metrics; `roscoe.receval_bridge` adds PVI / InfoGain / cognitive depth / knowledge-dump detection (only if `--receval`).
     5. `run_format_compliance` → `FormatComplianceMetric.analyze(...)` parses directives from `system_prompts`, validates outputs, writes per-agent compliance.
     6. `run_tool_opp_step` — embedding-based + LLM-refined "missed tool opportunities".
     7. `run_code_eval` — extracts code blocks via `code_extraction.extractor`, runs `CodeJudgeEvaluator` / `CodeTestEvaluator` / `CodeBenchmarkScorer` orchestrated by `CodeEvaluator`.
   - **Performance layer:** `compute_latency_analysis` (E2E + per-agent/tool/model + critical path + hotspots at `μ + LATENCY_HOTSPOT_SIGMA·σ`), `compute_throughput` (req/sec, tokens/sec, max/avg concurrency via interval overlap), `compute_resource_utilization` (token-intensity classification + optional psutil rollup), `compute_cost_analysis` (`pricing.estimate_cost` + `extract_cost_from_trace`), `compute_scalability_analysis` (linear regression slope across previous runs in the same `output_dir`).
7. **Cross-layer judges (run on demand).**
   - `layers.common.mast.run_mast_from_trace(...)` builds a narrative from agents/tools/artifact layer JSONs and asks an LLM judge to flag MAST failure modes (codified IDs `1.1`–`3.x` from `prompts/mast_failure_mode_definitions.txt`).
   - `layers.tools.metrics.tft.run_tft_from_trace(...)` rule-based + embedding-based + LLM judge for tool failure taxonomy IDs `T1.1`–`T3.2`.
8. **Output persistence.** Every metric writes a JSON file via `output_layout.write_json` to a deterministic path (`agents_<metric>.json`, `tools_<metric>.json`, `performance_<metric>.json`, `format_compliance.json`, `roscoe.json`, `fact_table.json`, etc.). `manifest.json` is incrementally updated.
9. **Visualization.** `dashboard.py` (Streamlit) reads `manifest.json` + the per-metric JSONs and renders charts/gauges for human review. The dashboard never calls the evaluation runtime directly.

### 3.3 External Resources & Side-Effects

- **LLM providers** (`core.llm.LLMConfig` factories) — used by the **target MAS** at trace time and by **judge / polish metrics** at evaluation time. Providers: OpenRouter (default), OpenAI, Google AI Studio, Groq, Cerebras, Nvidia NIM. Auth via env vars.
- **HuggingFace Hub** — `RoscoeFactScorer` pulls `BAAI/bge-large-en-v1.5` (sentence) + `cross-encoder/nli-deberta-v3-large` (NLI) on first use; `receval_bridge` pulls GPT-2-XL.
- **Google Drive** — `roscoe.models.ensure_pvi_models()` auto-downloads PVI T5 weights (input + no-input variants) when ReCEval is enabled.
- **FastText** — UPR metric requires a local `cc.en.300.bin` (or `.vec`) file passed via `--fasttext-model`.
- **psutil** — runtime resource monitor.
- **FAISS** — optional, used in `roscoe.faiss_filter` to pre-filter contradiction candidate pairs; falls back to numpy.

### 3.4 The Trace JSON as a Data Contract

Verified against an actual trace JSON (`traces/research_team_trace_*.json` — note: that file is a *test* artifact produced from a fixture; the schema is the framework contract):

```
{
  "export_time": <iso>,
  "agents_registry":      { "framework_name", "total_agents", "agents": [...] },
  "tools_registry":       { "framework_name", "total_tools",  "tools":  [...] },
  "communication_graph":  { "entry_point", "terminal_agents", "total_edges",
                            "edges": [...], "adjacency_list": {...} },
  "session_count": <int>,
  "span_count":    <int>,
  "sessions": [
    {
      "session_id", "trace_id", "start_time", "end_time", "duration_ms",
      "input_query", "final_output", "route_taken",
      "spans":   [ SpanRecord.to_dict(), ... ],
      "metadata": {...}
    }
  ]
}
```

All four layer parsers are robust to format variation: `_detect_format(...)` distinguishes the OTel envelope from the legacy "MAS" format on the same fields.

---

## 4. C4 Level 1 — System Context

> **Purpose of L1:** identify the single MASEF system, its users, and the external systems it talks to. No internal containers shown.

### 4.1 People (actors)
- **MAS Researcher / ML Engineer** — primary user. Runs `run_example.py` and `run_evaluation.py` from a CLI, reviews evaluation outputs, optionally launches the dashboard. Cares about *agent reliability, reasoning paths, error analysis*.
- **Reviewer / Stakeholder** — secondary. Consumes the Streamlit dashboard or generated JSON/Markdown reports.

### 4.2 The System
- **MASEF — Multi-Agent System Evaluation Framework.** A local Python application with two CLI entry points (`run_example.py`, `run_evaluation.py`), one Streamlit UI (`dashboard.py`), and a layered evaluation library (`layers/`).

### 4.3 External software systems

- **Target MAS (under evaluation).** Any LangGraph-based multi-agent system the user provides. MASEF only requires it to satisfy the **registry contract** (§2). MASEF imports it dynamically and invokes it in the same OS process — but **logically it sits outside MASEF's trust boundary** because the whole point is to evaluate it. Communication: in-process Python calls + automatic OTel span emission via `LangChainInstrumentor`. Outside the framework boundary in C4 terms.
- **LLM API providers** — OpenRouter / OpenAI / Google AI Studio / Groq / Cerebras / Nvidia NIM. HTTPS calls via `langchain_openai.ChatOpenAI`. Used by **both** the target MAS at trace time and the LLM-as-judge evaluation metrics at evaluation time.
- **HuggingFace Hub** — model weight download for sentence embeddings, NLI, GPT-2-XL.
- **Google Drive** — PVI T5 model weight download for ReCEval.
- **Local filesystem** — `traces/`, `evaluation_output/`, optional `cc.en.300.bin` (FastText).

### 4.4 Key relationships at L1
- Researcher → MASEF: runs CLIs, reads JSON/Markdown/dashboard.
- MASEF → Target MAS: dynamically imports & invokes (Pass 1 only).
- MASEF → LLM providers: HTTPS chat completions (Pass 1 trace via Target MAS, Pass 2 judge metrics via MASEF directly).
- MASEF → HuggingFace Hub / Google Drive: HTTPS model weight download (Pass 2 ROSCOE/ReCEval).
- MASEF → Local FS: writes trace JSON, evaluation JSON, manifests; dashboard reads.

---

## 5. C4 Level 2 — Containers

> **Container definition (C4):** a separately deployable / executable unit, OR a logically distinct runtime/storage element. We are inside the MASEF system boundary; everything outside is from L1.

### 5.1 Inventory of containers (verified from code; **no `examples/` here — those are tests**)

| # | Container | Type | Realised by | Purpose |
|---|-----------|------|-------------|---------|
| C1 | **MAS Runner** | CLI / Python process | `run_example.py` | Generic adapter — sets up tracing, dynamically loads the target MAS adapter, invokes it, attaches registry metadata, flushes trace. The only place that imports the user-supplied target. |
| C2 | **Telemetry Layer** | In-process Python module | `tracing/{config,exporters,schemas}.py` + `LangChainInstrumentor` | OTel `TracerProvider`, `SimpleSpanProcessor`, `FileSpanExporter`, span schema (`SpanRecord` / `TraceSession`). The single tracing surface. |
| C3 | **Trace Store** | File-system blob | `traces/<...>.json` (+ `final_outputs/<...>.md`) | Self-contained JSON with `agents_registry`, `tools_registry`, `communication_graph`, and session-grouped spans. The hand-off point between Pass 1 and Pass 2. |
| C4 | **Evaluation Orchestrator** | CLI / Python process | `run_evaluation.py` | Argparse front door; dispatches one or all layers; parses `--layer`, `--artifact-step`, metric selectors. |
| C5 | **Common Eval Plumbing** | In-process Python module | `layers/common/{output_layout.py,mast.py}` + `layers/config.py` | `RunLayout`, `ensure_run_layout`, `write_json`, `update_run_manifest`, MAST cross-layer judge, global thresholds. |
| C6 | **Agent Layer** | In-process Python module | `layers/agents/{parser,models,main,printer,metrics/}` | Parses trace → `AgentLayerResult`; runs orchestration metrics (loop_detection, upr, network_influence, coalition_detection, plan_adherence, message_manipulation, information_diversity). |
| C7 | **Tool Layer** | In-process Python module | `layers/tools/{parser,models,main,printer,metrics/}` (incl. `tft.py`) | Parses trace → `ToolLayerResult`; runs tool-execution metrics (knowledge_fidelity) + Tools Failure Taxonomy LLM judge. |
| C8 | **Artifact Layer (incl. Reasoning Engine)** | In-process Python module | `layers/artifact/{processing,models,main}` + `roscoe/` + `receval/` + `metrics/format_compliance.py` + `code_extraction/` + `code_eval/` | Parses trace → `ArtifactLayerResult`; produces `fact_table.json`; runs ROSCOE / MAS-ROSCOE / ReCEval / format compliance / code-eval / tool-opportunity. **The reasoning-evaluation engine lives here.** |
| C9 | **Performance Layer** | In-process Python module | `layers/performance/{parser,models,main,pricing,printer,metrics/}` | Latency / throughput / resource utilization / cost / scalability. |
| C10 | **Model Cache & Manager** | In-process Python module + on-disk model files | `layers/artifact/roscoe/models.ModelManager` + `~/.cache/huggingface/`, `roscoe/pvi_models/` | Lazy-load + explicit-unload of sentence / NLI / PVI / GPT-2-XL; auto-downloads PVI from Drive. Dynamic safe NLI batch sizing. |
| C11 | **Eval Output Store** | File-system blob | `evaluation_output/<example>/` | Per-run `manifest.json` + per-layer/metric JSON files. The contract between evaluation and dashboard. |
| C12 | **Dashboard** | Streamlit web app | `dashboard.py` (+ `.streamlit/config.toml`) | Reads C11; renders charts/gauges/tables. |
| C13 | **Resource Monitor** | In-process Python module / background thread | `core/resource_monitor.py` (`ResourceMonitor`) | psutil-based runtime CPU/memory sampler. Optional, attached during Pass 1 when `--enable-runtime-monitoring`. |
| C14 | **LLM Client Factory** | In-process Python module | `core/llm.py` (`LLMConfig`, `get_llm`) | Single point of LLM provider configuration; used by judge metrics in C5/C7/C8 (and exposed for target MAS authors as a convenience). |

> Notes:
> - C6–C9 are *logically* distinct containers but **physically run in the same Python process** as C4. C4-style "containers" can include logical components when there is a strong contract boundary — and here the cross-layer boundary is genuine: layers communicate only via the JSON files in C11.
> - The previous "Target MAS" container (old C2) has been **removed** and reclassified as an external system at L1, since it is not part of the framework.

### 5.2 How L2 containers interact (Pass 1)

- **C1 (MAS Runner)** initialises **C2 (Telemetry Layer)** and **C13 (Resource Monitor, optional)**.
- **C1** dynamically imports and invokes the **Target MAS (external)** through the registry contract.
- The Target MAS runs LangGraph; **C2** auto-instruments LangChain → spans flow into `FileSpanExporter`.
- **C1** calls the target's `build_*` registry builders and pushes the three registries into **C2** via `set_metadata(...)`.
- The Target MAS may consult **C14 (LLM Client Factory)** to obtain LLM clients (this is optional — the target may use any LLM client it likes).
- **C2** (`shutdown_tracing` / `force_flush`) writes **C3 (Trace Store)**.

### 5.3 How L2 containers interact (Pass 2)

- **C4 (Evaluation Orchestrator)** uses **C5 (Common Eval Plumbing)** to derive `RunLayout` and update `manifest.json`.
- **C4** dispatches per `--layer`/`--artifact-step` to **C6/C7/C8/C9**.
- Each of **C6/C7/C8/C9** reads **C3 (Trace Store)** through its parser and writes its own `*_layer_traces.json` into **C11 (Eval Output Store)**.
- Cross-layer reads (e.g. agent-layer `message_manipulation`, tool-layer `knowledge_fidelity`, common-layer MAST) load other layers' JSONs **from C11**, not from in-memory state.
- **C8 (Artifact Layer / Reasoning Engine)** uses **C10 (Model Cache & Manager)** to obtain embedding / NLI / PVI / GPT-2-XL models on demand.
- LLM-as-judge metrics in **C8** (fact polish, tool-opp), **C7** (`tft`), and **C5** (MAST) all consult **C14 (LLM Client Factory)**.
- **C4** writes per-metric JSONs and updates `manifest.json` in **C11**.
- **C12 (Dashboard)** reads **C11** and renders.

### 5.4 Trust boundaries

- **Evaluator vs target MAS.** The target is treated as untrusted with respect to its outputs (the whole point of evaluation), but trusted not to subvert the OTel pipeline — i.e. MASEF assumes the target honestly emits spans and the registry builders return truthful metadata. There is no sandboxing of the target.
- **Judge LLMs** sit outside the evaluator's trust boundary — LLM-as-judge metrics cap inputs and re-parse JSON-like responses defensively (see `_parse_judge_response` in `mast.py` / `tft.py`).
- **Code execution.** `CodeTestEvaluator._run_tests` is the **one place** the evaluator actually executes target-produced code (in a sandboxed subprocess with timeout `CODE_EVAL_TEST_TIMEOUT`).

### 5.5 Storage / state at L2

- `traces/` — append-only (timestamped). Single file per run.
- `evaluation_output/<example>/` — overwritten per-metric per run; `manifest.json` is incrementally merged.
- `~/.cache/huggingface/`, `layers/artifact/roscoe/pvi_models/`, FastText `.bin` — read-mostly model caches.

---

## 6. Reasoning-Engine / Telemetry / Metrics — How They Hook Together

> Direct answer to the original prompt's emphasis on **reasoning paths**, **telemetry**, **error analysis**.

- **Telemetry → reasoning engine.** The Artifact layer (C8) treats the OTel spans as *reasoning evidence*. `ArtifactLayerParser._extract_llm_output` and `_looks_like_thinking` separate the agent's *output* from its *thinking*; `_parse_chain_span_otel` derives one `ArtifactInteraction` per chain span. The resulting `artifact_layer_traces.json` is the input to claim extraction (`trace_claims.extract_claims_from_traces`) and from there to ROSCOE / MAS-ROSCOE / ReCEval.
- **Reasoning-path metrics.**
  - **Inside-an-agent path coherence**: ROSCOE `faithfulness`, `repetition_step`, `informativeness_*` (semantic group); `discourse_representation`, `coherence_step_vs_step` (inference group). All driven by `RoscoeFactScorer` on the `FactChain` of one agent's facts.
  - **Across-the-agent-pipeline reasoning quality** (the multi-agent extension): `MASRoscoeScorer` builds an `AgentFactChain` per agent and computes inter-agent contradictions via FAISS-prefiltered NLI (`mas._faiss_filtered_contradiction`); pipeline-wide PVI from `compute_global_pipeline_pvi`.
  - **Cognitive depth & info flow.** `receval_bridge.compute_pvi_chain` + `compute_infogain_chain` + `compute_cognitive_depth` per agent; `roscoe/trace_metrics.information_flow_score` measures how each agent's claims build on prior agents'.
  - **Plan vs runtime path divergence.** Agent layer `plan_adherence` compares declared `communication_graph.edges` vs runtime handoffs; `loop_detection` finds cycles; `upr` computes the Unnecessary Path Ratio over the spatial graph.
- **Error / failure analysis.**
  - **Codified failure-mode taxonomies (LLM judge):** MAST (`layers/common/mast.py`, IDs 1.1–3.x — multi-agent system failure taxonomy) + TFT (`layers/tools/metrics/tft.py`, IDs T1.1–T3.2 — tool-specific failures).
  - **Heuristic / structural detectors:** `loop_detection`, `coalition_detection`, `message_manipulation` (key-phrase containment between tool results and downstream agent outputs), `knowledge_fidelity` (semantic similarity between received tool results and propagated agent outputs), `format_compliance` (schema validation).
  - **Hallucination / grounding:** ROSCOE `faithfulness` + MAS-ROSCOE inter-agent contradiction rate.
  - **Performance hotspots:** latency hotspots flagged at `μ + LATENCY_HOTSPOT_SIGMA·σ`; cost outliers from `cost_analysis`; scaling regression slope from `scalability`.
- **OpenTelemetry as the single integration substrate.** Because every metric ultimately reads OTel-shaped JSON, swapping in a new target MAS or a new framework means *only* implementing the registry contract (§2) — no metric needs modification.

---

## 7. Action requested

Please review and confirm / correct:

1. **Target MAS as external** (no longer a container) — correct?
2. **Registry contract section (§2)** is the right framing for "how the user plugs their MAS into MASEF"?
3. **Container set (C1–C14)** is the right granularity now that examples are removed.
   - Is it OK to keep C6–C9 as separate containers even though they run in-process? (I think yes given the JSON-only cross-layer interface; happy to merge them into one "Evaluation Library" container if you prefer C4 strictness.)
   - Should **C13 (Resource Monitor)** stay a container or fold into C1?
   - Should **C14 (LLM Client Factory)** stay a container or fold into "shared utilities"?
4. **External actors at L1** — anything missing? (I'm currently leaving "OTel backends" off the diagram since `FileSpanExporter` is the only exporter wired up.)
5. **Trust-boundary statements** in §5.4 — accurate?
6. The **dashboard's role** — I'm treating it as part of MASEF (a container, C12). If you'd rather it be a separate sibling system at L1, tell me.
7. The per-paragraph callouts about which metrics belong to which "reasoning paths / error analysis" bucket in §6 — flag any miscategorisation.

Once approved, I'll proceed to Phase 3 (the C4 L1 + C4 L2 Mermaid diagrams, strict-syntax, no parens/brackets in node labels, no nested subgraphs).

> Reminder for after Phase 3: paper-grade end-to-end Mermaid figure that summarises the whole framework, reusing only the verified logic above.
