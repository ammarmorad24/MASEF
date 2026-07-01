# MASEF — Phase 1: Codebase Reconnaissance & Skeleton Extraction

> Scope: `ammarmorad24/MASEF` @ `main` (HEAD `7c631a7`).  
> No `.pre-commit-config.yaml` / `.husky/` present in the repo — no git-hook setup needed.

This document is the verified skeleton — **directory tree + module summaries + class/function signatures** for the core components — that subsequent phases (data flow, C4 diagrams, docstrings) will be grounded on. **No diagrams / Mermaid yet**, as instructed.

---

## 1. High-Level Directory Tree

```
MASEF/
├── run_example.py              # Generic CLI: runs any MAS example with tracing
├── run_evaluation.py           # Top-level CLI: runs one or all evaluation layers
├── dashboard/                  # Streamlit visualization dashboard (package)
│   ├── main.py                 #   Entry point (streamlit run dashboard/main.py)
│   └── app/                    #   Components, stages, config, validation, results
├── requirements.txt
├── howtorun.txt
├── README.md
│
├── core/                       # Shared utilities (LLM client, config, registry, runtime monitor, base state)
│   ├── config.py               #   Pydantic MASEFConfig (typed YAML schema)
│   ├── registry.py             #   MASEFRegistry — shared judge/NLI/embedder singleton
│   ├── llm.py                  #   LLMConfig + factory (OpenRouter / Google / Groq / Cerebras / Nvidia)
│   ├── models/                 #   Shared lazy-loading model manager
│   │   └── model_manager.py    #     Embedder + NLI + PVI + InfoGain (VRAM lifecycle)
│   ├── resource_monitor.py     #   psutil-based CPU/memory sampling thread
│   └── state.py                #   BaseAgentState / RoutingState / ToolCallState (TypedDict)
│
├── tracing/                    # OpenTelemetry tracing infrastructure
│   ├── config.py               #   TracerProvider setup, LangChain instrumentation, trace_context
│   ├── exporters.py            #   FileSpanExporter (JSON output, session grouping)
│   └── schemas.py              #   SpanRecord / TraceSession / OpenInferenceAttributes / serialize_span
│
├── examples/                   # MAS example packages — each implements the registry contract
│   ├── __init__.py             #   EXAMPLE_REGISTRY + dynamic loader (run_example, get_example_module)
│   ├── call_center/            #   3-agent triage→specialist (billing / tech_support)
│   ├── consensus_council/      #   Multi-agent debate / consensus example
│   └── research_team/          #   6-agent orchestrator → parallel researchers → write/review
│
├── layers/                     # Evaluation layers (layer-first architecture)
│   ├── config.py               #   Thresholds, default models, env-driven overrides
│   ├── common/
│   │   ├── output_layout.py    #   RunLayout, ensure_run_layout, write_json, manifest helpers
│   │   └── mast.py             #   MAST (Multi-Agent System Failure Taxonomy) — LLM-as-judge
│   │
│   ├── agents/                 #   Layer 2 — orchestration / agent-flow
│   │   ├── parser.py           #   AgentLayerParser (trace → AgentLayerResult)
│   │   ├── models.py           #   AgentProfile / Handoff / AgentInvocation / SessionAgentView / AgentLayerResult
│   │   ├── main.py             #   run_agent_layer() + CLI
│   │   ├── printer.py
│   │   └── metrics/            #   loop_detection, upr, network_influence, coalition_detection,
│   │                           #   plan_adherence, message_manipulation, information_diversity
│   │
│   ├── artifact/               #   Layer 1 — artifact/reasoning content
│   │   ├── processing/         #   Trace parsing, claim extraction, FAISS filtering
│   │   │   ├── parser.py       #     ArtifactLayerParser (trace → ArtifactLayerResult)
│   │   │   ├── trace_claims.py #     Deterministic claim extraction + embedding dedup
│   │   │   ├── trace_filter.py #     Span filtering for evaluation
│   │   │   ├── faiss_filter.py #     FAISS ANN pre-filtering for O(N log N) NLI
│   │   │   └── extractor.py    #     Code block extraction (fenced/indented)
│   │   ├── models.py           #   ArtifactInteraction / SessionArtifactView / ArtifactLayerResult
│   │   ├── main.py             #   run_artifact_layer() — 9 sub-steps (parse, facts, polish,
│   │   │                       #   tool_opp, format_compliance, scores, code_eval, reasoning, all)
│   │   ├── reasoning_eval/     #   Reasoning evaluation engine
│   │   │   ├── fact_scorer.py  #     Semantic + inference scores (BGE + DeBERTa-NLI)
│   │   │   ├── mas_scorer.py   #     MAS extension: per-agent + inter-agent + RQS
│   │   │   ├── cognitive.py    #     PVI (T5-large ×2), InfoGain (GPT-2-XL), reasoning depth
│   │   │   ├── trace_metrics.py#     Tool success, claim diversity, info flow, echo chamber
│   │   │   ├── format_compliance.py # JSON/XML/markdown/vocab directive validation
│   │   │   ├── graph_coherence.py   # Spectral (Fiedler) coherence
│   │   │   ├── reasoning_graph.py   # Entailment-graph score
│   │   │   └── scoring_report.py    # Score aggregation + reporting
│   │   └── code_eval/          #   Code evaluation (LLM-as-judge + test gen + benchmarks)
│   │       └── base.py         #     CodeJudgeEvaluator, CodeTestEvaluator, CodeBenchmarkScorer
│   │
│   ├── tools/                  #   Layer 3 — tool execution
│   │   ├── parser.py           #   ToolLayerParser (trace → ToolLayerResult)
│   │   ├── models.py           #   ToolProfile / ToolInvocation / AgentPrivateKnowledge / SessionToolView
│   │   ├── main.py             #   run_tool_layer() + CLI
│   │   ├── printer.py
│   │   └── metrics/            #   knowledge_fidelity, tft (tools-failure-taxonomy LLM judge)
│   │
│   └── performance/            #   Layer 4 — latency / throughput / cost / resources / scalability
│       ├── parser.py           #   PerformanceLayerParser
│       ├── models.py           #   SpanTiming / AgentPerformance / ToolPerformance / SessionPerformance
│       ├── main.py             #   run_performance_layer() + CLI
│       ├── pricing.py          #   Pricing table + estimate_cost / extract_cost_from_trace
│       ├── printer.py
│       └── metrics/            #   latency, throughput, resource_utilization, cost_analysis, scalability
│
├── traces/                     # Trace JSON outputs (OTel exporter target)
│   ├── final_outputs/
│   └── annotated_mmlu_traces/
├── evaluation_output/          # Per-example evaluation artifacts
│   └── <example>/              # manifest.json + agents_*.json + artifact_*.json + performance_*.json + ...
└── analysis/                   # MMLU experiment analysis pipeline
    ├── load_data.py            #   Merge 100 MMLU traces → trace_level.csv + agent_level.csv
    ├── run_analysis.py         #   6 analyses → 25 plots + 12 tables + summary.md
    ├── summary.md              #   Auto-generated experiment narrative
    ├── plots/                  #   Output PNGs (300 dpi)
    └── tables/                 #   Output CSVs
```

Top-level entry points:
- `run_example.py` — runs a MAS example (trace producer).
- `run_evaluation.py` — runs evaluation layers over a trace (trace consumer).
- `dashboard/main.py` — Streamlit UI over `evaluation_output/`.

There are also Markdown design docs under `docs/` for nearly every metric (one-to-one with Python modules).

---

## 2. Module-by-Module Skeleton (Core Components)

The full per-file extraction is large — below are the **load-bearing** classes / functions that anchor the system. These are the symbols Phase 2 will reference for the data-flow description.

### 2.1 Tracing / OpenTelemetry — `tracing/`

`tracing/config.py`
```python
class TracingConfig:                            # service_name, default_export_path, batch toggles, instrument_langchain, capture_content
    service_name: str = "mas-eval-framework"
    default_export_path: str = "traces/latest_trace.json"
    use_batch_processor: bool = False
    instrument_langchain: bool = True

def setup_tracing(service_name: Optional[str] = None,
                  export_path: Optional[str] = None,
                  exporters: Optional[List[SpanExporter]] = None,
                  use_batch_processor: bool = False,
                  instrument_langchain: bool = True) -> TracerProvider
def get_tracer(name: str = __name__) -> trace.Tracer
def shutdown_tracing()
def get_exporter_by_index(index: int = 0) -> Optional[SpanExporter]
def trace_context(name: str, **attributes)      # context manager
```

`tracing/exporters.py`
```python
class FileSpanExporter(SpanExporter):
    """Exports spans to a JSON file for offline evaluation."""
    def __init__(self, file_path: str = "latest_trace.json",
                 group_by_session: bool = False,
                 transform_fn: Optional[Callable[[SpanRecord], SpanRecord]] = None,
                 pretty_print: bool = True)
    def export(self, spans) -> SpanExportResult
    def set_metadata(self, **metadata)          # agents_registry / tools_registry / communication_graph
    def force_flush(self, timeout_millis: int = 30000) -> bool
    def get_spans(self) -> List[SpanRecord]
    def get_sessions(self) -> List[TraceSession]
```

`tracing/schemas.py`
```python
class SpanKind(str, Enum):  INTERNAL | CLIENT | SERVER | PRODUCER | CONSUMER
class SpanStatus(str, Enum): UNSET | OK | ERROR
class OpenInferenceAttributes:
    input_value, output_value, llm_model_name, llm_invocation_parameters,
    llm_token_count_prompt/completion/total, tool_name, tool_description,
    tool_parameters, agent_name, agent_type, retrieval_documents,
    embedding_model_name, embedding_embeddings
class SpanRecord:
    name, trace_id, span_id, parent_span_id, start_time, end_time,
    duration_ms, status, kind, openinference, attributes, events, eval_metadata
class TraceSession:
    session_id, trace_id, input_query, final_output, route_taken,
    spans: List[SpanRecord], metadata
    def get_span_tree() -> Dict[str, List[SpanRecord]]
def serialize_span(otel_span) -> SpanRecord     # OTel ReadableSpan -> SpanRecord
```

### 2.2 Generic Runner / Adapter — `run_example.py`

```python
def parse_args()                                # --example, --query, --session, --trace-output, --no-trace,
                                                # --enable-runtime-monitoring
def main():
    setup_tracing(service_name=f"mas-example-{args.example}", export_path=args.trace_output)
    importlib.import_module(f"examples.{args.example}.registry")  # dynamic load
    examples.run_example(name, query, session_id) -> dict
    _invoke_registry_builder(registry_module, "build_agents_registry"|"build_tools_registry"
                                              |"build_communication_graph", result)
    exporter.set_metadata(agents_registry=..., tools_registry=..., communication_graph=...)
    shutdown_tracing()                          # → traces/<example>_trace_<timestamp>.json

def _invoke_registry_builder(registry_module, builder_name, result)   # signature-aware kwargs filter
```

### 2.3 Examples (Registry Contract) — `examples/`

`examples/__init__.py`
```python
EXAMPLE_REGISTRY: dict[str, ModulePath]
def get_example_module(name: str)
def run_example(name: str, query: str, session_id: str = "default", **kwargs) -> Dict[str, Any]
```

Per-example contract (call_center / research_team / consensus_council each implement these):
```python
def run(query, session_id, **kwargs) -> dict        # __init__.py
def setup_database(...) -> str                       # database.py
def build_graph(...)                                 # graph.py — LangGraph compiled graph
def execute_query(query, session_id, ...) -> dict    # graph.py
# registry.py
def build_agents_registry(...) -> dict
def build_tools_registry(...) -> dict
def build_communication_graph(...) -> dict
```

### 2.4 Common Eval Plumbing — `layers/common/`, `layers/config.py`

```python
# output_layout.py
@dataclass
class RunLayout:                                  # all per-example output paths
    output_root: Path; example_name: str; example_dir: Path
    manifest_path: Path; trace_info_path: Path
    agents_output_path / tools_output_path / artifact_output_path / fact_table_path / roscoe_path
    artifact_layer_traces_path / agents_layer_traces_path / tools_layer_traces_path / performance_layer_traces_path
    def agent_metric_path(name) -> Path
    def tool_metric_path(name) -> Path
    def performance_metric_path(name) -> Path
def ensure_run_layout(output_root=None, *, trace_file=None, run_id=None) -> RunLayout
def write_json(path, payload) -> Path
def update_run_manifest(layout, *, trace_file=None, selected_layers=None, extra=None)

# mast.py — MAST cross-layer LLM judge
def compute_session_mast(agents_layer, tools_layer, artifact_layer, config: MASTConfig) -> dict
def run_mast_from_trace(trace_file, *, output_dir, run_id, session_index, api_key, model, base_url) -> dict

# config.py — global thresholds / model defaults
EXTRACTION_MODE = "llm"; FACT_LLM_MODEL; SIMILARITY_THRESHOLD = 0.85
GROUNDEDNESS_THRESHOLD = 0.7; EMBEDDING_MODEL = "all-MiniLM-L6-v2"
KG_ENABLED, KG_CONFIDENCE_THRESHOLD, KG_CONTRADICTION_MODE
CODE_EVAL_MODEL, CODE_EVAL_JUDGE_TEMPERATURE, CODE_EVAL_TEST_TEMPERATURE, ...
PERFORMANCE_METRICS = ["latency","throughput","resource_utilization","cost_analysis","scalability"]
LATENCY_HOTSPOT_SIGMA = 2.0; RESOURCE_MONITOR_INTERVAL_MS = 500
```

### 2.5 Agent Layer — `layers/agents/`

```python
# models.py
@dataclass class AgentProfile:        agent_name, description, system_prompt, tools_bound,
                                      framework_node, can_communicate_with, participated
@dataclass class CommunicationEdge:   source, target, condition, edge_type, traversed
@dataclass class Handoff:             source_agent, target_agent, timestamp, step
@dataclass class AgentInvocation:     step_id, agent_name, step, start/end_time, duration_ms,
                                      status, intent, next_agent, available_agents,
                                      span_id, parent_span_id, input_text, output_text
@dataclass class SessionAgentView:    session_id, trace_id, input_query, final_output,
                                      route_taken, handoffs, agent_invocations, active_agents
@dataclass class AgentLayerResult:    framework_name, agent_profiles, communication_edges,
                                      adjacency_list, entry_point, terminal_agents, sessions, …

# parser.py
class AgentLayerParser:
    def parse_file(path) -> AgentLayerResult
    def parse(raw: dict) -> AgentLayerResult
    # internals: _parse_agent_profiles, _parse_communication_graph, _parse_session,
    #            _derive_from_graph, _build_node_map, _extract_intent, _resolve_agent

# main.py
AVAILABLE_METRICS = (loop_detection, upr, network_influence, plan_adherence,
                     coalition_detection, message_manipulation, information_diversity)
DEFAULT_METRICS  = same set
def run_agent_layer(trace_file, *, output_dir, run_id, metrics, print_json,
                    fasttext_model_path) -> dict

# metrics/  (one file per metric — all return dicts; key signatures:)
def compute_session_loop_detection(agent_layer_result, session_index=0) -> dict
def compute_session_upr(agent_layer_result, session_index=0, threshold=0.5,
                        agent_answers=None, ground_truth=None,
                        fasttext_model_path=None, sim_threshold=0.6,
                        action_agent_patterns=None) -> dict
def compute_network_influence(agent_layer_result) -> dict
def compute_session_network_influence(agent_layer_result, session_index=0) -> dict
def compute_coalition_detection(agent_layer_result, max_coalition_size=3,
                                tool_layer_result=None, session_index=0) -> dict
def compute_session_coalition_detection(...)
def compute_session_plan_adherence(agent_layer_result, session_index=0) -> dict
def compute_message_manipulation(agent_layer_result, tool_layer_result,
                                 raw_trace=None, artifact_layer_result=None,
                                 session_index=0) -> dict
def compute_information_diversity(agent_layer_result, session_index=0, *,
                                  lambda_syn=0.5, lambda_sem=0.5,
                                  action_agent_patterns=None) -> dict
```

### 2.6 Tool Layer — `layers/tools/`

```python
# models.py
@dataclass class ToolProfile          # name, description, parameters, bound_to_agents, invoked, count
@dataclass class ToolInvocation       # invocation_id, tool_name, calling_agent, arguments,
                                      # result, status, timing, llm_*tokens/cost/model, span_ids, step
@dataclass class AgentPrivateKnowledge:
    agent_name; tool_results: list[ToolInvocation]
    def facts_received() -> list[str]; total_calls(), successful_calls(), failed_calls()
@dataclass class SessionToolView      # session_id, tool_invocations, agent_knowledge, totals
@dataclass class ToolLayerResult      # framework_name, tool_profiles, sessions, totals + cost

# parser.py
class ToolLayerParser:
    def parse_file(path) -> ToolLayerResult
    def parse(raw: dict) -> ToolLayerResult
    # span detection: _is_tool_span / _is_llm_span (cross-format)
    # cost: _extract_cost / _extract_tool_call_id
    # cross-link: _resolve_calling_agent (span → agent via parent chain)

# main.py
AVAILABLE_METRICS = {"knowledge_fidelity"}; DEFAULT_METRICS = {"knowledge_fidelity"}
def run_tool_layer(trace_file, *, output_dir, run_id, metrics, print_json) -> dict

# metrics/
def compute_knowledge_fidelity(tool_layer_result, agent_layer_result,
                               artifact_layer_result=None, session_index=0) -> dict
def compute_session_knowledge_fidelity(...)

# metrics/tft.py — Tools Failure Taxonomy LLM judge
def compute_session_tft(tools_layer, agents_layer, artifact_layer, config: TFTConfig) -> dict
def run_tft_from_trace(trace_file, *, output_dir, run_id, session_index,
                       api_key, model, base_url, embedding_model,
                       semantic_threshold, skip_embedding, skip_llm) -> dict
```

### 2.7 Artifact Layer (incl. Reasoning Engine) — `layers/artifact/`

```python
# processing/parser.py
class ArtifactLayerParser:
    def parse_file(path) -> ArtifactLayerResult
    def parse(raw: dict) -> ArtifactLayerResult
    # dispatch: _parse_otel  (OTel) | _parse_mas  (legacy MAS format)
    # per-span: _parse_tool_span_otel / _parse_llm_span_otel / _parse_chain_span_otel
    # output extraction: _extract_llm_output / _parse_structured_output / _looks_like_thinking
    # cleanup: _clean_text / _clean_tool_input / _clean_tool_output / _is_routing_output
    # span kind inference + dedup + format detection

# main.py
ARTIFACT_STEPS = (parse, facts, polish, tool_opp, format_compliance, scores, code_eval, reasoning, all)
def parse_artifact_trace(trace_file, *, output_dir, run_id, print_json) -> dict
def generate_fact_table(trace_file, *, output_dir, run_id, model, no_llm_polish) -> dict
def run_polish_step(fact_table_path, *, output_dir, run_id, model) -> dict
def run_artifact_metrics(fact_table_path, *, output_dir, run_id,
                         roscoe_groups, mas_roscoe_groups,
                         receval_enabled, receval_no_infogain) -> dict
def run_code_eval(trace_file=None, *, code_blocks_file=None, output_dir, run_id,
                  mode='judge', model, include_benchmarks) -> dict
def run_tool_opp_step(...) ; def run_format_compliance(...)
def run_artifact_layer(*, step, ...)            # top-level dispatcher

# reasoning_eval/format_compliance.py
class FormatComplianceMetric:
    def extract_directives(system_prompts, task_description) -> Dict[str, List[FormatDirective]]
    def validate_output(step, agent, output, directives) -> List[FormatViolation]
    def analyze(trace_path, output_path) -> Dict
    # validators: JSON / vocab / XML / markdown / negative

# code_extraction/extractor.py
@dataclass class CodeBlock                    # code_id, fact_id, source, language, code, context, …
def extract_code_blocks(text) -> list[dict]
def has_code_blocks(text) -> bool
def write_code_blocks_json(blocks, path) ; def load_code_blocks_json(path)

# code_eval/base.py
@dataclass class CodeJudgeScore / CodeTestResult / BenchmarkScore / CodeEvalSummary
class CodeJudgeEvaluator:    def evaluate(blocks) -> list[CodeJudgeScore]
class CodeTestEvaluator:     def evaluate(blocks, tmp_dir=None) -> list[CodeTestResult]
class CodeBenchmarkScorer:   def score(blocks) -> list[BenchmarkScore]
class CodeEvaluator:         def evaluate(blocks, run_id, output_dir) -> CodeEvalSummary

# reasoning_eval/fact_scorer.py
class FactChain:             def __init__(claims: List[str])  # caches embeddings
class RoscoeFactScorer:
    SEMANTIC_SCORES   = [faithfulness, repetition_step, informativeness_step, informativeness_chain]
    INFERENCE_SCORES  = [discourse_representation, coherence_step_vs_step]
    def __init__(score_groups, sentence_model="BAAI/bge-large-en-v1.5",
                 nli_model="cross-encoder/nli-deberta-v3-large", device, nli_batch=32)
    def score_fact_table(fact_table_path, output_path, **kwargs) -> Dict
    # progressive variants: _compute_semantic_progressive / _compute_inference_progressive
    # NLI helpers: _bulk_contradiction / _bulk_entailment / _max_contradiction

# reasoning_eval/mas_scorer.py — MAS extension
@dataclass class AgentFactChain   # agent_name + agent/tool/system facts + FactChain wrappers
def build_agent_fact_chains(fact_table) -> List[AgentFactChain]
def compute_mas_roscoe(fact_table, scorer, weights=None, tau=0.7,
                       trace_metrics=None, receval_enabled=False,
                       receval_infogain=True, agent_hypotheses=None) -> Dict
class MASRoscoeScorer:    def score(fact_table_path, **kwargs) -> Dict

# processing/trace_claims.py
def extract_claims_from_traces(traces_data, scorer=None, llm=None,
                               boilerplate_threshold=0.85, dedup_threshold=0.95) -> dict

# reasoning_eval/trace_metrics.py — Tier 1 trace-direct metrics
def tool_success_rate(interactions) -> dict
def claim_diversity(embeddings) -> float
def cross_agent_similarity(agent_embeddings) -> dict
def information_flow_score(agent_embeddings, agent_order) -> dict
def thinking_output_ratio(interactions) -> dict
def tool_opportunity_score(interactions, embed_fn) -> dict
def tool_opportunity_llm_analysis(embedding_result, llm, ...) -> dict
def compute_trace_metrics(traces_data, scorer=None, agent_claims=None) -> dict

# processing/faiss_filter.py
def get_candidate_pairs(embeddings, tau=0.7) -> List[Tuple[i,j,sim]]
def filter_cross_agent_pairs / filter_intra_agent_pairs
def build_sparse_contradiction_matrix(...) -> np.ndarray

# reasoning_eval/graph_coherence.py
def graph_coherence_score(embeddings, tau=0.7, sigmoid_k=2.0) -> float
def graph_coherence_detail(...) -> dict          # adjacency + Laplacian + Fiedler value

# reasoning_eval/reasoning_graph.py
def reasoning_graph_score(facts, scorer) -> dict    # entailment-graph score

# reasoning_eval/cognitive.py
def compute_pvi_chain(models, facts) -> Dict
def compute_infogain_chain(models, facts, hypothesis) -> Dict
def compute_cognitive_depth(pvi_mean) -> float
def detect_knowledge_dumps(agent, facts, pvi_scores, entailment_score, ...) -> List[Dict]
def compute_receval_for_agent(models, chain, hypothesis="", compute_infogain=True) -> Dict
def compute_global_pipeline_pvi(models, all_facts_chronological) -> Dict
```

### 2.8 Performance Layer — `layers/performance/`

```python
# models.py
@dataclass class SpanTiming         # span_id, kind, agent_name, tool_name, model_name, tokens, status
@dataclass class AgentPerformance   # invocations, durations + p50/p95, tokens, llm_calls, tool_calls
@dataclass class ToolPerformance    # invocations, durations, success/failure, calling_agents
@dataclass class SessionPerformance # span_timings + agent_performances + tool_performances + tokens
@dataclass class PerformanceLayerResult

# parser.py
class PerformanceLayerParser:
    def parse_file(trace_path) -> PerformanceLayerResult
    def parse(trace_data, *, trace_path, agents_traces_path, runtime_monitoring) -> PerformanceLayerResult
    # _resolve_agent_for_child_spans walks parent chains to attribute LLM/TOOL spans to agents

# main.py
def run_performance_layer(trace_file, *, output_dir, run_id,
                          metrics, print_json, runtime_monitoring) -> dict
_METRIC_FUNCTIONS = {latency, throughput, resource_utilization, cost_analysis, scalability}

# pricing.py
def get_pricing() -> dict[str, dict[str, float]]
def estimate_cost(model_name, prompt_tokens, completion_tokens, pricing_table=None) -> float
def extract_cost_from_trace(span) -> float | None    # OpenRouter actual cost

# metrics/
def compute_latency_analysis(performance_layer_result, session_index=0) -> dict   # E2E, per-agent/tool/model,
                                                                                  # critical path, hotspots (μ+σ)
def compute_throughput(performance_layer_result, session_index=0) -> dict         # req/sec, tokens/sec, concurrency
def compute_resource_utilization(performance_layer_result, session_index=0) -> dict # token-intensity classification
def compute_cost_analysis(performance_layer_result, session_index=0, *,
                          pricing_overrides=None) -> dict                          # cost per model/agent
def compute_scalability_analysis(performance_layer_result, *, output_dir,
                                 current_run_id, session_index=0) -> dict          # multi-run regression
```

### 2.9 Top-Level Orchestrator — `run_evaluation.py`

```python
def main():
    # CLI args:
    #   --layer {agents, tools, artifact, performance, all}
    #   --artifact-step {parse, facts, polish, tool_opp, format_compliance, roscoe, code_eval, all}
    #   -t/--trace-file, -f/--fact-table, -o/--output-dir, --run-id
    #   --roscoe-groups, --mas-roscoe, --receval, --receval-no-infogain
    #   --agent-metrics, -m/--model, --tool-opp-model, --fasttext-model
    #   --code-eval-mode {judge, tests, full}, --code-blocks, --code-eval-benchmarks
    #   --no-llm-polish, --performance-metrics
    # Dispatches to:
    #   run_agent_layer / run_tool_layer / run_artifact_layer / run_performance_layer
```

### 2.10 Core Utilities — `core/`

```python
# config.py
class MASEFConfig(BaseModel):                    # Pydantic — loads from YAML + env + CLI
    judge: JudgeConfig; nli: NLIConfig; embedder: EmbedderConfig
    # ... typed config for all provider/model settings
def load_config(path=None) -> MASEFConfig

# registry.py
class MASEFRegistry:                             # Singleton — shared judge/NLI/embedder
    def judge(role=None) -> ChatOpenAI
    def nli -> LazyModel; def embed(...) -> np.ndarray
    def scope(name) -> ContextManager             # VRAM lifecycle
def init_registry(config_path) ; def get_registry() -> MASEFRegistry

# llm.py
@dataclass class LLMConfig:
    model: str; temperature: float; max_tokens: Optional[int]; provider: str
    api_key_env_var: str; base_url: Optional[str]
    extra_headers, extra_body, max_retries, request_timeout
    @classmethod google / openrouter / groq / cerebras / nvidia / artifact / artifact_tool_opp
def get_llm(config: Optional[LLMConfig] = None) -> Union[ChatOpenAI, Any]

# resource_monitor.py
class ResourceMonitor:                              # psutil-based background sampler
    def __init__(interval_ms: int = 500)
    def start() ; def stop() -> dict ; def get_summary() -> dict

# state.py
class BaseAgentState(TypedDict):  messages: Annotated[list, add_messages]; session_id; metadata
class RoutingState(TypedDict)
class ToolCallState(TypedDict)
```

---

## 3. Cross-Cutting Observations (verified against the code)

1. **The repo is layered, not pipelined.** `run_example.py` produces a single trace JSON; `run_evaluation.py` consumes it and dispatches to up to four independent layers (agents, tools, artifact, performance). Each layer has its own `parser.py` + `models.py` + `main.py` + `metrics/`.
2. **OTel is the only tracing surface.** `tracing/config.py` registers a global `TracerProvider` with `SimpleSpanProcessor` (default) → `FileSpanExporter`, plus auto-instruments LangChain via `LangChainInstrumentor`. Examples never call OTel directly — their LangGraph nodes get traced automatically, and the runner attaches registry metadata via `exporter.set_metadata(...)` before shutdown.
3. **The "registry contract" is the only thing examples must implement.** `build_agents_registry / build_tools_registry / build_communication_graph` (plus an optional `setup_database`). The runner uses `inspect.signature` to pass only kwargs each builder declares — adapter pattern.
4. **Reasoning evaluation lives in `layers/artifact/reasoning_eval/`.** `fact_scorer.py` runs sentence-embedding + NLI scoring on the `fact_table.json`; `mas_scorer.py` splits facts per agent and adds inter-agent contradiction + RQS composite; `cognitive.py` adds PVI (T5) + InfoGain (GPT-2-XL) + cognitive depth + knowledge-dump detection. `core/models/model_manager.py` and `core/registry.py` manage VRAM lifecycle (lazy load + explicit unload + scope context manager).
5. **Error / failure analysis is split across layers:**
   - **Agent layer:** `loop_detection`, `coalition_detection`, `message_manipulation`, `plan_adherence`, `upr` (unnecessary path ratio).
   - **Tool layer:** `tft.py` (Tools Failure Taxonomy LLM-as-judge), `knowledge_fidelity`.
   - **Common:** `mast.py` (MAST cross-layer LLM-as-judge with codified failure modes 1.x/2.x/3.x).
   - **Artifact:** `format_compliance`, `hallucination` (ROSCOE-derived), code judge/test/benchmark.
6. **Telemetry consumers all read the same `traces/<...>.json` envelope** (top-level `agents_registry`, `tools_registry`, `communication_graph`, plus session-grouped OTel spans). Each layer parser is format-tolerant (`_parse_otel` vs legacy `_parse_mas`).
7. **`evaluation_output/<example>/`** is the canonical sink — `RunLayout` enforces consistent paths across layers, and `manifest.json` is updated incrementally as layers run.
8. **`dashboard/main.py`** (Streamlit) reads the trace + evaluation JSONs and renders charts/gauges; not in the evaluation hot path.
9. **No tests, no CI config, no pre-commit hooks** present in the repo.

---

## 4. What Phase 2 will need from this skeleton

When you confirm, Phase 2 will turn the above into a plain-text data-flow + C4 L1/L2 description with these actors / containers (already verified to exist in code, no speculation):

- **External actors:** ML Engineer / Researcher (CLI user); Streamlit UI viewer; LLM providers (OpenRouter / OpenAI / Google / Groq / Cerebras / Nvidia); ReCEval Drive (PVI model artifacts); HuggingFace Hub (sentence + NLI models).
- **Containers:**
  - Trace producer: `run_example.py` + `examples/<name>/*` (LangGraph) + `tracing/*` (OTel) + LangChain auto-instrumentation.
  - Trace artifact: `traces/<example>_trace_<ts>.json` (registries + session-grouped spans).
  - Evaluation orchestrator: `run_evaluation.py`.
  - Layer parsers/runners: `layers/{agents,tools,artifact,performance}/main.py`.
  - Metric engines: per-layer `metrics/` dirs (incl. ROSCOE / ReCEval / MAST / TFT).
  - Model manager / cache: `core/models/model_manager.py` + `core/registry.py` (HF + Drive PVI).
  - Output store: `evaluation_output/<example>/`.
  - Dashboard: `dashboard/main.py` (Streamlit).

---

## 5. Action requested

Please confirm:
1. The directory tree above matches your mental model.
2. The class/function skeletons cover the right "core" (you mentioned **reasoning engine**, **metrics calculators**, **telemetry loggers** — I'm treating these as ROSCOE+ReCEval, the per-layer `metrics/` modules + MAST/TFT, and `tracing/` respectively. Tell me if any other module should be promoted to "core").
3. Whether anything is missing or mis-scoped (e.g. should `consensus_council` be excluded? should `dashboard.py` be in scope for documentation? should the trace JSON envelope itself be treated as a documented data contract?).

Once approved, I'll start Phase 2 (text-only data-flow + C4 L1/L2).
