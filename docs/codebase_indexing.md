# MASEF — Codebase Indexing

## Entry Points
- `run_example.py` — runs MAS examples (call_center, research_team, consensus_council) with OTel tracing → trace JSON
- `run_evaluation.py` — unified eval CLI: `--layer {agents,tools,artifact,performance,all}` on a trace JSON
- `dashboard/main.py` — Streamlit multi-stage wizard (upload → validate → configure → run → results)

## Core (`core/`)
- `config.py` — Pydantic `MASEFConfig`, loads from YAML + env + CLI
- `registry.py` — `MASEFRegistry` singleton: judge LLM, NLI, embedder, PVI/InfoGain models. VRAM lifecycle via `scope()`
- `llm.py` — `LLMConfig` + `get_llm()` factory. Providers: nvidia, openrouter, google, groq, cerebras, openai, vllm, ollama
- `models/model_manager.py` — lazy-loads BGE-large, DeBERTa-NLI, T5-large×2 (PVI), GPT-2-XL (InfoGain)
- `resource_monitor.py` — psutil background thread: CPU%, memory, GPU

## Tracing (`tracing/`)
- `schemas.py` — `SpanRecord` + `OpenInferenceAttributes` + `TraceSession`
- `exporters.py` — `FileSpanExporter` writes OTel spans → JSON with metadata injection
- `config.py` — `setup_tracing()` with OpenInference instrumentor

## Layer 1: Agent (`layers/agents/`)
- Parser: `AgentLayerParser` → `AgentLayerResult` (profiles, invocations, communication graph)
- **7 metrics:**
  1. `loop_detection.py` — cyclic handoff patterns, parallel groups, fan-in/out, ReAct loops
  2. `upr.py` — Unnecessary Path Ratio (GEMMAS paper). FastText/gensim cosine sim. `nx.all_simple_paths`
  3. `network_influence.py` — degree/betweenness/closeness centrality, broadcast_influence, topology classification
  4. `plan_adherence.py` — declared vs runtime edge traversal. `adherence_score = traversed/required`
  5. `coalition_detection.py` — private channels, SCCs, information asymmetry (Gini), structural advantage
  6. `message_manipulation.py` — cross-layer (Tool+Agent). N-gram containment fidelity, error transparency
  7. `information_diversity.py` — GEMMAS paper. TF-IDF + sentence-transformer weighted diversity
- `td_credit.py` — TD(λ) credit assignment (listed in structure, implementation status unclear)

## Layer 2: Tool (`layers/tools/`)
- Parser: `ToolLayerParser` → `ToolLayerResult` (profiles, invocations, `AgentPrivateKnowledge`)
- **Metrics:**
  1. `tft.py` — Tool Failure Taxonomy: T1.1 Loud (rule), T1.2 Silent (rule), T1.3 Partial (rule), T2.1 Semantic (embedding), T2.2 Stale (LLM), T3.1 Param Hallucination (LLM), T3.2 Misselection (LLM)
  2. `knowledge_fidelity.py` — cross-layer. Chunked semantic alignment, random-baseline calibration, terminal agent weighting

## Layer 3: Artifact (`layers/artifact/`)
- Sub-steps: `parse, facts, polish, tool_opp, format_compliance, scores, code_eval, reasoning, all`
- **Processing:** `processing/trace_claims.py` — deterministic sentence splitting + embedding dedup + optional LLM polish. `processing/faiss_filter.py` — FAISS ANN pre-filtering for O(N log N) NLI
- **Semantic scores** (`reasoning_eval/fact_scorer.py`): faithfulness, repetition_step, informativeness_step, informativeness_chain. Models: BGE-large embeddings
- **Inference scores** (`fact_scorer.py`): discourse_representation, coherence_step_vs_step. Model: DeBERTa-NLI
- **MAS scores** (`reasoning_eval/mas_scorer.py`):
  - Intra-agent: consistency (alignment×non_contradiction), compliance, feasibility, graph_coherence (entailment graph longest path)
  - Inter-agent: inter_agent_coherence (FAISS+NLI contradiction rate)
  - conclusion_groundedness (reference-free, last fact vs premises)
  - `mas_combined_score` = intra(0.75) + inter_coherence(0.15) + global_reasoning(0.10)
- **Cognitive** (`reasoning_eval/cognitive.py`): PVI (T5-large×2), InfoGain (GPT-2-XL), reasoning_depth, knowledge_dump_detection
- **RQS** (`mas_scorer.py`): 0.35×sigmoid(pvi) + 0.25×sigmoid(infogain) + 0.25×groundedness + 0.15×consistency
- **Trace metrics** (`reasoning_eval/trace_metrics.py`): tool_success_rate, claim_diversity, echo_chamber_score, information_flow, thinking_output_ratio, tool_opportunity
- **Format compliance** (`reasoning_eval/format_compliance.py`): JSON/XML/markdown/vocab directive validation
- **Code eval** (`code_eval/base.py`): LLM-as-judge (syntax/logic/quality/correctness), test generation+execution, static benchmarks (cyclomatic, security)
- **Graph coherence** (`reasoning_eval/graph_coherence.py`): Fiedler value of fact similarity Laplacian (standalone, not used in MAS pipeline)

## Layer 4: Performance (`layers/performance/`)
- Parser: `PerformanceLayerParser` → span timing, token usage, model attribution
- **5 metrics:** latency (critical path, hotspots), throughput (tokens/sec, concurrency), resource_utilization (trace-based or psutil), cost_analysis (token costs per model/agent), scalability (cross-run regression)
- `pricing.py` — model pricing table for cost estimation

## Cross-Layer
- `layers/common/mast.py` — MAST LLM-as-a-Judge cross-layer evaluation
- `layers/common/output_layout.py` — `RunLayout`, `ensure_run_layout()`, manifest management

## Examples (`examples/`)
- `call_center/` — triage → billing/tech_support routing. SQLite. 3 agents, 2 tools
- `research_team/` — orchestrator → parallel researchers → writer → critic loop → db_saver. 6 agents, 3 tools
- `consensus_council/` — multi-agent debate and voting. 6 agents, 3 tools

## Analysis (`analysis/`)
- `load_data.py` — merges 100 MMLU MASEF scores + MAST annotations → trace_level.csv + agent_level.csv
- `run_analysis.py` — 6 analyses: distributions, discrimination (Cohen's d), localization, correlation, informativeness, case studies → 25 plots + 12 tables + summary.md

## Model Inventory
| Model | HuggingFace ID | Usage |
|-------|---------------|-------|
| Embedder | `BAAI/bge-large-en-v1.5` | All embedding metrics, FAISS |
| NLI | `cross-encoder/nli-deberta-v3-large` | Consistency, compliance, coherence, inter-agent |
| PVI (×2) | Fine-tuned T5-large (Google Drive) | Pointwise V-Information |
| InfoGain | `gpt2-xl` | Information gain |
| IDS embedder | `all-MiniLM-L6-v2` | Information diversity |
| Judge LLM | Configurable (default: z-ai/glm4.7) | Fact polish, TFT, code eval, MAST |

## Configs (`configs/`)
- `default.yaml` — nvidia provider, z-ai/glm4.7 judge
- `openrouter.yaml`, `cerebras.yaml` — alternative providers
