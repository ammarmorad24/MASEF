# Artifact Layer — Full Pipeline

> End-to-end flow from raw MAS trace to scored evaluation outputs.

---

## Pipeline Overview

```
Raw Trace JSON
     │
     ▼
┌─────────────────────────────────────────────┐
│  Stage 1: PARSE                             │
│  parser.py → artifact_layer_traces.json     │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│  Stage 2: FACT EXTRACTION                   │
│  trace_claims.py → fact_table.json          │
└─────────────────┬───────────────────────────┘
                  │
          ┌───────┼───────────┐
          ▼       ▼           ▼
┌────────────┐ ┌──────────┐ ┌──────────────┐
│ Stage 3a:  │ │Stage 3b: │ │ Stage 3c:    │
│ FORMAT     │ │TOOL OPP  │ │ CODE EVAL    │
│ COMPLIANCE │ │ANALYSIS  │ │ (optional)   │
└─────┬──────┘ └────┬─────┘ └──────┬───────┘
      │             │              │
      └──────┬──────┘──────────────┘
             ▼
┌─────────────────────────────────────────────┐
│  Stage 4: REASONING METRICS (SCORING)       │
│  fact_scorer.py + mas_scorer.py + cognitive  │
│  → artifact_scores.json                     │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────┐
│  Stage 5: SCORING REPORTS                   │
│  scoring_report.py                          │
│  → artifact_per_agent_scoring.json          │
│  → artifact_mas_scoring.json                │
└─────────────────────────────────────────────┘
```

---

## Stage 1: Parse — Trace → Structured Interactions

**Entry:** `main.py:parse_artifact_trace()` → `parser.py:ArtifactLayerParser`

**Input:** Raw trace JSON (OpenTelemetry or custom MAS format)

**What it does:**

1. **Detect format** — checks for `sessions` key (OTel) or `spans[].span_kind` (MAS)
2. **Build registries** — collects known agent names and tool names from `agents_registry` and `tools_registry` in the trace
3. **Extract system prompts** — pulls each agent's system prompt for downstream compliance/boilerplate checks
4. **Parse spans into interactions** — for each span:
   - **TOOL spans** → `tool_call` interaction (input args + output result)
   - **LLM spans** → `agent_response` interaction (messages in + final text out, thinking separated)
   - **CHAIN spans** → `agent_response` (only if no LLM/TOOL children, and not internal routing)
5. **Smart linking** — tracks `context_tools` (which tool outputs preceded each agent response) and builds a `cross_link_index` mapping `span_id → {type, source, step}`
6. **Deduplication** — merges adjacent interactions with identical outputs (parallel instrumentation artifacts)
7. **Name resolution** — walks parent span chain to resolve model-level sources (`gpt-4o`, `gemini`) to their owning agent name

**Output:** `artifact_layer_traces.json`

```json
{
  "layer": "artifact",
  "framework_name": "...",
  "trace_format": "otel | mas",
  "system_prompts": { "agent_name": "prompt text" },
  "cross_link_index": { "span_id": { "type": "...", "source": "...", "step": N } },
  "sessions": [
    {
      "session_id": "...",
      "input_query": "...",
      "final_output": "...",
      "interactions": [
        {
          "step": 1,
          "interaction_type": "tool_call | agent_response",
          "source": "tool:search | agent:Researcher",
          "input_text": "...",
          "output_text": "...",
          "thinking_text": "...",
          "context_tools": ["Tool Result (tool:search): ..."],
          "span_id": "...",
          "parent_span_id": "..."
        }
      ]
    }
  ]
}
```

**Key data model:** `ArtifactInteraction` → `SessionArtifactView` → `ArtifactLayerResult` (defined in `models.py`)

---

## Stage 2: Fact Extraction — Interactions → Claims

**Entry:** `main.py:generate_fact_table()` → `trace_claims.py:extract_claims_from_traces()`

**Input:** `artifact_layer_traces.json`

**What it does (deterministic pipeline):**

1. **Parse interactions into sentences**
   - For each `agent_response`: sentence-split `thinking_text` + `output_text`
   - For each `tool_call`: capture raw output as a ground-truth claim
   - For system prompts: sentence-split into system facts
   - Agent→tool attribution via `cross_link_index` + parent span resolution

2. **Filter boilerplate** (embedding similarity)
   - Embed system prompt sentences + conversational anchors ("Let me pass this to the next agent", etc.)
   - Embed each agent sentence
   - Remove agent sentences with cosine similarity > 0.85 to any filter sentence
   - Also regex-filters turn-routing patterns ("@Agent, do you have...")

3. **Deduplicate** (embedding similarity)
   - Within each agent: remove near-duplicate sentences (cosine > 0.95)
   - Keeps first occurrence

4. **LLM Polish** (optional, `--no-llm-polish` to skip)
   - Code blocks → pseudocode descriptions
   - Compound sentences → atomic claims
   - Sent in chunks of 20 claims to the LLM

5. **Assemble fact table**
   - Three fact types: `system_facts` (step=-1), `agent_facts`, `tool_facts`
   - Temporal ordering: system facts first, then agent+tool interleaved by step number
   - Each fact gets a `fact_id` (grouped by origin)

**Output:** `fact_table.json`

```json
{
  "extraction_mode": "trace_direct",
  "extraction_model": "deterministic | deterministic+llm_polish",
  "summary": {
    "total_facts": 43,
    "agent_facts_count": 36,
    "tool_facts_count": 1,
    "system_facts_count": 6,
    "pre_filter_count": 29,
    "post_boilerplate_count": 21,
    "post_dedup_count": 21,
    "final_count": 21
  },
  "agent_facts": [
    { "claim": "...", "agent": "Researcher", "step": 3, "fact_id": 7 }
  ],
  "tool_facts": [
    { "claim": "...", "agent": "Researcher", "tool_name": "search", "step": 4, "fact_id": 8 }
  ],
  "system_facts": [
    { "claim": "...", "agent": "Researcher", "step": -1, "fact_id": 1 }
  ],
  "all_facts": [ "...chronologically ordered union..." ]
}
```

---

## Stage 3a: Format Compliance

**Entry:** `main.py:run_format_compliance()` → `format_compliance.py:FormatComplianceMetric`

**Input:** `artifact_layer_traces.json`

**What it does:**

1. Mine system prompts for format directives (JSON schema, XML, controlled vocabulary, markdown)
2. For each agent with directives, check every `agent_response` output against its constraints
3. Track violations with severity levels

**Output:** `format_compliance.json`

```json
{
  "overall_compliance_rate": 0.0,
  "directives_found": 0,
  "total_constrained_outputs": 0,
  "violations": [],
  "per_agent_compliance": {}
}
```

---

## Stage 3b: Tool Opportunity Analysis

**Entry:** `main.py:run_tool_opp_step()` → `trace_metrics.py:tool_opportunity_score()` + LLM refinement

**Input:** `artifact_layer_traces.json`

**What it does:**

1. Scan agent `thinking_text` for phrases suggesting a tool should have been used
2. Embedding-based candidate detection
3. LLM confirmation pass to filter false positives
4. Score: 1.0 = no missed opportunities

**Output:** `tool_opportunity.json`

```json
{
  "score": 1.0,
  "total_thinking_steps": 0,
  "missed_opportunities": [],
  "llm_confirmed_opportunities": []
}
```

---

## Stage 3c: Code Evaluation (optional, `--code-eval`)

**Entry:** `main.py:run_code_eval()` → `code_eval/base.py:CodeEvaluator`

**Input:** `artifact_layer_traces.json` + optionally `fact_table.json` for code↔fact linking

**What it does:**

1. Extract code blocks from agent outputs (fenced code blocks)
2. Link code blocks to fact_ids where possible
3. Evaluate via judge mode (LLM rates quality) and/or test mode (generate + run tests)

**Output:** `artifact_code_eval.json`

---

## Stage 4: Reasoning Metrics (Scoring)

**Entry:** `main.py:run_artifact_metrics()` → `fact_scorer.py:FactScorer` + `mas_scorer.py`

**Input:** `fact_table.json` + `artifact_layer_traces.json`

This is the core evaluation engine. It operates in two tiers:

### Tier 1: Trace-Direct Metrics (no NLI, pure embeddings)

Computed in `trace_metrics.py:compute_trace_metrics()`:

| Metric | Description |
|--------|-------------|
| `tool_success_rate` | Fraction of tool calls that succeeded (regex pattern matching) |
| `tool_opportunity` | Absence of missed tool calls in thinking steps |
| `claim_diversity` | Semantic diversity per agent (1 − mean pairwise cosine) |
| `cross_agent_similarity` / `echo_chamber_score` | Cross-agent output copying detection |
| `thinking_output_ratio` | Proportion of thinking vs output text |
| `information_flow` | How much each agent builds on prior agents' work |

### Tier 2: NLI-Based Metrics

Computed in `fact_scorer.py` (semantic) and `mas_scorer.py` (MAS-level):

**Semantic scores** (agent claims vs tool ground-truth):

| Metric | Description |
|--------|-------------|
| `faithfulness` | Agent claims aligned to context (tool outputs) |
| `repetition_step` / `mas_loop_detection` | Self-repetition within agent's claims |
| `informativeness_step` | Bidirectional alignment agent↔context |
| `informativeness_chain` | Whole-chain embedding alignment |

**MAS Intra-Agent scores** (per agent):

| Metric | Description |
|--------|-------------|
| `consistency` | Agent↔tool alignment × non-contradiction (NLI) |
| `compliance` | Agent claims vs system prompt (non-contradiction) |
| `feasibility` | Tool outputs vs system constraints (tool-agents only) |
| `conclusion_groundedness` | Final answer supported by own prior reasoning |
| `graph_coherence` / `entailment_graph_score` | Entailment-DAG longest-path (NLI) |

**MAS Inter-Agent scores** (across agents):

| Metric | Description |
|--------|-------------|
| `inter_agent_coherence` | Cross-agent contradiction rate via FAISS+NLI |
| `global_reasoning` / `entailment_global_score` | Entailment-DAG across all agents |
| `information_flow` | Sequential agent build-up |
| `echo_chamber_score` | Absence of cross-agent copying |

### Tier 3: Cognitive Metrics

Computed in `cognitive.py`:

| Metric | Description |
|--------|-------------|
| `full_pvi` | Pointwise V-Information — how much premises inform conclusions |
| `infogain_mean` | Mean information gain per reasoning step |
| `cognitive_depth` | PVI mapped via sigmoid to [0,1] |
| `knowledge_dumps` | Facts with high info content but poor logical connection |

### Composite Scores

| Metric | Formula |
|--------|---------|
| `agent_reasoning_score` | Mean of per-agent calibrated metrics |
| `reasoning_quality_score` (RQS) | Weighted: 0.35·PVI + 0.25·InfoGain + 0.25·Groundedness + 0.15·Consistency |
| `intra_agent_quality` | Mean per-agent weighted score |
| `inter_agent_quality` | 0.35·coherence + 0.25·flow + 0.20·echo + 0.20·global_reasoning |
| `mas_combined_score` | Weighted blend of intra + inter |

**Output:** `artifact_scores.json`

```json
{
  "scores": {
    "mas_combined_score": 0.539,
    "mas_consistency": 0.490,
    "mas_compliance": 0.752,
    "mas_cognitive_depth": 0.792,
    "mas_reasoning_quality_score": 0.642,
    "mas_inter_agent_coherence": 0.811,
    "mas_information_flow": 0.864,
    "..."
  },
  "scores_progressive": { "metric_name": [0.1, 0.3, 0.5, "...cumulative"] },
  "mas_detail": {
    "per_agent_weighted": { "agent_name": { "consistency": 0.49, "..." } },
    "inter_agent": { "..." },
    "cognitive": { "per_agent": { "agent_name": { "full_pvi": {}, "infogain": {} } } }
  }
}
```

---

## Stage 5: Scoring Reports

**Entry:** `scoring_report.py:build_per_agent_report()` + `build_mas_report()`

**Input:** `artifact_scores.json` results + `format_compliance.json` + trace metrics

**What it does:**

Takes the raw numeric scores and annotates each metric with:
- `score`: the numeric value (rounded to 4 decimals)
- `summary`: one-sentence explanation of what the metric measures
- `flag`: calibrated quality band (`excellent` / `good` / `moderate` / `warning` / `critical`)

Flag bands are per-metric with different profiles:
- **Strict** (compliance, feasibility): excellent ≥ 0.98, critical < 0.60
- **Composite** (consistency, groundedness): excellent ≥ 0.55, critical < 0.12
- **Entailment** (reasoning_graph): excellent ≥ 0.50, critical < 0.12
- **Diversity** (claim_diversity, flow): excellent ≥ 0.60, critical < 0.18

**Output 1:** `artifact_per_agent_scoring.json`

```json
{
  "level": "per_agent",
  "scope": "reference-free reasoning quality; not factual correctness",
  "agents": {
    "Researcher": {
      "agent_reasoning_score": { "score": 0.45, "flag": "moderate", "summary": "..." },
      "metrics": {
        "consistency": { "score": 0.49, "flag": "good", "summary": "..." },
        "compliance": { "score": 0.75, "flag": "moderate", "summary": "..." },
        "cognitive_depth": { "score": 0.79, "flag": "excellent", "summary": "..." },
        "..."
      }
    }
  }
}
```

**Output 2:** `artifact_mas_scoring.json`

```json
{
  "level": "mas",
  "headline": {
    "mas_combined_score": { "score": 0.54, "flag": "good", "summary": "..." },
    "intra_agent_quality": { "score": 0.56, "flag": "good", "summary": "..." },
    "inter_agent_quality": { "score": 0.58, "flag": "good", "summary": "..." }
  },
  "metrics": {
    "inter_agent_coherence": { "score": 0.81, "flag": "moderate", "summary": "..." },
    "echo_chamber_score": { "score": 0.85, "flag": "excellent", "summary": "..." },
    "..."
  },
  "aggregates": {
    "consistency": { "score": 0.49, "flag": "good", "summary": "..." },
    "..."
  }
}
```

---

## Output Directory Layout

For a trace run `mmlu_trace_1`:

```
evaluation_output/mmlu_batch_results/mmlu_trace_1/
├── trace_info.json                  # run metadata (name, source trace, timestamp)
├── manifest.json                    # paths to all generated files
├── artifact_layer_traces.json       # Stage 1: parsed interactions
├── fact_table.json                  # Stage 2: extracted claims
├── format_compliance.json           # Stage 3a: format directive compliance
├── tool_opportunity.json            # Stage 3b: missed tool call analysis
├── artifact_scores.json             # Stage 4: raw metric scores
├── artifact_per_agent_scoring.json  # Stage 5: annotated per-agent report
└── artifact_mas_scoring.json        # Stage 5: annotated MAS-level report
```

---

## CLI Usage

```bash
# Full pipeline (all stages)
python -m layers.artifact.main all --trace path/to/trace.json

# Individual steps
python -m layers.artifact.main parse   --trace path/to/trace.json
python -m layers.artifact.main facts   --trace path/to/trace.json
python -m layers.artifact.main scores  --fact-table path/to/fact_table.json

# Options
python -m layers.artifact.main all --trace trace.json --no-llm-polish   # fully deterministic
python -m layers.artifact.main all --trace trace.json --code-eval       # include code evaluation
python -m layers.artifact.main all --trace trace.json -m gpt-4o         # specify LLM model
```
