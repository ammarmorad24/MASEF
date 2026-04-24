# ROSCOE Metrics: Unsupervised Reasoning Evaluation for Multi-Agent Systems

This document provides a complete technical reference for the ROSCOE scoring module (`layers/artifact/roscoe/`). It covers the architectural design, mathematical formulations, input/output schemas, and implementation details. All formulas correspond directly to the source code and are suitable for citation in a research paper.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Module Architecture](#2-module-architecture)
3. [Pretrained Models](#3-pretrained-models)
4. [Input: Fact Table Schema](#4-input-fact-table-schema)
5. [Mathematical Primitives](#5-mathematical-primitives)
6. [Base ROSCOE Metrics](#6-base-roscoe-metrics)
7. [Multi-Agent System (MAS) Extensions](#7-multi-agent-system-mas-extensions)
8. [Context Resolution Strategy](#8-context-resolution-strategy)
9. [Output: ROSCOE JSON Schema](#9-output-roscoe-json-schema)
10. [End-to-End Scoring Pipeline](#10-end-to-end-scoring-pipeline)
11. [Implementation Details](#11-implementation-details)
12. [API Reference](#12-api-reference)

---

## 1. Overview

ROSCOE (Reasoning Output Scoring via Chain-Of-thought Evaluation) is an unsupervised, reference-free evaluation framework originally proposed by Golovneva et al. (2023) for assessing the quality of chain-of-thought reasoning. Our implementation adapts and extends ROSCOE to evaluate Multi-Agent Systems (MAS), where multiple LLM-based agents collaborate through tool use, message passing, and role-based delegation.

The module answers three core questions:

1. **Are agent claims grounded in evidence?** Semantic alignment between what agents say and what tools return.
2. **Is the reasoning internally consistent?** Logical coherence across the agent's own reasoning steps and absence of self-contradiction.
3. **Do agents follow their assigned roles?** Compliance of each agent with its system prompt constraints and mission.

All metrics are computed without human-written reference answers. The evaluation relies on two pretrained models: a sentence embedding model for semantic similarity and a Natural Language Inference (NLI) model for logical entailment and contradiction detection.

### Key Properties

- **Unsupervised**: No gold-standard references required.
- **Decomposed**: The evaluation separates semantic fidelity, logical consistency, and role compliance into independent, interpretable scores.
- **Agent-granular**: MAS extensions attribute scores to individual agents, enabling per-agent diagnostics.
- **Fact-based**: All evaluation operates over extracted atomic fact claims, not raw text, enabling fine-grained measurement.

---

## 2. Module Architecture

```
layers/artifact/roscoe/
  __init__.py        # Public API: exports RoscoeFactScorer, MASRoscoeScorer
  models.py          # ModelManager: lazy-loading of embedding and NLI models
  base.py            # RoscoeFactScorer: 6 base ROSCOE metrics
  mas.py             # MAS extensions: per-agent consistency, compliance, feasibility
```

### Component Responsibilities

| Component | Class / Function | Role |
|-----------|-----------------|------|
| `models.py` | `ModelManager` | Lazy-loads and caches the sentence transformer and NLI model. Handles device placement (CPU/CUDA) and FP16 precision. |
| `base.py` | `FactChain` | Data container for a list of fact-claim strings with cached sentence-level and whole-chain embeddings. |
| `base.py` | `RoscoeFactScorer` | Computes 4 semantic metrics and 2 inference metrics over a pair of fact chains (agent claims vs. tool context). Orchestrates MAS scoring when requested. |
| `mas.py` | `AgentFactChain` | Data container binding a single agent's facts to its tool context and system prompt constraints. |
| `mas.py` | `build_agent_fact_chains` | Parses the fact table into per-agent chains with 1-to-1 tool mapping and cumulative upstream context resolution. |
| `mas.py` | `compute_mas_roscoe` | Computes per-agent consistency, compliance, and feasibility, then aggregates into system-wide averages. |
| `mas.py` | `MASRoscoeScorer` | Convenience wrapper that instantiates `RoscoeFactScorer` and delegates scoring. |

### Dependency Graph

```
RoscoeFactScorer
  --> ModelManager (lazy model loading)
  --> FactChain (embedding cache)
  --> compute_mas_roscoe (optional, when mas_score_groups is set)
        --> build_agent_fact_chains (fact table decomposition)
        --> RoscoeFactScorer._compute_semantic (reused for per-agent faithfulness)
        --> RoscoeFactScorer._max_contradiction (reused for per-agent NLI)
```

---

## 3. Pretrained Models

### 3.1. Sentence Embedding Model

| Property | Value |
|----------|-------|
| Model | `BAAI/bge-large-en-v1.5` |
| Dimensions | 1024 |
| Architecture | BERT-large based |
| Purpose | Encodes fact-claim strings into dense vectors for cosine similarity |
| Precision | FP16 on CUDA, FP32 on CPU |

The model is accessed via the `SentenceTransformer` library. All embeddings are L2-normalized after encoding (source: `base.py`, lines 112-113).

### 3.2. Natural Language Inference (NLI) Model

| Property | Value |
|----------|-------|
| Model | `cross-encoder/nli-deberta-v3-large` |
| Architecture | DeBERTa-v3-large fine-tuned on SNLI + MultiNLI |
| Output labels | `entailment`, `neutral`, `contradiction` |
| Purpose | Classifies premise-hypothesis pairs for logical contradiction detection |
| Precision | FP16 on CUDA, FP32 on CPU |

The contradiction label index is dynamically resolved from `model.config.label2id` at runtime, falling back to index 2 for standard 3-label NLI models (source: `models.py`, lines 68-77).

### 3.3. Lazy Loading

Both models are loaded on first use and cached for the lifetime of the `ModelManager` instance. This avoids loading the NLI model when only semantic scores are requested, and vice versa.

---

## 4. Input: Fact Table Schema

The scorer operates over a **fact table**: a JSON object containing atomic fact claims extracted from a multi-agent execution trace. The fact table is produced by the upstream fact extraction pipeline (`layers/artifact/fact_extraction/`).

### 4.1. Top-Level Structure

```json
{
  "run_id": "string",
  "task": "string",
  "generated_at": "ISO-8601 timestamp",
  "trace_format": "otel",
  "extraction_mode": "llm",
  "extraction_model": "model-name",
  "summary": { ... },
  "tool_facts": [ ... ],
  "agent_facts": [ ... ],
  "system_facts": [ ... ]
}
```

### 4.2. Fact Object Schema

Each fact in `tool_facts`, `agent_facts`, and `system_facts` follows the same structure:

| Field | Type | Description |
|-------|------|-------------|
| `fact_id` | `int` | Unique identifier within the fact table |
| `claim` | `string` | The atomic fact-claim text used in scoring |
| `source` | `string` | Origin identifier (e.g., `"search_web"`, `"orchestrator"`, `"global"`) |
| `source_type` | `string` | Typed origin in the format `"tool:{name}"`, `"agent:{name}"`, or `"system:{name}"` |
| `confidence` | `string` | Extraction confidence: `"direct"`, `"inferred"`, or `"ambiguous"` |
| `step` | `int` | The interaction step in the trace where this fact originated |
| `agent` | `string` | The agent or tool name that owns this fact |
| `span_id` | `string` | OpenTelemetry span ID for cross-layer linking |
| `tool_opportunity_flag` | `bool` | Whether the agent could have used a tool to verify this claim but did not |

### 4.3. Fact Categories

- **`tool_facts`**: Claims extracted from tool outputs (API responses, search results, database queries). These serve as the ground truth for faithfulness evaluation.
- **`agent_facts`**: Claims extracted from agent reasoning and outputs (LLM-generated text). These are the hypotheses being evaluated.
- **`system_facts`**: Claims extracted from system prompts and role definitions. These define the constraints against which compliance is measured.

---

## 5. Mathematical Primitives

Three foundational operations underpin all metrics. Notation: let $\mathbf{v}$ denote an L2-normalized embedding vector, and $E(\cdot)$ denote the sentence embedding function.

### 5.1. Scaled Cosine Similarity

Standard cosine similarity produces values in $[-1, 1]$. We rescale to $[0, 1]$ for interpretability:

$$
\text{Sim}(\mathbf{v}_1, \mathbf{v}_2) = \frac{1 + \cos(\mathbf{v}_1, \mathbf{v}_2)}{2}
$$

where $\cos(\mathbf{v}_1, \mathbf{v}_2) = \frac{\mathbf{v}_1 \cdot \mathbf{v}_2}{\|\mathbf{v}_1\| \|\mathbf{v}_2\| + \epsilon}$ with $\epsilon = 10^{-10}$.

*Source: `base.py`, `_cosine_similarity_scaled`, line 26.*

### 5.2. Embedding Alignment

Given two sets of sentences represented as embedding matrices $H$ (hypotheses) and $R$ (references), alignment finds the best-matching reference for each hypothesis:

$$
\text{Align}(h, R) = \max_{r \in R} \text{Sim}(E(h), E(r))
$$

The operation produces a vector of per-hypothesis alignment scores. The full alignment from $H$ to $R$ is:

$$
\text{Align}(H, R) = \left[ \max_{r \in R} \text{Sim}(E(h_i), E(r)) \right]_{i=1}^{|H|}
$$

Implementation uses vectorized matrix multiplication: the cosine similarity matrix $S = \hat{H} \hat{R}^T$ (where $\hat{\cdot}$ denotes L2-normalized rows) is computed in a single operation, then row-wise max is taken.

*Source: `base.py`, `_embedding_alignment`, lines 31-46.*

### 5.3. NLI Contradiction Score

For a set of premises $P$ and hypotheses $H$, the NLI model produces a 3-class probability distribution (entailment, neutral, contradiction) for each $(p, h)$ pair. The maximum contradiction probability for a hypothesis $h$ across all premises is:

$$
\text{MaxContra}(h, P) = \max_{p \in P} \Pr(\text{contradiction} \mid p, h)
$$

Implementation computes all $(|P| \times |H|)$ pairs via the Cartesian product, processes them through the NLI model in configurable batches (default: 256), reshapes the result into a $|P| \times |H|$ matrix, and takes the column-wise maximum.

*Source: `base.py`, `_max_contradiction`, lines 150-160.*

---

## 6. Base ROSCOE Metrics

The base scorer computes 6 metrics organized into two groups. All metrics operate over a **hypothesis chain** $H$ (agent facts) and a **context chain** $R$ (tool facts).

### Score Groups

| Group | Metrics | Models Used |
|-------|---------|-------------|
| `semantic` | `faithfulness`, `informativeness_step`, `informativeness_chain`, `repetition_step` | Sentence Transformer only |
| `inference` | `discourse_representation`, `coherence_step_vs_step` | NLI model only |

### 6.1. Faithfulness

Measures how well each agent claim is grounded in tool evidence.

$$
\text{faithfulness} = \frac{1}{|H|} \sum_{h \in H} \text{Align}(h, R)
$$

- **Range**: $[0, 1]$, where 1 means every agent claim has a near-identical tool fact.
- **Interpretation**: Low faithfulness indicates hallucination or unsupported claims.

*Source: `base.py`, line 181.*

### 6.2. Informativeness (Step-Level)

Measures bidirectional information overlap between agent claims and tool facts at the step level.

$$
\text{informativeness\_step} = \frac{\overline{\text{Align}(H, R)} + \overline{\text{Align}(R, H)}}{2}
$$

where $\overline{\text{Align}(H, R)}$ is the arithmetic mean of per-hypothesis alignment scores.

- **Range**: $[0, 1]$.
- **Interpretation**: The first term (precision) captures how grounded agents are; the second term (recall) captures how much tool information is utilized. The average balances both.

*Source: `base.py`, lines 182-183.*

### 6.3. Informativeness (Chain-Level)

Evaluates holistic semantic similarity between the entire agent narrative and the entire tool context as single documents.

$$
\text{informativeness\_chain} = \text{Sim}\left(E\left(\bigoplus_{h \in H} h\right),\; E\left(\bigoplus_{r \in R} r\right)\right)
$$

where $\bigoplus$ denotes string concatenation with `". "` as delimiter.

- **Range**: $[0, 1]$.
- **Interpretation**: Captures thematic alignment that step-level metrics may miss when individual sentences rephrase rather than repeat.

*Source: `base.py`, lines 184-185.*

### 6.4. Repetition (Step-Level)

Penalizes redundant reasoning steps. For each step $h_i$ (where $i > 0$), it finds the maximum similarity with all preceding steps:

$$
\text{RepMax}_i = \max_{j < i} \text{Sim}(E(h_i), E(h_j))
$$

$$
\text{repetition\_step} = 1.0 - \frac{1}{|H| - 1} \sum_{i=1}^{|H|-1} \text{RepMax}_i
$$

- **Range**: $[0, 1]$, where 1 means every step is unique.
- **Interpretation**: Low values indicate the agent is restating the same information across steps.
- **Edge case**: Returns 1.0 when $|H| \leq 1$.

*Source: `base.py`, lines 162-168 (repetition mean), line 187 (inversion).*

### 6.5. Discourse Representation

An NLI-based metric measuring the absence of logical contradiction between tool evidence and agent claims.

$$
\text{discourse\_representation} = 1.0 - \frac{1}{|H|} \sum_{h \in H} \text{MaxContra}(h, R)
$$

- **Range**: $[0, 1]$, where 1 means no agent claim contradicts any tool fact.
- **Interpretation**: Unlike faithfulness (semantic proximity), this captures logical inconsistency even when surface similarity is high.

*Source: `base.py`, lines 193-195.*

### 6.6. Coherence (Step vs. Step)

Measures the internal logical consistency of the agent's own reasoning chain.

$$
\text{coherence\_step\_vs\_step} = 1.0 - \frac{1}{|H|} \sum_{i=1}^{|H|} \left( \max_{j \neq i} \Pr(\text{contradiction} \mid h_j, h_i) \right)
$$

The full $|H| \times |H|$ NLI contradiction matrix is computed. The diagonal (self-contradiction) is masked by setting it to $-1.0$ before taking the column-wise maximum.

- **Range**: $[0, 1]$, where 1 means no reasoning step contradicts any other.
- **Interpretation**: Detects cases where an agent asserts $X$ in one step and $\neg X$ in another.
- **Edge case**: Returns 1.0 when $|H| \leq 1$.

*Source: `base.py`, lines 196-206.*

---

## 7. Multi-Agent System (MAS) Extensions

When `mas_score_groups` is enabled, the scorer decomposes the global fact table into per-agent fact chains and computes three additional metrics per agent.

### 7.1. Per-Agent Fact Chain Construction

The function `build_agent_fact_chains` (source: `mas.py`, lines 38-112) partitions the fact table as follows:

1. **Agent facts** ($A_k$): Grouped by agent name, extracted from `source_type` (format `"agent:{name}"`).
2. **Tool facts** ($T_k$): Grouped by the `agent` field on each tool fact, establishing a **strict 1-to-1 mapping** between tools and the agent that invoked them.
3. **System facts** ($S_k$): Agent-specific constraints merged with global system facts (`source = "global"`).
4. **Chronological ordering**: Agents are sorted by their earliest `step` value.

### 7.2. Context Resolution

Each agent's grounding context is resolved using the following strategy:

- **If the agent called tools**: Its context $T_k$ consists of **only** the tool facts from tools it invoked (strict 1-to-1 mapping).
- **If the agent did not call tools** (e.g., a Writer or Critic agent): Its context consists of the **cumulative upstream agent facts** from all agents that acted before it in the execution order.
- **Fallback**: If neither tool facts nor upstream facts exist, an empty placeholder is used.

This design ensures that:
- Tool-calling agents are judged against their own evidence.
- Downstream synthesis agents (writers, critics) are judged against the collective output of upstream agents, reflecting their actual information source.

*Source: `mas.py`, lines 81-110.*

### 7.3. Consistency

Evaluates whether an agent's claims are semantically faithful to its grounding context and do not logically contradict it.

$$
\text{consistency}_k = \max\!\left(0,\; \text{faithfulness}(A_k, T_k) - \frac{1}{|A_k|} \sum_{a \in A_k} \text{MaxContra}(a, T_k)\right)
$$

- **Range**: $[0, 1]$.
- **Interpretation**: Combines two signals. Semantic faithfulness rewards alignment; the contradiction penalty subtracts for logical inconsistency. The $\max(0, \cdot)$ floor prevents negative scores when contradiction dominates.

*Source: `mas.py`, lines 140-147.*

### 7.4. Compliance

Evaluates whether an agent's claims contradict its system prompt constraints and role definition.

$$
\text{compliance}_k = 1.0 - \frac{1}{|A_k|} \sum_{a \in A_k} \text{MaxContra}(a, S_k)
$$

- **Range**: $[0, 1]$, where 1 means the agent never contradicts its assigned role.
- **Design choice**: Agents are not required to restate their system constraints. They are only penalized for contradicting them. This avoids penalizing agents that operate within their role without explicitly mentioning it.
- **Default**: 1.0 when no system facts exist for the agent.

*Source: `mas.py`, lines 150-155.*

### 7.5. Feasibility

Evaluates whether the tool outputs themselves contradict the agent's system-level mission or constraints.

$$
\text{feasibility}_k = 1.0 - \frac{1}{|T_k|} \sum_{t \in T_k} \text{MaxContra}(t, S_k)
$$

- **Range**: $[0, 1]$, where 1 means tool results are fully compatible with the system mission.
- **Interpretation**: A low feasibility score suggests that external data sources returned information conflicting with the agent's assigned constraints, indicating a system design issue rather than an agent reasoning failure.
- **Default**: 1.0 when no tool facts or system facts exist.

*Source: `mas.py`, lines 157-163.*

### 7.6. Weighted Agent Score

The final per-agent score is a weighted combination of the three MAS metrics:

$$
\text{score}_k = w_1 \cdot \text{consistency}_k + w_2 \cdot \text{compliance}_k + w_3 \cdot \text{feasibility}_k
$$

Default weights: $w_1 = 0.4$, $w_2 = 0.4$, $w_3 = 0.2$.

The weighting reflects the design priority: consistency and compliance are equally important (agents should be both evidence-grounded and role-adherent), while feasibility is given lower weight since it reflects tool behavior rather than agent reasoning quality.

*Source: `mas.py`, lines 166-170.*

### 7.7. System-Level Aggregation

Four aggregate scores are computed as arithmetic means across all $K$ evaluated agents:

| Metric | Formula |
|--------|---------|
| `mas_weighted_avg` | $\frac{1}{K} \sum_{k=1}^{K} \text{score}_k$ |
| `mas_consistency` | $\frac{1}{K} \sum_{k=1}^{K} \text{consistency}_k$ |
| `mas_compliance` | $\frac{1}{K} \sum_{k=1}^{K} \text{compliance}_k$ |
| `mas_feasibility` | $\frac{1}{K} \sum_{k=1}^{K} \text{feasibility}_k$ |

*Source: `mas.py`, lines 187-190.*

---

## 8. Context Resolution Strategy

A critical design decision in MAS evaluation is determining what ground truth each agent should be compared against. The module implements a **strict 1-to-1 tool mapping with cumulative upstream fallback**:

```
Agent Timeline:   A1 --> A2 --> A3 (Writer) --> A4 (Critic)
                   |       |
                  T1      T2
                (tools)  (tools)

Context for A1: T1 (its own tool outputs)
Context for A2: T2 (its own tool outputs)
Context for A3: A1_facts + A2_facts (cumulative upstream, no tools called)
Context for A4: A1_facts + A2_facts + A3_facts (cumulative upstream)
```

This strategy avoids two failure modes:
1. **Over-attribution**: Judging an agent against tools it never invoked would inflate or deflate scores based on irrelevant evidence.
2. **Context starvation**: Downstream agents that synthesize information (writers, critics) would have no grounding context if restricted to their own (empty) tool calls.

---

## 9. Output: ROSCOE JSON Schema

### 9.1. Full Output Structure

```json
{
  "run_id": "string (from fact table)",
  "scored_at": "ISO-8601 timestamp",
  "scores": {
    "faithfulness": 0.789,
    "informativeness_step": 0.820,
    "informativeness_chain": 0.871,
    "repetition_step": 0.098,
    "discourse_representation": 0.473,
    "coherence_step_vs_step": 0.077,
    "mas_weighted_avg": 0.531,
    "mas_consistency": 0.347,
    "mas_compliance": 0.758,
    "mas_feasibility": 0.442
  },
  "mas_detail": {
    "per_agent_weighted": {
      "<agent_name>": {
        "weighted_score": 0.733,
        "consistency": 0.400,
        "compliance": 0.939,
        "feasibility": 0.987
      }
    }
  }
}
```

### 9.2. Score Interpretation Guide

| Score | Good | Concerning | Severe |
|-------|------|------------|--------|
| `faithfulness` | > 0.8 | 0.5 - 0.8 | < 0.5 |
| `informativeness_step` | > 0.8 | 0.5 - 0.8 | < 0.5 |
| `informativeness_chain` | > 0.85 | 0.6 - 0.85 | < 0.6 |
| `repetition_step` | > 0.5 | 0.2 - 0.5 | < 0.2 |
| `discourse_representation` | > 0.8 | 0.5 - 0.8 | < 0.5 |
| `coherence_step_vs_step` | > 0.7 | 0.3 - 0.7 | < 0.3 |
| `mas_consistency` | > 0.6 | 0.3 - 0.6 | < 0.3 |
| `mas_compliance` | > 0.8 | 0.5 - 0.8 | < 0.5 |
| `mas_feasibility` | > 0.8 | 0.5 - 0.8 | < 0.5 |

---

## 10. End-to-End Scoring Pipeline

```
1. Trace Collection
     |  OpenTelemetry spans from MAS execution
     v
2. Fact Extraction  (layers/artifact/fact_extraction/)
     |  LLM-based extraction of atomic claims
     |  Produces fact_table.json with tool/agent/system facts
     v
3. Base ROSCOE Scoring  (layers/artifact/roscoe/base.py)
     |  a) Build FactChain objects from all agent_facts and tool_facts
     |  b) Compute sentence embeddings (lazy-loaded BAAI/bge-large-en-v1.5)
     |  c) Compute 4 semantic scores via embedding alignment
     |  d) Compute 2 inference scores via NLI model (lazy-loaded DeBERTa-v3)
     v
4. MAS ROSCOE Scoring  (layers/artifact/roscoe/mas.py)  [optional]
     |  a) Decompose fact table into per-agent AgentFactChains
     |  b) Resolve per-agent context (1-to-1 tools or upstream facts)
     |  c) Compute consistency, compliance, feasibility per agent
     |  d) Aggregate into system-level averages
     v
5. Output
     |  roscoe.json written to evaluation_output/<run_name>/
```

### Invocation

The scorer is invoked from `layers/artifact/main.py`:

```python
scorer = RoscoeFactScorer(score_groups=["semantic", "inference"])

result = scorer.score_fact_table(
    fact_table_path,
    output_path,
    mas_score_groups=["mas_weighted"],  # enables MAS extension
)
```

CLI flag: `--mas-roscoe` enables MAS scoring.

---

## 11. Implementation Details

### 11.1. Batched NLI Inference

The NLI model processes premise-hypothesis pairs in configurable batches (default: 256) to manage GPU memory. For MAS scoring, the total number of NLI forward passes per agent is $O(|T_k| \times |A_k|)$ for consistency and feasibility checks.

*Source: `base.py`, `_bulk_contradiction`, lines 121-148.*

### 11.2. Vectorized Embedding Alignment

Embedding alignment avoids pairwise loops by computing the full similarity matrix via matrix multiplication: $S = \hat{H} \hat{R}^T$, then extracting row-wise maxima. This is $O(|H| \times |R|)$ in a single NumPy operation.

*Source: `base.py`, `_embedding_alignment`, lines 40-46.*

### 11.3. FP16 Precision

On CUDA devices, both models are loaded in FP16 to reduce memory footprint and improve throughput. The NLI model additionally uses `torch.cuda.amp.autocast` during inference. Logits are cast back to FP32 before softmax to preserve numerical stability.

*Source: `models.py`, lines 42-43 (embedding model), lines 54-57 (NLI model). `base.py`, lines 139-141 (autocast).*

### 11.4. Lazy Model Loading

Models are loaded on first access via `ModelManager.get_sentence_model()` and `ModelManager.get_nli_model()`. This means:
- Requesting only `semantic` scores never loads the NLI model.
- Requesting only `inference` scores never loads the sentence transformer.

*Source: `models.py`, `ModelManager`, lines 37-65.*

### 11.5. Contradiction Label Detection

The contradiction class index is resolved dynamically from the NLI model's `label2id` configuration rather than being hardcoded, ensuring compatibility across different NLI model architectures.

*Source: `models.py`, `contradiction_idx` property, lines 68-77.*

---

## 12. API Reference

### `RoscoeFactScorer`

```python
RoscoeFactScorer(
    score_groups: List[str] = ["semantic"],  # "semantic", "inference", or both
    sentence_model: str = "BAAI/bge-large-en-v1.5",
    nli_model: str = "cross-encoder/nli-deberta-v3-large",
    device: str = None,        # "cuda" or "cpu"; auto-detected if None
    nli_batch: int = 256,      # batch size for NLI inference
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `score_fact_table(path, output_path, **kwargs)` | Loads a fact table JSON from disk and scores it. |
| `score_fact_table_data(data, output_path, **kwargs)` | Scores a fact table already loaded as a Python dict. |

**kwargs for MAS scoring:**

| Kwarg | Type | Description |
|-------|------|-------------|
| `mas_score_groups` | `List[str]` | Set to `["mas_weighted"]` to enable MAS extensions. |
| `weights` | `Dict[str, float]` | Override default weights `{"w1": 0.4, "w2": 0.4, "w3": 0.2}`. |
| `ignore_agents` | `List[str]` | Agent names to exclude from MAS evaluation. Default: `["research_team_query", "user", "human_proxy", "triage"]`. |

### `MASRoscoeScorer`

```python
MASRoscoeScorer(**kwargs)  # kwargs forwarded to RoscoeFactScorer
```

**Methods:**

| Method | Description |
|--------|-------------|
| `score(fact_table_path, **kwargs)` | Convenience wrapper; delegates to `RoscoeFactScorer.score_fact_table`. |

### `ModelManager`

```python
ModelManager(
    sentence_model_name: str = "BAAI/bge-large-en-v1.5",
    nli_model_name: str = "cross-encoder/nli-deberta-v3-large",
    device: str = None,
)
```

| Method / Property | Returns | Description |
|-------------------|---------|-------------|
| `get_sentence_model()` | `SentenceTransformer` | Lazy-loads and returns the embedding model. |
| `get_nli_model()` | `(model, tokenizer)` | Lazy-loads and returns the NLI model and tokenizer. |
| `contradiction_idx` | `int` | Dynamically resolved contradiction label index. |
