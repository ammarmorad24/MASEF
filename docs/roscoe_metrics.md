# ROSCOE Metrics: Unsupervised Reasoning Evaluation for Multi-Agent Systems
  
This document provides a complete technical reference for the ROSCOE scoring module (`layers/artifact/roscoe/`). It covers the architectural design, mathematical formulations, input/output schemas, and implementation details. All formulas correspond directly to the source code and are suitable for citation in a research paper.
  
---
  
## Table of Contents
  
1. [Overview](#1-overview )
2. [Module Architecture](#2-module-architecture )
3. [Pretrained Models](#3-pretrained-models )
4. [Input: Fact Table Schema](#4-input-fact-table-schema )
5. [Mathematical Primitives](#5-mathematical-primitives )
6. [Base ROSCOE Metrics](#6-base-roscoe-metrics )
7. [Multi-Agent System (MAS) Extensions](#7-multi-agent-system-mas-extensions )
8. [Context Resolution Strategy](#8-context-resolution-strategy )
9. [Output: ROSCOE JSON Schema](#9-output-roscoe-json-schema )
10. [End-to-End Scoring Pipeline](#10-end-to-end-scoring-pipeline )
11. [Implementation Details](#11-implementation-details )
12. [API Reference](#12-api-reference )
  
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
  
Three foundational operations underpin all metrics. Notation: let <img src="https://latex.codecogs.com/gif.latex?\mathbf{v}"/> denote an L2-normalized embedding vector, and <img src="https://latex.codecogs.com/gif.latex?E(\cdot)"/> denote the sentence embedding function.
  
### 5.1. Scaled Cosine Similarity
  
Standard cosine similarity produces values in <img src="https://latex.codecogs.com/gif.latex?[-1,%201]"/>. We rescale to <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/> for interpretability:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{Sim}(\mathbf{v}_1,%20\mathbf{v}_2)%20=%20\frac{1%20+%20\cos(\mathbf{v}_1,%20\mathbf{v}_2)}{2}"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?\cos(\mathbf{v}_1,%20\mathbf{v}_2)%20=%20\frac{\mathbf{v}_1%20\cdot%20\mathbf{v}_2}{\|\mathbf{v}_1\|%20\|\mathbf{v}_2\|%20+%20\epsilon}"/> with <img src="https://latex.codecogs.com/gif.latex?\epsilon%20=%2010^{-10}"/>.
  
*Source: `base.py`, `_cosine_similarity_scaled`, line 26.*
  
### 5.2. Embedding Alignment
  
Given two sets of sentences represented as embedding matrices <img src="https://latex.codecogs.com/gif.latex?H"/> (hypotheses) and <img src="https://latex.codecogs.com/gif.latex?R"/> (references), alignment finds the best-matching reference for each hypothesis:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{Align}(h,%20R)%20=%20\max_{r%20\in%20R}%20\text{Sim}(E(h),%20E(r))"/></p>  
  
  
The operation produces a vector of per-hypothesis alignment scores. The full alignment from <img src="https://latex.codecogs.com/gif.latex?H"/> to <img src="https://latex.codecogs.com/gif.latex?R"/> is:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{Align}(H,%20R)%20=%20\left[%20\max_{r%20\in%20R}%20\text{Sim}(E(h_i),%20E(r))%20\right]_{i=1}^{|H|}"/></p>  
  
  
Implementation uses vectorized matrix multiplication: the cosine similarity matrix <img src="https://latex.codecogs.com/gif.latex?S%20=%20\hat{H}%20\hat{R}^T"/> (where <img src="https://latex.codecogs.com/gif.latex?\hat{\cdot}"/> denotes L2-normalized rows) is computed in a single operation, then row-wise max is taken.
  
*Source: `base.py`, `_embedding_alignment`, lines 31-46.*
  
### 5.3. NLI Contradiction Score
  
For a set of premises <img src="https://latex.codecogs.com/gif.latex?P"/> and hypotheses <img src="https://latex.codecogs.com/gif.latex?H"/>, the NLI model produces a 3-class probability distribution (entailment, neutral, contradiction) for each <img src="https://latex.codecogs.com/gif.latex?(p,%20h)"/> pair. The maximum contradiction probability for a hypothesis <img src="https://latex.codecogs.com/gif.latex?h"/> across all premises is:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{MaxContra}(h,%20P)%20=%20\max_{p%20\in%20P}%20\Pr(\text{contradiction}%20\mid%20p,%20h)"/></p>  
  
  
Implementation computes all <img src="https://latex.codecogs.com/gif.latex?(|P|%20\times%20|H|)"/> pairs via the Cartesian product, processes them through the NLI model in configurable batches (default: 256), reshapes the result into a <img src="https://latex.codecogs.com/gif.latex?|P|%20\times%20|H|"/> matrix, and takes the column-wise maximum.
  
*Source: `base.py`, `_max_contradiction`, lines 150-160.*
  
---
  
## 6. Base ROSCOE Metrics
  
The base scorer computes 6 metrics organized into two groups. All metrics operate over a **hypothesis chain** <img src="https://latex.codecogs.com/gif.latex?H"/> (agent facts) and a **context chain** <img src="https://latex.codecogs.com/gif.latex?R"/> (tool facts).
  
### Score Groups
  
| Group | Metrics | Models Used |
|-------|---------|-------------|
| `semantic` | `faithfulness`, `informativeness_step`, `informativeness_chain`, `repetition_step` | Sentence Transformer only |
| `inference` | `discourse_representation`, `coherence_step_vs_step` | NLI model only |
  
### 6.1. Faithfulness
  
Measures how well each agent claim is grounded in tool evidence.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{faithfulness}%20=%20\frac{1}{|H|}%20\sum_{h%20\in%20H}%20\text{Align}(h,%20R)"/></p>  
  
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>, where 1 means every agent claim has a near-identical tool fact.
- **Interpretation**: Low faithfulness indicates hallucination or unsupported claims.
  
*Source: `base.py`, line 181.*
  
### 6.2. Informativeness (Step-Level)
  
Measures bidirectional information overlap between agent claims and tool facts at the step level.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{informativeness\_step}%20=%20\frac{\overline{\text{Align}(H,%20R)}%20+%20\overline{\text{Align}(R,%20H)}}{2}"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?\overline{\text{Align}(H,%20R)}"/> is the arithmetic mean of per-hypothesis alignment scores.
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>.
- **Interpretation**: The first term (precision) captures how grounded agents are; the second term (recall) captures how much tool information is utilized. The average balances both.
  
*Source: `base.py`, lines 182-183.*
  
### 6.3. Informativeness (Chain-Level)
  
Evaluates holistic semantic similarity between the entire agent narrative and the entire tool context as single documents.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{informativeness\_chain}%20=%20\text{Sim}\left(E\left(\bigoplus_{h%20\in%20H}%20h\right),\;%20E\left(\bigoplus_{r%20\in%20R}%20r\right)\right)"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?\bigoplus"/> denotes string concatenation with `". "` as delimiter.
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>.
- **Interpretation**: Captures thematic alignment that step-level metrics may miss when individual sentences rephrase rather than repeat.
  
*Source: `base.py`, lines 184-185.*
  
### 6.4. Repetition (Step-Level)
  
Penalizes redundant reasoning steps. For each step <img src="https://latex.codecogs.com/gif.latex?h_i"/> (where <img src="https://latex.codecogs.com/gif.latex?i%20&gt;%200"/>), it finds the maximum similarity with all preceding steps:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{RepMax}_i%20=%20\max_{j%20&lt;%20i}%20\text{Sim}(E(h_i),%20E(h_j))"/></p>  
  
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{repetition\_step}%20=%201.0%20-%20\frac{1}{|H|%20-%201}%20\sum_{i=1}^{|H|-1}%20\text{RepMax}_i"/></p>  
  
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>, where 1 means every step is unique.
- **Interpretation**: Low values indicate the agent is restating the same information across steps.
- **Edge case**: Returns 1.0 when <img src="https://latex.codecogs.com/gif.latex?|H|%20\leq%201"/>.
  
*Source: `base.py`, lines 162-168 (repetition mean), line 187 (inversion).*
  
### 6.5. Discourse Representation
  
An NLI-based metric measuring the absence of logical contradiction between tool evidence and agent claims.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{discourse\_representation}%20=%201.0%20-%20\frac{1}{|H|}%20\sum_{h%20\in%20H}%20\text{MaxContra}(h,%20R)"/></p>  
  
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>, where 1 means no agent claim contradicts any tool fact.
- **Interpretation**: Unlike faithfulness (semantic proximity), this captures logical inconsistency even when surface similarity is high.
  
*Source: `base.py`, lines 193-195.*
  
### 6.6. Coherence (Step vs. Step)
  
Measures the internal logical consistency of the agent's own reasoning chain.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{coherence\_step\_vs\_step}%20=%201.0%20-%20\frac{1}{|H|}%20\sum_{i=1}^{|H|}%20\left(%20\max_{j%20\neq%20i}%20\Pr(\text{contradiction}%20\mid%20h_j,%20h_i)%20\right)"/></p>  
  
  
The full <img src="https://latex.codecogs.com/gif.latex?|H|%20\times%20|H|"/> NLI contradiction matrix is computed. The diagonal (self-contradiction) is masked by setting it to <img src="https://latex.codecogs.com/gif.latex?-1.0"/> before taking the column-wise maximum.
  
- **Range**: <img src="https://latex.codecogs.com/gif.latex?[0,%201]"/>, where 1 means no reasoning step contradicts any other.
- **Interpretation**: Detects cases where an agent asserts <img src="https://latex.codecogs.com/gif.latex?X"/> in one step and <img src="https://latex.codecogs.com/gif.latex?\neg%20X"/> in another.
- **Edge case**: Returns 1.0 when <img src="https://latex.codecogs.com/gif.latex?|H|%20\leq%201"/>.
  
*Source: `base.py`, lines 196-206.*
  
---
  
## 7. Multi-Agent System (MAS) Extensions
  
When `mas-roscoe` is enabled, the scorer leverages a **Two-Level Evaluation Architecture** to compute 5 distinct metrics across the intra-agent and inter-agent boundaries.
  
### 7.1. Level 1: Intra-Agent Scoring
  
Agents are partitioned into two groups based on their context:
1. **Agents WITH Tools:** Grounded against their own tool outputs.
2. **Agents WITHOUT Tools:** Grounded against cumulative upstream peer facts.
  
For each agent <img src="https://latex.codecogs.com/gif.latex?k"/>, we compute:
  
#### A. Consistency & Compliance (FAISS-Accelerated)
Using the FAISS-filtered NLI logic, we check an agent's claims (<img src="https://latex.codecogs.com/gif.latex?A_k"/>) against its context (<img src="https://latex.codecogs.com/gif.latex?T_k"/>) and system prompt (<img src="https://latex.codecogs.com/gif.latex?S_k"/>):
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{consistency}_k%20=%20\max\!\left(0,\;%20\text{faithfulness}(A_k,%20T_k)%20-%20\frac{1}{|A_k|}%20\sum_{a%20\in%20A_k}%20\text{MaxContra}(a,%20T_k)\right)"/></p>  
  
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{compliance}_k%20=%201.0%20-%20\frac{1}{|A_k|}%20\sum_{a%20\in%20A_k}%20\text{MaxContra}(a,%20S_k)"/></p>  
  
  
#### B. Feasibility (Tool-Grounded Agents Only)
Evaluates if the external tools returned information conflicting with the system constraints.
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{feasibility}_k%20=%201.0%20-%20\frac{1}{|T_k|}%20\sum_{t%20\in%20T_k}%20\text{MaxContra}(t,%20S_k)"/></p>  
  
  
#### C. Reasoning Graph Coherence (Directed Entailment)
Measures the internal reasoning structure of the agent using a Directed Acyclic Graph (DAG) of logical entailment. 

Instead of simple cosine similarity, we query the NLI model for every pair of facts:
<p align="center"><img src="https://latex.codecogs.com/gif.latex?E_{i,j}%20=%20\Pr(\text{Entailment}%20\mid%20\text{Premise}=i,%20\text{Hypothesis}=j)"/></p>

Edges are drawn where <img src="https://latex.codecogs.com/gif.latex?E_{i,j}%20&gt;%200.50"/>. The metric finds the **longest topological path** through this DAG, penalizing for any detected circular logic (cycles).

<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{reasoning\_depth}_k%20=%20\max\left(0,%20\frac{\text{Longest%20Path%20Length}}{|A_k|}%20-%20\text{Circular%20Penalty}\right)"/></p>

* Score <img src="https://latex.codecogs.com/gif.latex?\approx%200.0%20\rightarrow"/> Fragmented, disconnected reasoning (hallucinations/leaps).
* Score <img src="https://latex.codecogs.com/gif.latex?\approx%201.0%20\rightarrow"/> Strong, connected chain of logical deduction.

### 7.2. Level 2: Inter-Agent Scoring

#### A. Inter-Agent Coherence (Contradiction)
Measures global worldview alignment by detecting contradictions across different agents.
1. Embed *all* facts from *all* agents in the MAS.
2. Use FAISS to find all high-similarity pairs (<img src="https://latex.codecogs.com/gif.latex?\text{Sim}%20&gt;%20\tau"/>).
3. Filter to keep only cross-agent pairs (where `agent_i != agent_j`).
4. Run NLI to count contradictions among these pairs.

<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{inter\_agent\_coherence}%20=%201.0%20-%20\frac{\text{Contradicting%20Cross-Agent%20Pairs}}{\text{Total%20FAISS%20Candidate%20Cross-Agent%20Pairs}}"/></p>

#### B. Global MAS Reasoning (Entailment)
Runs the Directed Entailment Graph logic (from 7.1.C) across the *entire* pooled chronological fact table of the MAS.
* Tests whether Agent B logically builds upon the conclusions of Agent A.
* A high score indicates a seamlessly collaborating team; a low score indicates agents operating as isolated functions.

### 7.3. Weighted Aggregation

The final MAS score combines metrics using configurable weights:

<p align="center"><img src="https://latex.codecogs.com/gif.latex?\text{Score}%20=%20w_1(\text{Consistency})%20+%20w_2(\text{Compliance})%20+%20w_3(\text{Feasibility})%20+%20w_4(\text{IntraAgentReasoning})%20+%20w_5(\text{InterAgentCoherence})"/></p>  
  
  
Default weights: <img src="https://latex.codecogs.com/gif.latex?w_1%20=%200.30,%20w_2%20=%200.30,%20w_3%20=%200.15,%20w_4%20=%200.10,%20w_5%20=%200.15"/>.
  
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
  
The NLI model processes premise-hypothesis pairs in configurable batches (default: 256) to manage GPU memory. For MAS scoring, the total number of NLI forward passes per agent is <img src="https://latex.codecogs.com/gif.latex?O(|T_k|%20\times%20|A_k|)"/> for consistency and feasibility checks.
  
*Source: `base.py`, `_bulk_contradiction`, lines 121-148.*
  
### 11.2. Vectorized Embedding Alignment
  
Embedding alignment avoids pairwise loops by computing the full similarity matrix via matrix multiplication: <img src="https://latex.codecogs.com/gif.latex?S%20=%20\hat{H}%20\hat{R}^T"/>, then extracting row-wise maxima. This is <img src="https://latex.codecogs.com/gif.latex?O(|H|%20\times%20|R|)"/> in a single NumPy operation.
  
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
scoeFactScorer`
  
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
  