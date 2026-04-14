# ROSCOE Validation — MASEF Framework

> **Adapted from:** *"ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning"* (Saha et al., ICLR 2023)  
> **Paper:** https://openreview.net/pdf?id=xYlJRpzZtsY  
> **Source:** `layers/artifact/roscoe_scorer.py` (1164 lines) + `layers/artifact/mas_roscoe.py` (775 lines)

---

## Table of Contents

1. [Overview](#overview)
2. [The 13 Metrics — Three Groups](#the-13-metrics--three-groups)
3. [Core Equations](#core-equations)
4. [NLI Model Scoring](#nli-model-scoring)
5. [Key Assumptions](#key-assumptions)
6. [Complete Scoring Flow](#complete-scoring-flow)
7. [Tracking Scores Through Time](#tracking-scores-through-time)
8. [MAS ROSCOE Extensions](#mas-roscoe-extensions)
9. [Output Structure](#output-structure)

---

## Overview

ROSCOE (Reasoning Score Evaluation) is a suite of **13 unsupervised metrics** for evaluating step-by-step reasoning in multi-agent systems. It operates without reference text, comparing **agent-generated claims** (hypotheses) against **tool-provided facts** (context) using embedding alignment, natural language inference, and language model scoring.

All scores are normalized to **[0, 1]** where **higher is better**.

---

## The 13 Metrics — Three Groups

### Group 1: Semantic Alignment (6 metrics)

Uses **SentenceTransformer** (`all-MiniLM-L6-v2`) for sentence and word-level embeddings. No NLI model required.

| Metric | Constant | Description |
|--------|----------|-------------|
| `faithfulness` | `FAITHFUL_SENT` | Mean alignment of each agent fact embedding against all tool fact embeddings. For each hypothesis, compute max cosine similarity against all context embeddings, then average. |
| `faithfulness_ww` | `FAITHFUL_WORD` | Word-level version: linearizes all word embeddings from all sentences, computes alignment, then averages with sentence-level alignment. |
| `repetition_word` | `REPETITION_WORD` | `1 - mean_repetitions_word`. For each step *i*, find max cosine similarity to any predecessor *j < i* (word-level), then average. Measures redundancy. |
| `repetition_step` | `REPETITION_SENT` | `1 - mean_repetitions_sentence`. Same as above but at sentence level. Uses vectorized matrix: `sim = (1 + normed @ normed.T) / 2`, then takes lower-triangle max per row. |
| `informativeness_step` | `INFORM_STEP` | `(mean(y_x) + mean(x_y)) / 2` — bidirectional alignment. `y_x` = hypo-to-context alignment, `x_y` = context-to-hypo alignment. |
| `informativeness_chain` | `INFORM_CHAIN` | `(1 + cosine_similarity(whole_hypothesis_embedding, whole_context_embedding)) / 2`. Concatenates all claims into one string, embeds, then computes scaled cosine. |

### Group 2: Logical Inference / NLI (2 metrics)

Uses a **Natural Language Inference model** (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, 304M params).

| Metric | Constant | Description |
|--------|----------|-------------|
| `discourse_representation` | `DISCOURSE_REPRESENTATION` | For each hypothesis fact, compute `max P(contradiction)` against all context facts via NLI. Score = `mean(1 - max_contradiction_per_hypo)`. All pairs evaluated when `nli_top_k = 0`. |
| `coherence_step_vs_step` | `COHERENCE_STEP_VS_STEP` | Self-contradiction check: compare every agent fact against every other agent fact (same chain as both premise and hypothesis), diagonal excluded. Score = `mean(1 - max_contradiction)`. |

**NLI label auto-detection:** The code auto-detects the contradiction label index from the model's `label2id` config (different models use different orderings). For DeBERTa-v3-large-mnli, **contradiction = 2**.

### Group 3: Language Coherence (5 metrics)

Uses **perplexity** (DistilGPT2, 82M params) and **grammar** (roberta-large-cola, 355M params) models.

| Metric | Constant | Description |
|--------|----------|-------------|
| `perplexity_step` | `PPL_STEP` | Weighted mean perplexity across all steps, then transformed: `1 / (1 + log(PPL))`. Uses sliding window with stride = `n_positions / 2`. |
| `perplexity_step_max` | `PPL_STEP_MAX` | Worst-case (max) perplexity among steps, same transform. |
| `perplexity_chain` | `PPL_CHAIN` | Perplexity of the concatenated full chain, same transform. |
| `grammar_step` | `GRAMMAR_STEP` | Mean `P(grammatically_correct)` from CoLA classifier across all steps. |
| `grammar_step_max` | `GRAMMAR_STEP_MAX` | Minimum (worst-case) grammar probability among steps. |

---

## Core Equations

### Cosine Similarity (scaled to [0, 1])

```
cos_sim(v1, v2) = dot(v1, v2) / (||v1|| · ||v2|| + 1e-10)
scaled_cosine(v1, v2) = (1 + cos_sim(v1, v2)) / 2
```

### Faithfulness (Embedding Alignment)

For each agent fact *h_i*, find max similarity to any tool fact *c_j*:

```
alignment_i = max_j [scaled_cosine(h_i, c_j)]
faithfulness = mean(alignment_i for all i)
```

### Informativeness (Bidirectional)

```
y_x = mean(hypo → context alignment)
x_y = mean(context → hypo alignment)
informativeness_step = (y_x + x_y) / 2
```

### Repetition (Mean Pairwise Similarity to Predecessors)

```
For each step i (i ≥ 1):
  rep_i = max_{j<i} [scaled_cosine(step_i, step_j)]

repetition_mean = mean(rep_i)
repetition_score = 1 - repetition_mean
```

### NLI Contradiction (Discourse / Coherence)

```
For each hypothesis h_j:
  max_contra_j = max_i [P(contradiction | context_i, h_j)]

discourse_score = mean(1 - max_contra_j)
coherence_score = mean(1 - max_contra_j)    [self-pairs, diagonal excluded]
```

### Perplexity Normalization

```
PPL = exp(cross_entropy_loss)
ppl_score = 1 / (1 + log(max(PPL, 1.0)))
```

---

## NLI Model Scoring

The NLI model (`DeBERTa-v3-large-mnli`, 304M parameters) is a **3-class sequence classifier**: **entailment / neutral / contradiction**. The implementation extracts **P(contradiction)** specifically.

### Pipeline

1. **Bulk tokenization** — All premise-hypothesis pairs are tokenized in one call on CPU.
2. **GPU streaming** — Pre-tokenized tensors are streamed through GPU in large batches (default 256).
3. **FP16 autocast** — On CUDA, mixed precision is used for ~2x throughput.
4. **Softmax** — Logits are converted to probabilities via softmax.
5. **Contradiction extraction** — The probability at the auto-detected contradiction index is extracted.
6. **Per-hypothesis max** — For discourse representation, the matrix of contradiction probabilities is reshaped to `(n_ctx, n_hyp)`, and the max is taken along the context axis for each hypothesis. This is more robust than using a single global max.

### Contradiction Matrix

```
                    h_1     h_2     h_3     ...   h_n
                ┌──────────────────────────────────────┐
  context_1     │  0.02    0.15    0.08    ...   0.03  │
  context_2     │  0.01    0.09    0.21    ...   0.05  │
  context_3     │  0.04    0.11    0.06    ...   0.02  │
  ...           │  ...     ...     ...     ...   ...   │
  context_m     │  0.03    0.07    0.14    ...   0.04  │
                └──────────────────────────────────────┘

  max_contra    │  0.04    0.15    0.21    ...   0.05  │   ← per-column max

  discourse_score = mean(1 - [0.04, 0.15, 0.21, ..., 0.05])
```

### Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `NLI_TOP_K_PAIRS` | `0` | All pairs by default (no top-k filtering) |
| `NLI_CONTRADICTION_INDEX` | Auto-detected | From model config `label2id` |
| `BATCH_SIZE` | `256` | GPU streaming batch size |
| `FP16` | Enabled on CUDA | Mixed precision for throughput |

---

## Key Assumptions

| # | Assumption | Rationale |
|---|------------|-----------|
| 1 | **Tool facts = ground truth, Agent facts = claims** | No reference text is available in the MAS setting |
| 2 | **Unsupervised metrics only** | Original ROSCOE has reference-based scores; this implementation omits them |
| 3 | **All-pairs NLI by default** | `NLI_TOP_K_PAIRS = 0` means every (context, hypothesis) pair is scored — old default of 200 was too sparse |
| 4 | **FP16 autocast on CUDA** | Mixed precision for ~2x NLI throughput on GPU |
| 5 | **Vectorized matrix operations** | Sentence-level embeddings use matrix multiplication instead of Python loops for orders-of-magnitude speedup |
| 6 | **Log-normalized perplexity** | Raw perplexity transformed via `1/(1+log(PPL))` rather than `1/PPL` because raw values crush scores for non-prose text |
| 7 | **Ragged array fallback** | Word-level embeddings can produce object-dtype arrays (ragged lengths); these fall back to Python loops |
| 8 | **Grammar label 0 = correct** | CoLA model assumes label 0 is grammatically correct |
| 9 | **Diagonal excluded in coherence** | Self-pairs (i,i) are ignored in step-vs-step coherence |
| 10 | **Tool facts shared globally** | If `tool_layer_result` is unavailable, all tool facts serve as global context for all agents in MAS mode |
| 11 | **No temporal tracking** | Scorer is stateless — each run produces independent scores with a `scored_at` timestamp |

---

## Complete Scoring Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│  1. CLI / main.py:                                                      │
│     run_artifact_metrics(fact_table_path, roscoe_groups=[...])          │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. RoscoeFactScorer.__init__(score_groups=...)                         │
│     Maps groups → individual metric names                               │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. scorer.score_fact_table(fact_table_path, output_path,               │
│                             agent_layer_path, tool_layer_path,          │
│                             mas_score_groups)                           │
│                                                                         │
│     • Loads fact_table.json → tool_facts (context) + agent_facts (hypo) │
│     • Builds FactChain objects for context and hypothesis               │
└──────┬──────────────────────────────────────────────────────────────────┘
       │
       ├──────────────────────────────────────────────────────────────────┐
       │                                                                  ▼
       │  ┌──────────────────────────────────────────────────────────────┐│
       │  │  4. _compute_semantic(hypo, context)                         ││
       │  │     • Loads SentenceTransformer (all-MiniLM-L6-v2)          ││
       │  │     • Computes sentence embeddings for both chains           ││
       │  │       (L2-normalized, vectorized)                            ││
       │  │     • Computes whole-chain embeddings (concatenated text)    ││
       │  │     • _embedding_alignment:                                  ││
       │  │       For each hypo, max cosine-sim vs all context           ││
       │  │     • [Optional] Loads word model for word-level scores      ││
       │  │     • Computes:                                              ││
       │  │       faithfulness, faithfulness_ww,                         ││
       │  │       informativeness_step, informativeness_chain,           ││
       │  │       repetition_word, repetition_step                       ││
       │  └──────────────────────────────────────────────────────────────┘│
       │                                                                  │
       ├──────────────────────────────────────────────────────────────────┐
       │                                                                  ▼
       │  ┌──────────────────────────────────────────────────────────────┐│
       │  │  5. _compute_inference(hypo, context)                        ││
       │  │     • Loads NLI model (DeBERTa-v3-large-mnli-...)            ││
       │  │     • discourse_representation:                              ││
       │  │       _max_contradiction(context_strs, hypo_strs)            ││
       │  │       - Builds all context × hypothesis pairs                ││
       │  │       - Bulk tokenizes all pairs on CPU                      ││
       │  │       - Streams through GPU in batches with FP16 autocast    ││
       │  │       - Reshapes to (n_ctx, n_hyp) matrix, per-hypo max      ││
       │  │       - Score = mean(1 - per_hypo_max)                       ││
       │  │     • coherence_step_vs_step:                                ││
       │  │       Same but hypo vs hypo, diagonal excluded               ││
       │  └──────────────────────────────────────────────────────────────┘│
       │                                                                  │
       ├──────────────────────────────────────────────────────────────────┐
       │                                                                  ▼
       │  ┌──────────────────────────────────────────────────────────────┐│
       │  │  6. _compute_language(hypo)                                  ││
       │  │     • Loads DistilGPT2 for perplexity                        ││
       │  │       - Sliding window PPL with stride = n_positions/2       ││
       │  │       - Weighted mean across steps                           ││
       │  │       - Transform: 1/(1+log(PPL))                            ││
       │  │     • Loads RoBERTa-CoLA for grammar                         ││
       │  │       - P(correct) for each step                             ││
       │  └──────────────────────────────────────────────────────────────┘│
       │                                                                  │
       ├──────────────────────────────────────────────────────────────────┐
       │                                                                  ▼
       │  ┌──────────────────────────────────────────────────────────────┐│
       │  │  7. [Optional] MAS ROSCOE: compute_mas_roscoe(...)           ││
       │  │     • build_agent_fact_chains: groups facts by agent         ││
       │  │     • Per-Agent Faithfulness: scorer._compute_semantic       ││
       │  │     • Cross-Agent Consistency: pairwise NLI contradiction    ││
       │  │     • Propagation Quality: alignment along handoff sequence  ││
       │  │     • Collective Decomposition: mean/std per-agent scores    ││
       │  └──────────────────────────────────────────────────────────────┘│
       │                                                                  │
       ▼                                                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  8. Returns dict with: scores, score_descriptions, mas_detail, etc.     │
│  9. Writes roscoe.json to output directory                              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Tracking Scores Through Time

**ROSCOE has no built-in temporal tracking.** The scorer is **stateless** — it computes scores for a single fact table at a single point in time. Each scoring run produces an independent `roscoe.json` with a `scored_at` timestamp.

### How to Track Scores Over Time

To track ROSCOE scores across multiple evaluation runs:

1. **Run the scorer on multiple fact tables** — Each evaluation run produces its own `roscoe.json` with a unique timestamp.

2. **Aggregate outputs externally** — Collect all `roscoe.json` files from `evaluation_output/<example_name>/` directories.

3. **Plot metric evolution** — Extract scores and timestamps, then plot:

```python
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Collect all roscoe.json files
roscoe_files = sorted(Path("evaluation_output").glob("*/roscoe.json"))

# Extract scores over time
timestamps, faithfulness, discourse = [], [], []
for f in roscoe_files:
    with open(f) as fp:
        data = json.load(fp)
    timestamps.append(data["scored_at"])
    scores = data["scores"]
    faithfulness.append(scores.get("faithfulness", 0))
    discourse.append(scores.get("discourse_representation", 0))

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(timestamps, faithfulness, "o-", label="Faithfulness", color="#C4A35A")
ax.plot(timestamps, discourse, "s-", label="Discourse", color="#27AE60")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Score (0-1)")
ax.legend()
ax.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

4. **Use run directories** — MASEF organizes outputs per-example with unique `run_id` directories. Compare `roscoe.json` across runs:

```
evaluation_output/
└── call_center/
    ├── run_001/
    │   └── roscoe.json          # Run 1 scores
    ├── run_002/
    │   └── roscoe.json          # Run 2 scores
    └── run_003/
        └── roscoe.json          # Run 3 scores
```

The MAS extension (`mas_roscoe.py`) does track `step_order` (earliest fact_id per agent) and handoff sequences, but these are structural ordering information — not temporal score evolution.

---

## MAS ROSCOE Extensions

When `--mas-roscoe` is enabled, **11 additional multi-agent metrics** are computed:

| Score | Description |
|-------|-------------|
| `mas_paf_faithfulness` | Mean per-agent faithfulness (each agent's claims vs its own tool facts) |
| `mas_paf_informativeness` | Mean per-agent informativeness (bidirectional coverage) |
| `mas_cac_agreement` | Mean pairwise agreement between agents (1 - contradiction rate) |
| `mas_cac_contradiction` | Mean pairwise contradiction rate |
| `mas_pq_handoff_fidelity` | Mean alignment of target facts with source facts along handoffs |
| `mas_pq_info_loss` | `1 - handoff_fidelity` |
| `mas_cd_mean_faithfulness` | Mean of per-agent faithfulness scores |
| `mas_cd_std_faithfulness` | Std deviation of per-agent faithfulness (lower = more consistent) |
| `mas_cd_weakest_agent` | Name of agent with lowest faithfulness |
| `mas_cd_weakest_score` | That agent's faithfulness score |
| `mas_cd_collective_consistency` | Overall collective consistency (= cross-agent agreement) |

### MAS Score Groups

| Group | Metrics | Computation |
|-------|---------|-------------|
| `mas_paf` | Per-Agent Faithfulness | `_compute_semantic` per agent's facts vs its tool results |
| `mas_cac` | Cross-Agent Consistency | Pairwise NLI contradiction between all agent pairs |
| `mas_pq` | Propagation Quality | Alignment along handoff sequences (source → target facts) |
| `mas_cd` | Collective Decomposition | Mean/std of per-agent scores, weakest agent identification |

---

## Output Structure (`roscoe.json`)

```json
{
  "scores": {
    "faithfulness": 0.82,
    "faithfulness_ww": 0.79,
    "repetition_word": 0.91,
    "repetition_step": 0.88,
    "informativeness_step": 0.76,
    "informativeness_chain": 0.84,
    "discourse_representation": 0.91,
    "coherence_step_vs_step": 0.88,
    "perplexity_step": 0.73,
    "perplexity_step_max": 0.68,
    "perplexity_chain": 0.71,
    "grammar_step": 0.95,
    "grammar_step_max": 0.92
  },
  "mas_scores": {
    "mas_paf_faithfulness": 0.80,
    "mas_paf_informativeness": 0.74,
    "mas_cac_agreement": 0.93,
    "mas_cac_contradiction": 0.07,
    "mas_pq_handoff_fidelity": 0.78,
    "mas_pq_info_loss": 0.22,
    "mas_cd_mean_faithfulness": 0.80,
    "mas_cd_std_faithfulness": 0.05,
    "mas_cd_weakest_agent": "researcher_2",
    "mas_cd_weakest_score": 0.72,
    "mas_cd_collective_consistency": 0.93
  },
  "score_descriptions": {
    "faithfulness": "Mean alignment of agent facts against tool facts (sentence-level)",
    "discourse_representation": "Absence of contradictions between context and hypotheses",
    // ... descriptions for all 13 metrics
  },
  "mas_agent_details": [
    {
      "agent_name": "researcher_1",
      "faithfulness": 0.85,
      "informativeness": 0.78,
      "n_facts": 12
    },
    // ... per-agent breakdown
  ],
  "scored_at": "2026-04-13T14:32:05.123456",
  "fact_table_path": "evaluation_output/research_team/fact_table.json",
  "score_groups_computed": ["semantic", "inference", "language"]
}
```

---

## Quick Reference

### Models Loaded

| Model | Purpose | Size |
|-------|---------|------|
| `all-MiniLM-L6-v2` | Sentence embeddings (semantic group) | 23M |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | NLI contradiction detection (inference group) | 304M |
| `distilgpt2` | Perplexity scoring (language group) | 82M |
| `roberta-large-cola` | Grammar classification (language group) | 355M |

### CLI Usage

```bash
# Run ROSCOE scoring (all groups)
python run_evaluation.py --layer artifact --artifact-step roscoe \
    -f evaluation_output/call_center/fact_table.json

# Run with specific groups
python run_evaluation.py --layer artifact --artifact-step roscoe \
    -f evaluation_output/call_center/fact_table.json \
    --roscoe-groups semantic inference

# Enable MAS ROSCOE
python run_evaluation.py --layer artifact --artifact-step roscoe \
    -f evaluation_output/research_team/fact_table.json \
    --mas-roscoe
```

---

*Generated from MASEF v2.0.0 — Multi-Agent System Evaluation Framework*
