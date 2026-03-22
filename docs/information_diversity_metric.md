# Information Diversity Score (IDS) — Agent Layer Metric

## What Question Does IDS Answer?

> **"Do the agents in this system contribute meaningfully different reasoning, or are they repeating each other?"**

IDS measures the **diversity of information** across connected agent pairs using both syntactic (TF-IDF) and semantic (BERT) similarity, weighted by the communication graph structure.

## Reference

GEMMAS: Graph-based Evaluation Metrics for Multi-Agent Systems
Lee, Chang, Kwon et al. — EMNLP 2025, arXiv:2507.13190 (Equations 2–4)

## How It Works

### 1. Build Structure Matrices

Two adjacency matrices are extracted from the trace:

- **S (Spatial)** — from `adjacency_list`: who *can* communicate with whom
- **T (Temporal)** — from traversed `communication_edges`: who *actually* communicated

### 2. Compute Pair Weights

For each agent pair (i, j):

```
w_ij = max(S_ij, S_ji) + max(T_ij, T_ji)
```

Pairs with `w_ij = 0` (no connection in either direction) are excluded.

### 3. Compute Pairwise Similarity

For each connected pair, two similarity scores are computed from agent `output_text`:

- **SSsyn** — cosine similarity of TF-IDF vectors (syntactic overlap)
- **SSsem** — cosine similarity of BERT embeddings using `all-MiniLM-L6-v2` (semantic overlap)

Combined:
```
SStotal = 0.5 * SSsyn + 0.5 * SSsem
```

### 4. Compute IDS

```
IDS = Sum(w_ij * (1 - SStotal_ij)) / Sum(w_ij)
```

Sum is over unique pairs (i < j) with `w_ij > 0`.

## Interpretation Thresholds

| IDS Score | Interpretation | Meaning |
|-----------|----------------|---------|
| >= 0.6 | `high` | Agents contribute significantly different reasoning |
| >= 0.4 | `moderate` | Some overlap, but reasonable diversity |
| >= 0.25 | `low` | Substantial redundancy between agents |
| < 0.25 | `very_low` | Agents are mostly repeating each other |

## Output Schema

```json
{
  "metric": "information_diversity",
  "session_results": [{
    "ids_score": 0.4523,
    "n_agents": 6,
    "n_connected_pairs": 7,
    "interpretation": "moderate",
    "session_id": "3a75ad68c6e794cf",
    "pair_details": [{
      "agent_i": "orchestrator_agent",
      "agent_j": "researcher_1_agent",
      "weight": 2.0,
      "syntactic_sim": 0.3214,
      "semantic_sim": 0.5012,
      "combined_sim": 0.4113,
      "diversity_contribution": 0.5887
    }]
  }]
}
```

### Field Descriptions

| Field | Description |
|-------|-------------|
| `ids_score` | Overall diversity score [0, 1] |
| `n_agents` | Number of agents with output text |
| `n_connected_pairs` | Number of pairs with `w_ij > 0` |
| `interpretation` | Human-readable label based on thresholds |
| `pair_details[].weight` | Structure weight for the pair |
| `pair_details[].syntactic_sim` | TF-IDF cosine similarity |
| `pair_details[].semantic_sim` | BERT cosine similarity |
| `pair_details[].combined_sim` | Weighted average of syntactic and semantic |
| `pair_details[].diversity_contribution` | `1 - combined_sim` |

## Edge Cases

| Scenario | Result |
|----------|--------|
| Identical output across all agents | IDS = 0.0 (very_low) |
| Completely unrelated output | IDS close to 1.0 (high) |
| Disconnected agents (w_ij = 0) | Excluded from computation |
| Fewer than 2 agents with text | IDS = 0.0 with a `note` field |
| Single session, no invocations | Returns error dict |

## Usage

```bash
# Run IDS only
python run_evaluation.py --layer agents -t traces/your_trace.json --agent-metrics information_diversity

# Run IDS alongside other metrics
python run_evaluation.py --layer agents -t traces/your_trace.json --agent-metrics information_diversity network_influence upr
```

IDS is included in `DEFAULT_METRICS` and runs automatically with `--layer agents` or `--layer all`.

## Limitations

1. **Text-based only** — compares `output_text` from invocations; ignores tool calls, structured state, or internal reasoning
2. **Model dependency** — semantic similarity uses `all-MiniLM-L6-v2` (384-dim); first run downloads ~80 MB model from HuggingFace
3. **Pairwise, not global** — measures per-pair diversity; does not detect system-level redundancy patterns (e.g., two disjoint clusters producing identical content)
4. **Equal weighting** — syntactic and semantic similarity are weighted 50/50; domain-specific tuning may improve results

## Dependencies

- numpy
- scikit-learn (TF-IDF vectorizer, cosine similarity)
- sentence-transformers (BERT embeddings, `all-MiniLM-L6-v2`)
