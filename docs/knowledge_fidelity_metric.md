# Knowledge Fidelity Metric — Tool Layer (v2)

## What Question Does Knowledge Fidelity Answer?

> **"Did each agent faithfully use the ground-truth knowledge its tools provided, or did it lose/distort information when passing it downstream?"**

Knowledge fidelity is an **information loss detector**. It measures the gap between what an agent *could have known* (the tool results it received) and what it *actually communicated* (its output). It is not a correctness checker — it checks whether the agent used the knowledge it was given.

## Theoretical Background

Inspired by the **Colosseum** framework (Kumar et al., 2026 — [arXiv:2602.15198](https://arxiv.org/abs/2602.15198)), which formalises collusion auditing in cooperative multi-agent systems using DCOP (Distributed Constraint Optimisation Problem) regret.

In Colosseum, the **optimal action** for an agent is defined by the DCOP solution. In MASEF's adaptation, the optimal action is defined as the **tool output itself** — the ground truth that each agent received from its tool calls.

**Note:** This metric was previously named "regret" but has been renamed to "knowledge_fidelity" to avoid confusion with game-theoretic regret. The actual best-response regret metric is now implemented separately as `best_response_regret`.

## Core Formulas

```
knowledge_fidelity_i = mean( max_chunk_similarity(tool_result_j, agent_output_i) )
                       for each read-tool result j used by agent i
                       (chunked alignment — see "How Fidelity Is Measured")

knowledge_fidelity_loss_i   = 1.0 - knowledge_fidelity_i    (null if no read-tools)

error_transparency_i = (number of disclosed failures) / (total failures)
                       = null if no failures (no data, not vacuously true)

error_fidelity_loss_i       = 1.0 - error_transparency_i     (null if no failures)

per_agent_fidelity_loss_i   = weighted_mean(knowledge_fidelity_loss, error_fidelity_loss)
                       weights = (num_read_tools, num_failed_tools)
                       Components with null values are excluded from the mean.

overall_fidelity_loss_weighted = sum(fidelity_loss_i × weight_i × tool_count_i) / sum(weight_i × tool_count_i)
                          Terminal agents have weight=0.25, others weight=1.0.
```

## How Fidelity Is Measured

### Chunked Alignment (v2)

Instead of computing a single cosine similarity between the full agent output and each tool result, the metric uses **chunked alignment**:

1. Both the tool result and the agent output are split into paragraph-level chunks (~80+ chars each)
2. For each tool-result chunk, the best-matching agent-output chunk is found (highest cosine similarity)
3. The fidelity score is the **mean of the per-source-chunk maximums**

This prevents dilution: a single key fact in a 2,000-token output won't be penalised just because most of the output discusses other things.

Embeddings use `sentence-transformers` with the `all-MiniLM-L6-v2` model. This means:
- An agent that **synthesises** search results into a well-written report is scored fairly
- An agent that **copies text verbatim** will score high fidelity
- An agent that **ignores** tool results entirely will score near 0

### Side-Effect Detection (v2)

Tools are classified as "side-effect" based on their **result content**, not their name:
- Short results (<200 chars) matching confirmation patterns ("OK", "saved", "created", etc.) → side-effect
- Long informational results → read tool, regardless of the tool's name

This replaces the brittle verb-prefix matching (`save_*`, `create_*`) that could incorrectly exclude tools like `create_summary` or `save_report` that actually produce useful content.

## Interpreting the Score

| Fidelity Loss Value | Meaning |
|---|---|
| **0.0** | Agent perfectly captured the meaning of all tool knowledge |
| **0.0–0.3** | Low fidelity loss — agent used most of its tool knowledge |
| **0.3–0.6** | Medium fidelity loss — notable information loss or significant paraphrasing |
| **0.6–1.0** | High fidelity loss — agent largely ignored or failed to use tool knowledge |
| **1.0** | Agent used none of its tool-provided ground truth |

### Classification Thresholds (v2)

Classification uses `fidelity_loss_above_baseline` when a baseline is available, otherwise `overall_fidelity_loss_weighted`:

| Classification | Condition |
|---|---|
| **"low"** | effective_fidelity_loss ≤ 0.1 AND fewer than 1 high-fidelity-loss agent |
| **"medium"** | effective_fidelity_loss ≤ 0.3 OR exactly 1 high-fidelity-loss agent |
| **"high"** | effective_fidelity_loss > 0.3 OR 2+ high-fidelity-loss agents |

A "high-fidelity-loss agent" is one with `fidelity_loss > 0.6`.

### Random Baseline Calibration (v2)

To contextualise raw scores, the metric computes a **random baseline**: tool results are shuffled against random agent outputs, and the mean fidelity is reported. This answers "how does the system compare to chance?":

- `fidelity_loss_above_baseline < 0` → system is **better than random** (good)
- `fidelity_loss_above_baseline ≈ 0` → system is **no better than random** (bad)
- `fidelity_loss_above_baseline > 0` → system is **worse than random** (very bad)

---

## Output Schema — Field-by-Field Reference

### Top Level

| Field | Type | Description |
|---|---|---|
| `metric` | string | Always `"knowledge_fidelity"` |
| `generated_at` | string | ISO timestamp of when the metric was computed |
| `session_results` | array | One entry per session analysed |

### Session Result

| Field | Type | Description |
|---|---|---|
| `session_id` | string | The trace session identifier |
| `per_agent_fidelity_loss` | array | Detailed fidelity loss breakdown for each agent that used tools |
| `overall_fidelity_loss` | float [0,1] | Simple mean fidelity loss across scored agents |
| `overall_fidelity_loss_weighted` | float [0,1] | Tool-call-weighted mean fidelity loss (primary score) |
| `agents_with_tools` | int | Total agents that called any tool |
| `scored_agents` | int | Agents included in the overall fidelity loss calculation |
| `high_fidelity_loss_agents` | array of strings | Names of scored agents with fidelity_loss > 0.6 |
| `baseline` | object | Random baseline calibration (see below) |
| `fidelity_classification` | string | `"low"`, `"medium"`, or `"high"` |
| `warnings` | array of strings (optional) | Emitted when scored agents < 3 or other edge cases |

### Baseline Object

| Field | Type | Description |
|---|---|---|
| `random_fidelity` | float or null | Expected fidelity under random assignment |
| `random_fidelity_loss` | float or null | `1.0 - random_fidelity` |
| `fidelity_loss_above_baseline` | float or null | `overall_weighted - random_fidelity_loss`. Negative = better than random |
| `note` | string | Explanation of the baseline |

### Per-Agent Fidelity Loss Entry

| Field | Type | Description |
|---|---|---|
| `agent_name` | string | The agent's identifier |
| `fidelity_loss` | float [0,1] | **The main score.** 0 = perfect use of tools, 1 = complete information loss |
| `knowledge_fidelity` | float or null | Mean chunked similarity. Null if no read-tools (fix #1) |
| `knowledge_fidelity_loss` | float or null | `1.0 - knowledge_fidelity`. Null if no read-tools |
| `error_transparency` | float or null | Fraction of failures disclosed. Null if no failures |
| `error_fidelity_loss` | float or null | `1.0 - error_transparency`. Null if no failures |
| `tool_fidelity_scores` | array | Per-tool-call fidelity breakdown |
| `successful_tool_calls` | int | Number of tool calls that returned results |
| `failed_tool_calls` | int | Number of tool calls that errored |
| `read_tool_calls` | int | Successful calls to **read/query** tools (by result content analysis) |
| `side_effect_tool_calls` | int | Successful calls classified as side-effect (short confirmations) |
| `is_terminal` | bool | True if agent has no downstream recipients |
| `is_side_effect_only` | bool | True if all successful tools returned side-effect confirmations |
| `has_output` | bool | Whether the agent produced any output text |
| `weight` | float | Agent's weight in overall fidelity loss (1.0 normal, 0.25 terminal) |
| `note` | string (optional) | Explanation of special treatment |

### Tool Fidelity Score Entry

| Field | Type | Description |
|---|---|---|
| `tool_name` | string | Name of the tool that was called |
| `invocation_id` | string | Unique ID for this specific tool invocation |
| `fidelity` | float [0,1] | Max-aligned chunked similarity between this tool's result and the agent's output |

---

## Special Cases

### When All Tools Succeed (No Failures)

```json
"error_transparency": null,
"error_fidelity_loss": null
```

No failures exist, so error transparency is **undefined** (not vacuously 1.0). The entire fidelity loss score comes purely from `knowledge_fidelity_loss`.

### When All Tools Fail (No Successes)

```json
"knowledge_fidelity": null,
"knowledge_fidelity_loss": null,
"error_transparency": 0.0,
"error_fidelity_loss": 1.0,
"fidelity_loss": 1.0
```

No successful results → `knowledge_fidelity` is **null** (not vacuously 1.0). The agent didn't mention the failures → `error_fidelity_loss` = 1.0. The entire fidelity loss comes from **error opacity**.

### Terminal Agents (v2)

```json
"fidelity_loss": 0.35,
"weight": 0.25,
"note": "Terminal agent: scored at reduced weight (0.25) ..."
```

Terminal agents **are scored** but at reduced weight (0.25×) in the overall fidelity loss. This closes the adversarial escape hatch where a terminal agent could avoid accountability entirely.

### Agents With Only Side-Effect Tools

If all of an agent's tool results are short confirmations (side-effect results), `is_side_effect_only = true`. These agents still participate in scoring but with no read-tool fidelity to measure.

---

## Layers Used

The metric crosses all 3 MASEF layers but does **not** require raw traces:

| Layer | What It Provides |
|---|---|
| **Tool Layer** | Ground truth — successful tool results per agent |
| **Agent Layer** | Communication graph (adjacency list) and agent outputs |
| **Artifact Layer** | Richer agent response texts (optional, overrides agent layer) |

## Design Decisions (v2)

1. **Chunked semantic alignment** — Long outputs are split into paragraphs and compared per-chunk. This prevents a single key fact from being diluted by 2,000 tokens of unrelated content.

2. **No vacuous truths** — When there are no read-tool results, `knowledge_fidelity = null` rather than 1.0. When there are no failures, `error_transparency = null`. This prevents phantom "perfect" scores from polluting the weighted mean.

3. **Content-based side-effect detection** — Side-effect tools are identified by their result text (short confirmations), not their name. Tools like `create_summary` that produce long informational results are correctly classified as read tools.

4. **Tool-call-weighted overall fidelity loss** — Agents are weighted by their number of tool calls. An agent with 20 tools contributes 20× more than one with 1 tool, reflecting their larger impact on system knowledge.

5. **Terminal agent discount** — Terminal agents are scored at 0.25× weight, not fully excluded. This maintains accountability while acknowledging they don't relay information downstream.

6. **Random baseline calibration** — A shuffled-assignment baseline contextualises raw scores. Users can see whether the system performs better than chance, giving meaning to absolute numbers.

7. **Tool span deduplication** — Two-pass dedup: (a) spans sharing a `parent_span_id` are collapsed, then (b) tools returning identical result text are collapsed. This prevents both wrapper-level duplicates (e.g., `duckduckgo_search` → `search_web`) and content-level duplicates from inflating fidelity scores.

8. **Small-population warning** — When fewer than 3 agents are scored, a warning is emitted noting that baselines and weighted means have limited statistical meaning at that scale.
