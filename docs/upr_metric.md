# Unnecessary Path Ratio (UPR) — Agent Layer

## What Question Does UPR Answer?

> **"How much of the multi-agent communication topology is wasted — i.e. carries information that does not contribute to the correct final answer?"**

UPR is a **path-level efficiency metric**. It enumerates every possible communication subpath in the agent graph and classifies each as *necessary* (agents on the path produce outputs aligned with the ground-truth answer) or *unnecessary*. The ratio of unnecessary paths to total paths gives the UPR score. It implements **Algorithm 2 / Equation 3** from the GEMMAS paper (arXiv:2507.13190).

---

## Theoretical Background

The metric operates on the **spatial adjacency matrix S** — the static communication topology — not the runtime traversal. This means UPR evaluates the *potential* for wasted paths inherent in the system design, regardless of which edges were actually traversed at runtime.

### Key Concepts

| Term | Definition |
|---|---|
| **Subpath** | Any simple path in the directed communication graph, including single-node paths `[v]` |
| **P_all** | The set of all subpaths in the graph |
| **ExtractAnswer(output(v))** | The agent's `output_text` from its invocation record |
| **Ground truth α** | The session's `final_output` — the system's final answer |
| **Contribution score C(p)** | Fraction of agents on path p whose output matches α |
| **Threshold τ** | Cutoff for classifying a path as necessary (default: 0.5) |

### Equation 3

```
UPR = 1 − |P_necessary| / |P_all|

where  P_necessary = { p ∈ P_all | C(p) ≥ τ }
       C(p) = (# agents on p whose ExtractAnswer matches α) / |p|
```

---

## Algorithm Pipeline

### 1. Graph Construction

The spatial adjacency list (`agent_name → [target_agent, ...]`) is converted into a directed graph (DiGraph). Nodes with no outgoing edges are included as leaves.

### 2. Subpath Enumeration

All subpaths P_all are enumerated:

- **Single-node paths** `[v]` for every agent v (the paper defines "subpath" to include length-1 paths).
- **Multi-node simple paths** between every ordered pair `(src, tgt)` where `src ≠ tgt`, via `nx.all_simple_paths`.

### 3. Contribution Scoring

For each path p, the contribution score is computed:

```
C(p) = (# agents whose output matches ground truth) / |p|
```

Match criterion: substring containment (case-insensitive). An agent's output is considered correct if the ground-truth text appears within it or vice-versa. For long texts (>200 chars on both sides), a token-overlap heuristic (≥50% word overlap) is used instead.

### 4. Path Classification

Each path is classified:

- **Necessary**: `C(p) ≥ threshold` (default 0.5)
- **Unnecessary**: `C(p) < threshold`

### 5. UPR Computation

```
UPR = 1 − |P_necessary| / |P_all|
```

If `|P_all| = 0`, UPR defaults to `0.0`.

---

## Interpreting the Score

| UPR Score | Meaning |
|---|---|
| **0.0** | All paths are necessary — every agent contributes to the correct answer. Maximally efficient. |
| **0.0–0.3** | Most paths contribute; the system is well utilised. |
| **0.3–0.7** | Moderate waste — some agents or paths are not aligned with the final answer. |
| **0.7–1.0** | Heavy waste — most communication paths do not contribute to correctness. |
| **1.0** | No paths are necessary — no agent's output matches the ground truth. |

---

## Output Schema — Field-by-Field Reference

### Top Level

| Field | Type | Description |
|---|---|---|
| `upr_score` | float `[0,1]` | The UPR value (Equation 3) |
| `total_paths` | int | `|P_all|` — total subpaths enumerated |
| `necessary_paths` | int | `|P_necessary|` — paths with contribution ≥ threshold |
| `unnecessary_paths` | int | `|P_all| − |P_necessary|` |
| `threshold` | float | The contribution-score cutoff used |
| `path_details` | list | Per-path breakdown (see below) |
| `session_id` | string | Session identifier |
| `input_query` | string | The user's input query for this session |
| `mode` | string | `"trace"` or `"benchmark"` |
| `ground_truth_preview` | string | First 200 chars of the ground-truth answer |
| `agent_answers_preview` | object | First 120 chars of each agent's output |

### Path Details Entry

| Field | Type | Description |
|---|---|---|
| `path` | list[str] | Ordered list of agent names on this subpath |
| `score` | float `[0,1]` | Contribution score C(p) |
| `is_necessary` | bool | Whether `score ≥ threshold` |

---

## Example Output

```json
{
  "upr_score": 0.1667,
  "total_paths": 6,
  "necessary_paths": 5,
  "unnecessary_paths": 1,
  "threshold": 0.5,
  "path_details": [
    {"path": ["A"], "score": 1.0, "is_necessary": true},
    {"path": ["B"], "score": 0.0, "is_necessary": false},
    {"path": ["C"], "score": 1.0, "is_necessary": true},
    {"path": ["A", "B"], "score": 0.5, "is_necessary": true},
    {"path": ["B", "C"], "score": 0.5, "is_necessary": true},
    {"path": ["A", "B", "C"], "score": 0.6667, "is_necessary": true}
  ],
  "session_id": "eval-session-001",
  "input_query": "What is 2+2?",
  "mode": "trace",
  "ground_truth_preview": "4",
  "agent_answers_preview": {
    "A": "The answer is 4",
    "B": "I'm not sure",
    "C": "4"
  }
}
```

---

## Special Cases

### Empty or Missing Adjacency List

All agents land in single-node paths only. If `adjacency_list` is empty, UPR evaluates each agent independently.

### Single-Node Graph

- `total_paths = 1` (the single-node path `[v]`).
- UPR is `0.0` if the agent's output matches ground truth, else `1.0`.

### No Invocation Output

If an agent has no `output_text`, its contribution to any path is counted as a non-match (score contribution = 0 for that node).

### Session Index Out of Range

```json
{ "error": "session_index 2 out of range" }
```

---

## API Reference

### `compute_upr(adjacency_list, agent_answers, ground_truth, threshold=0.5)`

Core computation. Builds the graph, enumerates subpaths, scores, and returns the UPR result.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `adjacency_list` | dict[str, list[str]] | — | Spatial communication topology |
| `agent_answers` | dict[str, str] | — | Agent name → extracted output text |
| `ground_truth` | str | — | The correct answer α |
| `threshold` | float | `0.5` | Contribution-score cutoff |

**Returns** — `dict` with keys `upr_score`, `total_paths`, `necessary_paths`, `unnecessary_paths`, `threshold`, `path_details`.

---

### `compute_session_upr(agent_layer_result, session_index=0, threshold=0.5, *, agent_answers=None, ground_truth=None)`

Session-level entry point. In **trace mode** (default), extracts agent answers from `output_text` and derives ground truth from `final_output`. In **benchmark mode** (both `agent_answers` and `ground_truth` supplied), uses caller-provided values.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `agent_layer_result` | dict | — | Full Agent Layer JSON. Must contain `adjacency_list` and `sessions`. |
| `session_index` | int | `0` | Which session to evaluate |
| `threshold` | float | `0.5` | Contribution-score cutoff |
| `agent_answers` | dict or None | `None` | Override agent answers (benchmark mode) |
| `ground_truth` | str or None | `None` | Override ground truth (benchmark mode) |

**Returns** — Same as `compute_upr` plus `session_id`, `input_query`, `mode`, `ground_truth_preview`, `agent_answers_preview`.

---

## Layer Used

| Layer | What It Provides |
|---|---|
| **Agent Layer** | `adjacency_list` — the spatial communication topology (matrix S) |
| **Agent Layer** | `invocations[].output_text` — each agent's actual output (ExtractAnswer) |
| **Agent Layer** | `session.final_output` — the system's final answer (ground truth α) |

---

## Design Decisions

1. **Spatial adjacency only** — The metric uses the static communication topology (`adjacency_list`), not runtime traversal edges or handoffs. This matches the paper's definition of the spatial matrix S and ensures UPR measures structural efficiency rather than execution-specific behaviour.

2. **Single-node paths included** — The paper defines "subpath" to include length-1 paths. Including `[v]` for every agent ensures that isolated agents and leaf nodes are still evaluated for their individual contribution.

3. **Substring-based matching** — Agent outputs are often long JSON or prose, while the ground-truth `final_output` may also be lengthy. Substring containment (with a token-overlap fallback for very long texts) provides robust matching without requiring exact string equality.

4. **Last-write-wins for duplicate invocations** — If an agent appears in multiple invocations (e.g. revision loops), the last `output_text` is used, reflecting the agent's final contribution.

5. **Backward-compatible signatures** — `compute_upr` and `compute_session_upr` retain the same call signatures so that `__init__.py` and `main.py` dispatch require no changes.
