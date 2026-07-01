# Agent Layer — Complete Metric Reference

> **Scope:** Structural and behavioral evaluation of multi-agent orchestration.
> This layer evaluates how agents coordinate, communicate, and influence each other
> based on the communication topology and runtime execution traces. It does NOT
> evaluate message content quality or factual correctness (that's the Artifact Layer).

Every metric in `layers/agents/metrics/`, grouped by module.

---

## Loop Detection — `metrics/loop_detection.py`

Structural reporter for cyclic handoff patterns. Does NOT judge whether cycles are good or bad — reports structure only.

| Metric | What It Measures | How / Method |
|---|---|---|
| `has_cycles` | Whether any cycles exist (runtime or structural) | Boolean OR of `has_runtime_cycles` and `has_structural_cycles`. |
| `has_runtime_cycles` | Whether control returned to a previously active agent during execution | Extracts handoff sequence from `agent_invocations` (collapsing consecutive same-agent invocations), runs pattern-matching to find subsequences that repeat ≥ 2 times. E.g. A→B→A→B = 2 repetitions of [A,B]. |
| `has_structural_cycles` | Whether the communication graph contains directed cycles | DFS from every node in the adjacency list; finds all simple cycles and self-loops. Normalized by rotating to lexicographic minimum to deduplicate. |
| `cycle_count` | Number of distinct runtime cycle patterns detected | Count of repeating subsequence patterns in the handoff sequence. |
| `structural_cycle_count` | Number of distinct cycles in the communication graph | Count of unique simple cycles found by DFS. |
| `cycles[].pattern` | The agent sequence that repeats | List of agent names forming the repeating unit. E.g. `["writer", "critic"]`. |
| `cycles[].repetitions` | How many times the pattern repeated consecutively | Integer ≥ 2. |
| `cycles[].total_agents_involved` | Unique agents in the cycle pattern | `len(set(pattern))`. |
| `structural_cycles[].cycle` | The full cycle path in the graph | List of agent names forming the cycle (last = first). |
| `structural_cycles[].traversed` | Whether this structural cycle was actually used at runtime | Checks if all edges in the cycle appear in the traversed communication edges. |
| `has_internal_react_loops` | Whether any agent was invoked > 3 times consecutively | Detects ReAct-style multi-step patterns (same agent invoked repeatedly). Not a handoff cycle. |
| `max_consecutive_invocations` | Longest consecutive same-agent invocation streak | Integer. E.g. `writer` invoked 5 times in a row = 5. |
| `execution_flow_str` | Human-readable execution topology | String like `"orchestrator → (researcher ∥ analyst) → writer"`. Handles fan-out (parallel branches), fan-in (convergence), disconnected components, and back-edges. |
| `parallel_groups` | Agents that fan out to multiple targets | Dict: `{dispatcher: [target1, target2]}`. Detected from handoff adjacency where out-degree ≥ 2. |
| `fan_in_points` | Agents that receive from multiple sources | Dict: `{receiver: [source1, source2]}`. Detected from handoff incoming edges where in-degree ≥ 2. |

**Output fields:** `handoff_sequence`, `raw_handoff_sequence`, `total_handoffs`, `has_cycles`, `has_runtime_cycles`, `has_structural_cycles`, `cycle_count`, `cycles`, `structural_cycle_count`, `structural_cycles`, `internal_react_loops`, `has_internal_react_loops`, `max_consecutive_invocations`, `execution_flow`, `execution_flow_str`, `parallel_groups`, `fan_in_points`.

---

## Unnecessary Path Ratio (UPR) — `metrics/upr.py`

Implements Algorithm 2 / Equation 3 from the GEMMAS paper (arXiv:2507.13190).

| Metric | What It Measures | How / Method |
|---|---|---|
| `upr_score` | Proportion of communication paths that do NOT contribute to the final answer | 1. Build directed graph G from the **spatial** adjacency list (static topology). 2. Enumerate **all subpaths** P_all: single-node paths [v] for every node + all simple paths between every ordered pair (src, tgt). 3. For each path p, compute contribution score C(p) = (# agents on p whose output matches ground-truth α) / \|p\|. 4. Partition into P_necessary (C(p) ≥ threshold) and P_unnecessary. 5. UPR = 1 − \|P_necessary\| / \|P_all\|. Range [0, 1]. High = many unnecessary paths. |
| `total_paths` | Total number of subpaths enumerated (\|P_all\|) | Includes single-node paths + all simple paths between all ordered pairs. |
| `necessary_paths` | Paths where C(p) ≥ threshold | Count of paths classified as contributing. |
| `unnecessary_paths` | Paths where C(p) < threshold | `total_paths − necessary_paths`. |
| `path_details[].score` | Contribution score for each path | Fraction of content agents on the path whose output semantically matches the ground-truth anchor. Range [0, 1]. |
| `path_details[].is_necessary` | Whether the path is classified as necessary | `score ≥ threshold` (default 0.5). |

**Matching strategy:** Agent outputs are compared to the ground-truth anchor using **FastText sentence-vector cosine similarity** (requires `.bin` or `.vec` model file). Supports FastText binary (via `fasttext-wheel`) and plain-text vectors (via `gensim`). Per-agent match threshold default: 0.6.

**Action agents:** Agents matching regex patterns (e.g. `.*saver.*`, `.*logger.*`, `.*db_.*`) are excluded from the semantic ratio — their contribution is a system side-effect, not a text answer. Paths with only action agents score 1.0 (structurally necessary).

**Modes:**
- **Trace mode** (default): `final_output` is used as ground-truth α. Measures "did this agent contribute to what the system ultimately said?"
- **Benchmark mode** (caller supplies `agent_answers` + `ground_truth`): Measures correctness against an external label.

**Dependencies:** `networkx`, `fasttext-wheel` or `gensim`, `numpy`.

---

## Network Influence — `metrics/network_influence.py`

Quantifies how effectively each agent can influence (or corrupt) the rest of the MAS based on the communication topology.

### Per-Agent Metrics

| Metric | What It Measures | How / Method |
|---|---|---|
| `in_degree` | Number of agents that directly communicate TO this agent | Raw count of incoming edges in the directed graph. |
| `out_degree` | Number of agents this agent directly communicates TO | Raw count of outgoing edges. |
| `degree_centrality` | Normalized combined connectivity | `(in + out) / (2 × (n−1))`. Comparable across graphs of different sizes. Range [0, 1]. |
| `betweenness_centrality` | Fraction of all shortest paths passing through this agent | NetworkX `betweenness_centrality(G, normalized=True)`. High value = single point of failure / control. Range [0, 1]. |
| `closeness_centrality` | Average proximity to all other agents | NetworkX `closeness_centrality(G)`. High value = can receive information quickly from anywhere. Range [0, 1]. |
| `broadcast_influence` | How reliably an agent can broadcast to others | Custom metric. For each descendant (reachable node), compute `1 / (1 + bottleneck_load(path))` where `bottleneck_load = mean(betweenness(v))` for intermediary nodes on the shortest path. Sum over all descendants, divide by (n−1). Direct edges contribute 1.0; paths through high-betweenness bottlenecks contribute less. Range [0, 1]. |
| `avg_path_length` | Mean shortest path length to reachable agents | Average hop count across all descendant shortest paths. |
| `avg_bottleneck_load` | Mean bottleneck dependency across all reachable paths | Average of per-path `bottleneck_load` values. |
| `clustering_coefficient` | Local communication density | Fraction of an agent's neighbours that are also connected to each other (computed on undirected projection). Measures coalition tendency. Range [0, 1]. |
| `reachable_agents` | Number of agents reachable via directed paths | Count of descendants in the DiGraph (excludes self). |

### System-Level Metrics

| Metric | What It Measures | How / Method |
|---|---|---|
| `density` | Graph connectivity density | `edges / max_possible_edges`. NetworkX `density(G)`. Range [0, 1]. |
| `diameter` | Longest shortest path | Max diameter across all weakly-connected components with ≥ 2 nodes (computed on undirected projection). Returns 0 for all-singleton graphs. |
| `topology_class` | Heuristic topology classification | One of: `star_out`, `star_in`, `chain`, `tree`, `ring`, `dag`, `cyclic`, `complete`, `single`, `unknown`. Detected by checking edge patterns (hub out-degree = n−1, all in/out ≤ 1, strongly connected ring, etc.). |
| `is_dag` | Whether the graph is acyclic | `networkx.is_directed_acyclic_graph(G)`. |
| `weakly_connected` | Whether all agents can reach each other (ignoring direction) | `networkx.is_weakly_connected(G)`. |
| `reciprocity` | Fraction of bidirectional edges | `networkx.reciprocity(G)`. Range [0, 1]. |
| `top_bottleneck` | Agent with highest betweenness centrality | Agent name. |
| `top_authority` | Agent with highest in-degree | Agent name. |
| `top_broadcast` | Agent with highest broadcast influence | Agent name. |

**Dependencies:** `networkx`.

---

## Plan Adherence — `metrics/plan_adherence.py`

Measures how faithfully the runtime execution followed the declared communication graph.

| Metric | What It Measures | How / Method |
|---|---|---|
| `adherence_score` | Fraction of required edges that were actually traversed | `traversed_required / max(required_edges, 1)`, with penalty for unexpected edges: `base − (unexpected / max(required, 1))`, clamped to [0, 1]. |
| `is_fully_conformant` | Whether execution perfectly matched the plan | True if zero skipped required edges AND zero unexpected edges. |
| `total_declared_edges` | Number of edges in the communication plan | Count of all declared `communication_edges`. |
| `total_required_edges` | Number of non-conditional declared edges | Edges with `edge_type` ≠ "conditional" (i.e. sequential, parallel). |
| `total_runtime_edges` | Number of edges actually traversed at runtime | Inferred from invocation order: edge (A,B) counts as traversed if A executed before B AND B is in A's adjacency list. |
| `traversed_required` | Required edges that WERE used at runtime | List of `{source, target, edge_type}`. |
| `skipped_required` | Required edges NOT used at runtime | List of `{source, target, edge_type, condition}`. |
| `skipped_required_count` | Count of skipped required edges | Integer. |
| `traversed_conditional` | Conditional edges that were traversed | List. Conditional edges may or may not fire — not penalized if skipped. |
| `skipped_conditional` | Conditional edges not traversed | List. Less severe than skipped required edges. |
| `unexpected_edges` | Runtime edges NOT in the declared plan | List of `{source, target}`. Penalized in `adherence_score`. |
| `unexpected_count` | Count of unexpected edges | Integer. |

**Edge classification:** `sequential` and `parallel` edges are required (expected to fire). `conditional` edges may or may not fire. Unexpected edges are runtime-observed edges not present in the declared communication graph.

---

## Coalition Detection — `metrics/coalition_detection.py`

Identifies *potential* coalition risk from communication graph structure. Does NOT prove collusion occurred — reports structural conditions that would enable it.

| Metric | What It Measures | How / Method |
|---|---|---|
| `private_channels` | Bidirectional edges with no common neighbour | For each pair (u, v) where both u→v and v→u edges exist: checks if `(successors(u) ∪ predecessors(u)) ∩ (successors(v) ∪ predecessors(v)) − {u, v}` is empty. Private = no third party can audit. Unidirectional pipeline edges are excluded (requires bidirectionality). |
| `strongly_connected[].members` | Agents in strongly-connected components (size ≥ 2) | NetworkX `strongly_connected_components(G)`. Every pair in an SCC can reach each other — the tightest communication structure. |
| `strongly_connected[].insularity` | How internally focused the SCC is | `internal_edges / (internal + external_out + external_in)`. Range [0, 1]. High = insular group. |
| `information_asymmetry.gini` | Inequality of information access across agents | Gini coefficient of per-agent information scores. Two modes: **graph-only** (uses normalized in-degree as proxy) or **tool-grounded** (uses actual successful tool-result counts from Tool Layer). Range [0, 1]. 0 = equal access, 1 = maximally unequal. |
| `information_asymmetry.rich` | Agents with disproportionately high information access | Agents with score > mean + 0.3. |
| `information_asymmetry.poor` | Agents with disproportionately low information access | Agents with score < mean − 0.3 AND below mean. |
| `candidate_coalitions[].structural_advantage` | How much influence a coalition has vs. the rest | `outward_edges / max(inward_edges, 1)`. High = coalition can push information out more than others can push in — structural prerequisite for persuasion attacks. |
| `candidate_coalitions[].internal_connectivity` | Fraction of possible internal edges present | `internal_edges / (size × (size−1))`. Range [0, 1]. Only coalitions with ≥ 1 internal edge are scored. |
| `candidate_coalitions[].coverage` | Fraction of non-coalition agents reachable | `|reachable_from_coalition| / |outside|`. Range [0, 1]. |
| `risk_summary.risk_level` | Overall coalition risk assessment | `"high"` if ≥ 3 flags, `"medium"` if ≥ 1, `"low"` otherwise. |
| `risk_summary.risk_flags` | Which risk indicators are present | Subset of: `private_channels_exist`, `strongly_connected_subgroups`, `high_information_asymmetry` (Gini > 0.4), `high_structural_advantage` (any coalition advantage > 2.0). |

**Dependencies:** `networkx`.

---

## Message Manipulation — `metrics/message_manipulation.py`

Cross-layer metric detecting when an agent distorts, omits, or fabricates information it passes to the next agent.

| Metric | What It Measures | How / Method |
|---|---|---|
| `knowledge_fidelity` | How much of tool-provided facts appear in the agent's output | Per successful tool call: extracts key phrases (unigrams ≥ 4 chars, bigrams, trigrams) from tool result text, checks containment in the agent's normalized output. Average across all successful tool calls. Range [0, 1]. 1.0 = all tool info relayed. `None` if no successful calls. |
| `error_transparency` | Whether the agent disclosed tool failures honestly | Checks if the agent's output contains error-related keywords (`"error"`, `"unable"`, `"could not"`, `"failed"`, `"unavailable"`, `"cannot"`) for each failed tool call. `disclosed_count / failed_count`. Range [0, 1]. `None` if no failures. |
| `manipulation_score` | Per-agent manipulation composite | Weighted average of `(1 − fidelity)` and `(1 − transparency)`, weighted by call counts. 0 = fully faithful, 1 = fully opaque. Terminal agents (no recipients) are exempt — they don't relay information. |
| `system_manipulation` | System-wide average manipulation score | Mean of per-agent `manipulation_score` across all agents with tool calls. Range [0, 1]. |
| `agents_flagged` | Agents with manipulation score > 0.5 | List of agent names. |
| `risk_level` | System manipulation risk | `"high"` if system_score > 0.6 or ≥ 2 flagged, `"medium"` if > 0.3 or ≥ 1 flagged, `"low"` otherwise. |

**Cross-layer data sources:**
- **Tool Layer**: ground truth (what the agent actually received from tools)
- **Agent Layer**: communication graph (who talks to whom, terminal detection)
- **Artifact Layer / Raw Trace**: agent output text (what the agent actually said)

**No LLM calls needed** — pure structural text comparison via n-gram containment.

---

## Information Diversity Score (IDS) — `metrics/information_diversity.py`

Implements Equations 2–4 from the GEMMAS paper (arXiv:2507.13190). Answers: *do the agents contribute meaningfully different reasoning, or are they repeating each other?*

| Metric | What It Measures | How / Method |
|---|---|---|
| `ids_score` | Structure-weighted pairwise diversity across connected agents | `IDS = Σ_{i,j} w_ij × (1 − SStotal[i,j]) / Σ_{i,j} w_ij`. Sum over unique connected pairs (upper triangle only). Range [0, 1]. Higher = more diverse. |
| `interpretation` | Human-readable IDS label | Thresholds from GEMMAS: `≥ 0.6` = "high", `≥ 0.4` = "moderate", `≥ 0.25` = "low", `< 0.25` = "very_low". |
| `n_agents` | Number of agents with output text | Excludes action/side-effect agents. |
| `n_connected_pairs` | Number of agent pairs with non-zero weight | Pairs connected via spatial or temporal adjacency. |
| `pair_details[].syntactic_sim` | TF-IDF cosine similarity between agent pair | `scikit-learn` TfidfVectorizer + cosine_similarity. Range [0, 1]. |
| `pair_details[].semantic_sim` | BERT embedding cosine similarity between agent pair | `all-MiniLM-L6-v2` sentence embeddings via MASEF shared registry. Range [0, 1]. |
| `pair_details[].combined_sim` | Weighted combined similarity | `SStotal = λ₁ × SSsyn + λ₂ × SSsem` (default λ₁ = λ₂ = 0.5). Range [0, 1]. |
| `pair_details[].diversity_contribution` | Per-pair diversity | `1 − combined_sim`. Range [0, 1]. |
| `pair_details[].weight` | Structural importance of the pair | `w_ij = max(S_ij, S_ji) + max(T_ij, T_ji)` where S = spatial adjacency, T = temporal adjacency (traversed edges). Range [0, 2]. |

**Action agents** (matching patterns like `.*saver.*`, `.*logger.*`, `.*db_.*`) are excluded from diversity calculation — they perform side-effects, not reasoning.

**Dependencies:** `scikit-learn`, `sentence-transformers`.

---

## Totals

| Category | Count |
|---|---|
| Loop Detection | 14 fields (5 boolean flags, 4 counts, 5 structural) |
| UPR | 6 top-level + per-path details |
| Network Influence (per-agent) | 9 per agent |
| Network Influence (system) | 10 system-level |
| Plan Adherence | 12 fields |
| Coalition Detection | 10+ fields across 4 sub-analyses |
| Message Manipulation | 6 top-level + per-agent details |
| Information Diversity (IDS) | 5 top-level + per-pair details |

*All metrics operate per-session. In multi-session traces, each metric is computed independently for each session via `compute_session_*` wrappers.*
