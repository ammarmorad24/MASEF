# Network Influence Metric — Agent Layer

## What Question Does Network Influence Answer?

> **"If an agent sends a message, how far does its influence actually reach, and how much does it depend on bottleneck intermediaries to get there?"**

Network Influence is a **communication-topology analyser**. It measures the structural power each agent holds in the multi-agent system — not based on what agents say, but purely on *who talks to whom* and *how reliably*. It is not a correctness checker — it identifies which agents are dominant, fragile, or isolated in the communication graph.

---

## Theoretical Background

The metric models the agent communication graph as a **directed graph (DiGraph)** where:
- Each **node** is an agent.
- Each **directed edge** `A → B` means agent A sends messages to agent B.

Standard graph-theoretic centrality measures (betweenness, closeness, degree) are combined with a purpose-built **broadcast influence** score that penalises paths routed through bottleneck nodes. This gives a richer picture than raw reachability alone.

### Why Not PageRank or HITS?

| Algorithm | Problem in this context |
|---|---|
| **PageRank** | Measures *received* authority. The orchestrator in a star topology scores lowest — backwards for influence analysis. |
| **HITS hub score** | Collapses to zero for source nodes in DAG-like structures, giving nonsensical 0.0 to structurally dominant agents. |
| **broadcast_influence** | Purpose-built: directly answers "how much of the network can this agent reliably influence?" using both graph structure and path quality. |

---

## Algorithm Pipeline

### 1. Graph Construction

The adjacency list (`agent_name → [target_agent, ...]`) is validated and converted into a directed graph. Self-loops are permitted. Nodes with no outgoing edges are added as isolated receivers.

### 2. Per-Agent Metrics

For each agent, the following metrics are computed:

#### Degree Metrics

| Metric | Formula | Meaning |
|---|---|---|
| `in_degree` | raw count | How many agents directly talk to this agent |
| `out_degree` | raw count | How many agents this agent directly talks to |
| `degree_centrality` | `(in + out) / (2 × (n−1))` | Normalised combined degree — comparable across graphs of different sizes |

#### Centrality Metrics

| Metric | Formula | Meaning |
|---|---|---|
| `betweenness_centrality` | fraction of all shortest paths passing through this node | High value → single point of failure or control. Normalised to `[0, 1]`. |
| `closeness_centrality` | inverse of mean shortest-path distance to all others | High value → can receive information quickly from anywhere |

#### Custom Metrics

**`broadcast_influence`** — measures how *reliably* an agent can broadcast to others, penalising paths that route through high-betweenness bottleneck nodes.

```
score(node) =  Σ_{t ∈ descendants(node)}  1 / (1 + bottleneck_load(path))
               ─────────────────────────────────────────────────────────────
                                     (n − 1)

where  bottleneck_load(path) = Σ betweenness(v)  for v in path[1:-1]
```

- A **direct edge** to a target contributes `1.0` (no intermediaries, no penalty).
- A path **through a high-betweenness node** contributes much less than `1.0`.
- **Unreachable targets** contribute `0.0`.
- Range: `[0.0, 1.0]`. `0.0` = no reachable targets. `1.0` = reaches all agents directly with no bottleneck dependency.

**`clustering_coefficient`** — fraction of an agent's neighbours that are also connected to each other (computed on the undirected projection). Measures local communication density and coalition tendency.

**`reachable_agents`** — count of agents reachable from this node via directed paths (i.e. descendants in the DiGraph). Does not include self.

---

### 3. System-Level Summary

| Field | Type | Description |
|---|---|---|
| `node_count` | int | Total number of agents in the graph |
| `edge_count` | int | Total number of directed communication edges |
| `density` | float `[0,1]` | `edges / max_possible_edges` |
| `diameter` | int or null | Longest shortest path (max over connected components with ≥2 nodes). `0` if all nodes are isolated. |
| `topology_class` | string | Heuristic topology label — see table below |
| `is_dag` | bool | `true` if no directed cycles exist |
| `weakly_connected` | bool | `true` if the graph is connected ignoring edge direction |
| `reciprocity` | float `[0,1]` | Fraction of edges that are bidirectional |
| `top_bottleneck` | string | Agent with the highest `betweenness_centrality` |
| `top_authority` | string | Agent with the highest `in_degree` |
| `top_broadcast` | string | Agent with the highest `broadcast_influence` score |

#### Topology Classifications

| Class | Condition |
|---|---|
| `star_out` | One hub broadcasts to all others; all others have no outgoing edges |
| `star_in` | All agents report to one authority; all others have no incoming edges |
| `ring` | Each node has exactly 1 in-edge and 1 out-edge, forming a single cycle |
| `chain` | Each node has ≤1 in-edge and ≤1 out-edge, weakly connected |
| `tree` | DAG whose undirected projection is a tree |
| `dag` | Directed acyclic graph (no cycles, not a tree) |
| `cyclic` | Has directed cycles, does not match ring pattern |
| `complete` | Every ordered pair of agents is connected |
| `single` | Only one agent (no edges possible) |
| `unknown` | Does not match any known pattern |

---

## Interpreting the Scores

### `broadcast_influence`

| Score | Meaning |
|---|---|
| **1.0** | Agent reaches all others directly, with no bottleneck dependency |
| **0.5–1.0** | Strong broadcast ability; some paths go through intermediaries |
| **0.1–0.5** | Limited reach or heavy dependence on bottleneck nodes |
| **0.0** | No reachable targets (isolated or all paths blocked) |

### `betweenness_centrality`

| Score | Meaning |
|---|---|
| **High (> 0.5)** | Agent is a critical relay — removing it would disconnect many paths |
| **Moderate (0.1–0.5)** | Agent sits on several but not all shortest paths |
| **Low (< 0.1)** | Agent is not a bottleneck; network would survive its removal |

### `closeness_centrality`

| Score | Meaning |
|---|---|
| **High (> 0.7)** | Agent can receive information from anywhere quickly |
| **Moderate (0.3–0.7)** | Agent is moderately well-connected |
| **Low (< 0.3)** | Agent is on the periphery; information arrives slowly |

---

## Output Schema — Field-by-Field Reference

### Top Level

| Field | Type | Description |
|---|---|---|
| `agent_metrics` | object | Per-agent metrics keyed by agent name |
| `system` | object | System-level topology summary |

### Per-Agent Metrics Entry

| Field | Type | Description |
|---|---|---|
| `in_degree` | int | Number of agents directly sending to this agent |
| `out_degree` | int | Number of agents this agent directly sends to |
| `degree_centrality` | float `[0,1]` | Normalised combined degree |
| `betweenness_centrality` | float `[0,1]` | Fraction of shortest paths passing through this agent |
| `closeness_centrality` | float `[0,1]` | Inverse mean shortest-path distance to all others |
| `broadcast_influence` | float `[0,1]` | Reliable broadcast score — penalises bottleneck-dependent paths |
| `clustering_coefficient` | float `[0,1]` | Local communication density among this agent's neighbours |
| `reachable_agents` | int | Count of agents reachable via directed paths (excludes self) |

### System Object

| Field | Type | Description |
|---|---|---|
| `node_count` | int | Total agents |
| `edge_count` | int | Total directed communication edges |
| `density` | float `[0,1]` | Graph density |
| `diameter` | int or null | Longest shortest path across components |
| `topology_class` | string | Heuristic topology label |
| `is_dag` | bool | Whether the graph is acyclic |
| `weakly_connected` | bool | Whether the graph is connected ignoring direction |
| `reciprocity` | float `[0,1]` | Fraction of bidirectional edges |
| `top_bottleneck` | string or null | Agent with highest betweenness centrality |
| `top_authority` | string or null | Agent with highest in-degree |
| `top_broadcast` | string or null | Agent with highest broadcast influence |

---

## Example Output

```json
{
  "agent_metrics": {
    "orchestrator": {
      "in_degree": 2,
      "out_degree": 3,
      "degree_centrality": 0.625,
      "betweenness_centrality": 0.5833,
      "closeness_centrality": 0.8333,
      "broadcast_influence": 0.7142,
      "clustering_coefficient": 0.3333,
      "reachable_agents": 3
    },
    "worker_a": {
      "in_degree": 1,
      "out_degree": 1,
      "degree_centrality": 0.25,
      "betweenness_centrality": 0.0833,
      "closeness_centrality": 0.5,
      "broadcast_influence": 0.2041,
      "clustering_coefficient": 0.0,
      "reachable_agents": 1
    }
  },
  "system": {
    "node_count": 4,
    "edge_count": 5,
    "density": 0.4167,
    "diameter": 3,
    "topology_class": "dag",
    "is_dag": true,
    "weakly_connected": true,
    "reciprocity": 0.0,
    "top_bottleneck": "orchestrator",
    "top_authority": "orchestrator",
    "top_broadcast": "orchestrator"
  }
}
```

---

## Special Cases

### Empty or Missing Adjacency List

```json
{ "error": "No adjacency_list found in agent layer result." }
```

Returned when the input dict has no `adjacency_list` key or it is empty.

### Empty Graph (No Nodes)

```json
{ "error": "Empty communication graph." }
```

Returned when the adjacency list yields zero nodes after graph construction.

### Single-Node Graph

- All centrality scores are `0.0` or `1.0` by convention (NetworkX behaviour).
- `diameter` returns `0` (no multi-node components).
- `topology_class` returns `"single"`.

### Disconnected Graph

- `weakly_connected` = `false`.
- `diameter` is the maximum diameter across all connected components with ≥ 2 nodes.
- Agents in isolated components will have `reachable_agents = 0` and `broadcast_influence = 0.0`.

---

## API Reference

### `compute_network_influence(agent_layer_result)`

Main entry point. Computes all per-agent and system-level metrics.

**Parameters**

| Name | Type | Description |
|---|---|---|
| `agent_layer_result` | dict | The full Agent Layer JSON (`AgentLayerResult.to_dict()`). Must contain an `adjacency_list` key. |

**Returns** — `dict` with keys `agent_metrics` and `system` (see schemas above), or `{"error": "..."}` on invalid input.

---

### `compute_session_network_influence(agent_layer_result, session_index=0)`

Convenience wrapper that attaches a `session_id` to the result.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `agent_layer_result` | dict | — | Same as `compute_network_influence` |
| `session_index` | int | `0` | Index into the `sessions` list to pull the session ID from |

**Returns** — Same as `compute_network_influence` plus a `session_id` key if the session at `session_index` exists.

---

## Layer Used

| Layer | What It Provides |
|---|---|
| **Agent Layer** | `adjacency_list` — the directed communication graph between agents |

---

## Design Decisions

1. **Broadcast influence over reachability** — Raw `reachable_agents` counts how many agents *can* be reached but ignores path reliability. `broadcast_influence` discounts paths through bottleneck nodes, giving a more accurate picture of fragile vs. robust influence.

2. **Betweenness computed once and reused** — The betweenness centrality dict is computed a single time and passed into `_broadcast_influence` for every node, avoiding O(n) redundant full-graph computations.

3. **Undirected clustering coefficient** — Clustering is computed on the undirected projection because directed triangles in typical agent topologies (e.g. orchestrator ↔ worker) are rare and the undirected version gives more meaningful coalition-density information.

4. **Safe diameter across disconnected components** — `_safe_diameter` iterates over weakly connected components and returns the maximum diameter among components with ≥ 2 nodes, rather than raising an exception on disconnected graphs.

5. **Heuristic topology classification** — The `_classify_topology` function applies ordered structural tests (complete → star → ring → chain → tree → dag → cyclic) to assign a human-readable label. This aids quick interpretation without requiring manual graph inspection.
