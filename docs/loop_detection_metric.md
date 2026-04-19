# Loop Detection — Agent Layer Metric

## What Question Does Loop Detection Answer?

> **"Are agents stuck in repetitive communication patterns that might indicate inefficient coordination or potential gaming of the system?"**

Loop detection identifies cyclic handoff patterns in multi-agent execution. It reports structural loops without judging their value—determining whether a cycle is beneficial or problematic requires cross-layer analysis (content progression, quality improvement).

## Detection Components

### 1. Runtime Cycle Detection

Analyzes the actual execution sequence to find repeating patterns:

- **Handoff sequence**: Extracts agent invocation order, filtering out consecutive duplicates (A→A→A becomes just A)
- **Pattern matching**: Identifies subsequences that repeat immediately (e.g., [writer, critic, writer, critic])
- **Cycle metrics**: For each detected pattern, reports:
  - Pattern: the repeating agent sequence (e.g., ["writer", "critic"])
  - Start index: where the cycle begins in the sequence
  - Repetitions: how many times the pattern repeats
  - Total agents involved: unique agents in the pattern

### 2. Structural Cycle Analysis

Examines the declared communication graph for potential cycles:

- **Self-loops**: Direct A→A edges
- **Graph cycles**: Paths that return to starting agent (A→B→C→A)
- **Normalization**: Cycles are canonicalized by starting with lexicographically smallest node
- **Traversal check**: Verifies whether declared structural cycles were actually traversed at runtime

### 3. Execution Flow Representation

Builds a detailed representation of the execution structure:

- **Parallel groups**: Fan-out patterns where one agent invokes multiple agents simultaneously (A → [B, C])
- **Fan-in points**: Convergence patterns where multiple agents invoke the same agent ([B, C] → D)
- **Component separation**: Handles disconnected subgraphs in the execution flow
- **Flow notation**: Uses "→" for sequential, "∥" for parallel, and "---" for component separators

## Important Distinctions

The metric deliberately excludes certain patterns that are NOT considered problematic loops:

- **Same agent repeated** (billing → billing → billing): Normal multi-step work (ReAct pattern), not a cycle
- **Single return then divergence** (A → B → A → C): Correction/re-routing, not a stuck loop
- **Parallel execution** (A → [B, C] → D): Fan-out/fan-in structures are distinguished from sequential loops

## Output Schema

```json
{
  "metric": "loop_detection",
  "session_results": [{
    "session_id": "session_123",
    "handoff_sequence": ["planner", "researcher", "writer", "critic", "writer", "critic", "writer"],
    "total_handoffs": 6,
    "has_runtime_cycles": true,
    "has_structural_cycles": false,
    "has_cycles": true,
    "cycle_count": 2,
    "cycles": [{
      "pattern": ["writer", "critic"],
      "start_index": 2,
      "repetitions": 2,
      "total_agents_involved": 2
    }],
    "structural_cycle_count": 0,
    "structural_cycles": [],
    "execution_flow": ["planner", "researcher", "writer", ["critic", "writer"], "---"],
    "execution_flow_str": "planner → researcher → writer → (critic ∥ writer) → ---",
    "parallel_groups": {
      "writer": ["critic"]
    },
    "fan_in_points": {}
  }]
}
```

## Dependencies

- None beyond standard Agent Layer output format
- Requires sessions data with handoffs (source_agent, target_agent) and/or invocations (agent_name, step, start_time)