# Scalability Analysis — Performance Layer Metric

> **What question does scalability analysis answer?**
> How does the multi-agent system's performance scale as the number of agents increases — and which agent is the bottleneck?

Scalability analysis compares performance data across multiple runs with different agent counts, fits linear regression models to the scaling relationships, classifies the scaling behavior, identifies bottleneck agents, and generates optimization recommendations.

---

## How It Works

### 1. Data Collection

The current run's stats are extracted:

```
current_agents  = count(agent_performances)
current_duration = session.total_duration_ms
current_tokens   = session.total_tokens_total
```

If an `output_dir` is provided, previous runs' `performance_layer_traces.json` and `performance_cost_analysis.json` files are loaded from sibling directories. Previous and current runs are merged and sorted by agent count.

### 2. Linear Regression

When at least 2 runs with distinct agent counts are available, ordinary least squares (OLS) linear regression is performed on three relationships:

- **Agents vs. Duration**: `duration_ms ~ agent_count`
- **Agents vs. Tokens**: `total_tokens ~ agent_count`
- **Agents vs. Cost**: `cost_usd ~ agent_count` (only if cost data exists)

The OLS formulas:

```
slope     = (n * Sum(x*y) - Sum(x) * Sum(y)) / (n * Sum(x^2) - Sum(x)^2)
intercept = (Sum(y) - slope * Sum(x)) / n
```

Where `x = agent_count` and `y = duration_ms`, `total_tokens`, or `cost_usd`.

The `scaling_coefficient` for each relationship is the slope of the fitted line.

### 3. Scaling Classification

The slope determines the scaling type:

| Condition | Classification | Meaning |
|-----------|---------------|---------|
| `slope < 0.8` | `"sublinear"` | Performance degrades slower than agent count — good parallelization |
| `0.8 <= slope <= 1.2` | `"linear"` | Performance scales proportionally with agent count |
| `slope > 1.2` | `"superlinear"` | Performance degrades faster than agent count — coordination overhead dominates |

### 4. Bottleneck Identification

```
bottleneck_agent = argmax(a.avg_duration_ms for all agents a)
```

If the agent with the highest token consumption differs from the duration bottleneck, that is also noted.

### 5. Recommendations

- The bottleneck agent is flagged for prompt optimization, model downgrade, or caching.
- If fewer than 3 data points exist, the analysis recommends running more examples with different agent counts for reliability.

---

## Output Schema (Single Run)

When only one run is available, regression cannot be performed:

```json
{
  "runs_compared": 1,
  "scaling_metrics": {
    "note": "Insufficient data points for regression analysis (need >= 2 runs with different agent counts)"
  },
  "bottleneck_agent": "writer_agent",
  "bottleneck_cause": "Highest avg duration (95032.1 ms)",
  "recommendations": [
    "Agent 'writer_agent' is the performance bottleneck — consider prompt optimization, model downgrade, or caching",
    "Run more examples with different agent counts to improve scalability analysis reliability"
  ],
  "session_id": "e097d42289108b2d"
}
```

## Output Schema (Multiple Runs)

```json
{
  "runs_compared": 3,
  "scaling_metrics": {
    "agents_vs_duration": {
      "data_points": [
        {"agents": 3, "duration_ms": 45000},
        {"agents": 6, "duration_ms": 184000},
        {"agents": 10, "duration_ms": 350000}
      ],
      "scaling_coefficient": 43625.0,
      "scaling_type": "linear"
    },
    "agents_vs_tokens": {
      "data_points": [
        {"agents": 3, "total_tokens": 12000},
        {"agents": 6, "total_tokens": 56002},
        {"agents": 10, "total_tokens": 95000}
      ],
      "scaling_coefficient": 12142.9,
      "scaling_type": "linear"
    },
    "agents_vs_cost": {
      "data_points": [
        {"agents": 3, "cost_usd": 0.12},
        {"agents": 6, "cost_usd": 0.35},
        {"agents": 10, "cost_usd": 0.61}
      ],
      "scaling_coefficient": 0.07,
      "scaling_type": "linear"
    }
  },
  "bottleneck_agent": "writer_agent",
  "bottleneck_cause": "Highest avg duration (95032.1 ms)",
  "recommendations": [
    "Agent 'writer_agent' is the performance bottleneck — consider prompt optimization, model downgrade, or caching"
  ],
  "session_id": "e097d42289108b2d"
}
```

---

## Usage

```bash
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics scalability
```

For multi-run comparison, use `--output-dir` to persist results across runs with different agent counts.

---

## Dependencies

- **Trace data**: agent performances with `avg_duration_ms`, `total_tokens_total`
- **Previous runs**: `performance_layer_traces.json` and `performance_cost_analysis.json` from sibling output directories
- **Python standard library** only (no external packages)
