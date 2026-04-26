# Latency Analysis — Performance Layer Metric

> **What question does latency analysis answer?**
> How long does each agent, tool, and LLM call take — and where are the bottlenecks in the multi-agent execution timeline?

Latency analysis decomposes the end-to-end execution time of a multi-agent session into per-agent, per-tool, and per-model contributions, identifies the critical sequential path, quantifies parallelism exploitation, and flags statistical hotspots.

---

## How It Works

### 1. End-to-End Latency

The wall-clock duration of a session, derived directly from the trace:

```
e2e_latency_ms = session.total_duration_ms
```

This is the total elapsed time from the first span start to the last span end.

### 2. Per-Agent Latency

For each agent `a`, collect all spans attributed to `a` and compute:

```
total_ms(a)    = Sum(s.duration_ms  for s in spans_of(a))
avg_ms(a)      = total_ms(a) / count(spans_of(a))
min_ms(a)      = Min(s.duration_ms  for s in spans_of(a))
max_ms(a)      = Max(s.duration_ms  for s in spans_of(a))
p50_ms(a)      = percentile(durations_of(a), 50)
p95_ms(a)      = percentile(durations_of(a), 95)
```

Percentile computation uses linear interpolation:

```
k = (N - 1) * (p / 100)
f = floor(k),  c = f + 1

if c >= N:  result = sorted[f]
else:       result = sorted[f] + (k - f) * (sorted[c] - sorted[f])
```

### 3. Per-Tool Latency

Identical statistics computed per tool, using only TOOL-kind spans:

```
total_ms(t)    = Sum(s.duration_ms  for s in tool_spans_of(t))
avg_ms(t)      = total_ms(t) / count(tool_spans_of(t))
p50_ms(t), p95_ms(t)  -- same interpolation method
```

### 4. Per-Model Latency

LLM spans are grouped by `model_name`. For each model `m`:

```
avg_ms(m)   = Sum(duration) / count(LLM_spans_of(m))
p50_ms(m)   = percentile(durations_of(m), 50)
p95_ms(m)   = percentile(durations_of(m), 95)
calls(m)    = count(LLM_spans_of(m))
```

### 5. Critical Path

The critical path is the longest sequential chain of agents through the execution DAG, determined from span parent–child relationships and temporal ordering:

1. Collect all CHAIN-kind spans that have an agent attribution.
2. Sort by `start_time`.
3. Return the ordered sequence of unique agent names (consecutive duplicates removed).

```
critical_path_ms = Sum(total_ms(a) for a in critical_path)
```

This represents the theoretical minimum execution time if all non-critical agents had zero duration.

### 6. Parallelism Ratio

Quantifies how much parallelism was exploited relative to a fully sequential execution:

```
parallelism_ratio = Sum(total_ms(a) for all agents a) / e2e_latency_ms
```

| Ratio | Interpretation |
|-------|---------------|
| ~1.0  | Fully sequential — no parallelism exploited |
| 1.0–2.0 | Mild parallelism — some agents ran concurrently |
| >2.0  | Strong parallelism — multiple agents overlapped significantly |

### 7. Hotspot Detection

Agents whose total latency exceeds a statistical threshold are flagged as hotspots:

```
mean     = Sum(total_ms(a) for all agents a) / count(agents)
variance = Sum((total_ms(a) - mean)^2 for all agents a) / count(agents)
stddev   = sqrt(variance)
threshold = mean + sigma * stddev
```

Default `sigma = 2.0` (configurable via `LATENCY_HOTSPOT_SIGMA`).

Any agent with `total_ms > threshold` is flagged with a recommendation for prompt optimization or model downgrade.

---

## Output Schema

```json
{
  "e2e_latency_ms": 184272.628,
  "per_agent_latency": {
    "orchestrator_agent": {
      "total_ms": 56072.6,
      "avg_ms": 28036.3,
      "min_ms": 14011.2,
      "max_ms": 42061.4,
      "p50_ms": 28036.3,
      "p95_ms": 39433.2
    }
  },
  "per_tool_latency": {
    "search_web": {
      "total_ms": 47.3,
      "avg_ms": 4.7,
      "min_ms": 2.1,
      "max_ms": 12.3,
      "p50_ms": 3.8,
      "p95_ms": 11.4
    }
  },
  "per_model_latency": {
    "gemma-4-26b-a4b-it": {
      "avg_ms": 9532.1,
      "p50_ms": 8201.4,
      "p95_ms": 14250.7,
      "calls": 24
    }
  },
  "critical_path": [
    "orchestrator_agent",
    "researcher_1_agent",
    "researcher_2_agent",
    "writer_agent",
    "critic_agent",
    "db_saver_agent"
  ],
  "critical_path_ms": 903780.1,
  "parallelism_ratio": 4.906,
  "hotspots": [],
  "session_id": "e097d42289108b2d"
}
```

---

## Usage

```bash
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics latency
```

---

## Dependencies

- **Trace data**: spans with `duration_ms`, `span_kind`, `agent_name`, `start_time`, `model_name`
- **Config**: `LATENCY_HOTSPOT_SIGMA` (default: 2.0)
