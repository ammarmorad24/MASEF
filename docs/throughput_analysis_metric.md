# Throughput Analysis — Performance Layer Metric

> **What question does throughput analysis answer?**
> How many requests and tokens does the multi-agent system process per second, and how well does it exploit concurrent execution?

Throughput analysis measures the processing rate of the multi-agent system at the request, token, agent, and tool levels, and quantifies concurrent execution capacity via a sweep-line algorithm over span timelines.

---

## How It Works

### 1. Request Throughput

The total number of span operations divided by session duration:

```
total_requests     = count(span_timings)
session_duration_s = total_duration_ms / 1000
requests_per_second = total_requests / session_duration_s
```

### 2. Token Throughput

Aggregate token production rate across all LLM calls:

```
total_tokens       = total_tokens_prompt + total_tokens_completion
tokens_per_second  = total_tokens / session_duration_s
```

### 3. Per-Agent Throughput

For each agent `a`:

```
tokens_per_second(a) = a.total_tokens_total / (a.total_duration_ms / 1000)
invocations(a)       = a.invocations + a.llm_calls
```

### 4. Per-Tool Throughput

For each tool `t`:

```
invocations(t)           = t.invocations
avg_response_time_ms(t)  = t.avg_duration_ms
```

### 5. Concurrent Capacity

A sweep-line algorithm computes the maximum and average number of agents executing simultaneously:

1. For each agent span, parse `start_time` and `end_time` into timestamps.
2. Build an event list of `(timestamp, event_type)` pairs where `event_type` is `"start"` or `"end"`.
3. Sort events chronologically; ties broken so `"end"` comes before `"start"`:
   ```
   sort_key = (timestamp, 0 if end else 1)
   ```
4. Sweep through sorted events:
   - On `"start"`: increment `current`, update `max_concurrent`, record `(timestamp, current)`.
   - On `"end"`: record `(timestamp, current)`, decrement `current`.
5. Compute aggregates:

```
avg_concurrent   = mean(concurrent_samples)
total_distinct   = count(unique agent names)
parallel_execution_ratio = (avg_concurrent - 1) / max(total_distinct - 1, 1)
```

| Ratio | Interpretation |
|-------|---------------|
| 0.0   | Fully sequential — no concurrency |
| ~0.5  | Moderate parallelism |
| ~1.0  | Near-full parallelism — most agents run concurrently |

---

## Output Schema

```json
{
  "total_requests": 52,
  "total_duration_s": 184.273,
  "requests_per_second": 0.282,
  "tokens_per_second": 303.9,
  "agent_throughput": {
    "orchestrator_agent": {
      "invocations": 3,
      "tokens_per_second": 25.3
    },
    "researcher_1_agent": {
      "invocations": 9,
      "tokens_per_second": 63.7
    }
  },
  "tool_throughput": {
    "search_web": {
      "invocations": 10,
      "avg_response_time_ms": 4.7
    },
    "save_research": {
      "invocations": 2,
      "avg_response_time_ms": 14.1
    }
  },
  "concurrent_capacity": {
    "max_concurrent_agents": 8,
    "avg_concurrent_agents": 3.9,
    "parallel_execution_ratio": 0.58
  },
  "session_id": "e097d42289108b2d"
}
```

---

## Usage

```bash
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics throughput
```

---

## Dependencies

- **Trace data**: spans with `duration_ms`, `start_time`, `end_time`, `agent_name`, `span_kind`, token counts
- **Python standard library** only (no external packages)
