# Resource Utilization — Performance Layer Metric

> **What question does resource utilization answer?**
> How much CPU, memory, and GPU does the multi-agent system consume — and which agents are the most resource-intensive?

Resource utilization operates in two modes: **trace-based** (default), which uses token throughput and span footprint as resource proxies when no runtime data is available; and **runtime monitoring**, which uses actual system measurements collected via `psutil` and `pynvml` during execution.

---

## How It Works

### 1. Trace-Based Mode (Default)

When no runtime monitoring data is available, resource consumption is estimated from trace-derived proxies.

#### CPU Proxy — Token Throughput

CPU intensity is approximated by token processing rate:

```
avg_tokens_per_second  = total_tokens / session_duration_s
peak_tokens_per_second = Max(a.total_tokens_total / (a.total_duration_ms / 1000)) for all agents a
```

| Metric | Meaning |
|--------|---------|
| `avg_tokens_per_second` | Average token throughput — proxy for sustained CPU load |
| `peak_tokens_per_second` | Peak per-agent throughput — proxy for maximum CPU demand |

#### Memory Proxy — Span Footprint

Memory consumption is estimated from the number of trace spans:

```
AVG_SPAN_SIZE_BYTES = 2048

estimated_peak_memory_mb = (count(span_timings) * AVG_SPAN_SIZE_BYTES) / (1024 * 1024)
```

The constant `AVG_SPAN_SIZE_BYTES = 2048` is an empirical estimate of the average in-memory size of a serialized span object.

#### Per-Agent Token Intensity

Each agent is classified by total token consumption:

| Condition | Classification |
|-----------|---------------|
| `token_total >= 5000` | `"high"` |
| `token_total >= 1000` | `"medium"` |
| `token_total < 1000` | `"low"` |

### 2. Runtime Monitoring Mode

When runtime monitoring is enabled during execution, actual system metrics replace the trace-based proxies.

#### CPU — `psutil`

```
avg_cpu_percent  = mean(cpu_samples)
peak_cpu_percent = max(cpu_samples)
```

Samples are collected by a background thread at `RESOURCE_MONITOR_INTERVAL_MS` intervals (default: 500ms) using `psutil.Process.cpu_percent()`.

#### Memory — `psutil`

```
avg_memory_mb  = mean(memory_samples_mb)
peak_memory_mb = max(memory_samples_mb)
```

Memory is measured as RSS (Resident Set Size) via `psutil.Process.memory_info().rss`, converted to MB.

#### GPU — `pynvml` (optional)

If a NVIDIA GPU is present and `pynvml` is installed:

```
avg_gpu_utilization_percent = mean(s.gpu_utilization for s in gpu_samples)
peak_gpu_utilization_percent = max(s.gpu_utilization for s in gpu_samples)
avg_gpu_memory_mb  = mean(s.memory_used_mb for s in gpu_samples)
peak_gpu_memory_mb = max(s.memory_used_mb for s in gpu_samples)
```

GPU sampling uses `pynvml.nvmlDeviceGetUtilizationRates()` and `pynvml.nvmlDeviceGetMemoryInfo()`. Falls back to `GPUtil` if `pynvml` is unavailable.

---

## Output Schema (Trace-Based)

```json
{
  "mode": "trace_based",
  "cpu": {
    "measurement": "token_throughput_proxy",
    "avg_tokens_per_second": 303.9,
    "peak_tokens_per_second": 87.2
  },
  "memory": {
    "measurement": "span_footprint_proxy",
    "total_spans": 52,
    "avg_span_size_bytes": 2048,
    "estimated_peak_memory_mb": 0.1
  },
  "per_agent": {
    "orchestrator_agent": {
      "token_intensity": "low",
      "llm_calls": 2,
      "tokens_total": 1420,
      "tokens_prompt": 411,
      "tokens_completion": 1009,
      "tokens_reasoning": 538,
      "avg_tokens_per_call": 710
    }
  },
  "runtime_monitoring": null,
  "session_id": "e097d42289108b2d"
}
```

## Output Schema (Runtime Monitoring)

```json
{
  "mode": "runtime_monitoring",
  "cpu": {
    "measurement": "psutil",
    "avg_cpu_percent": 12.5,
    "peak_cpu_percent": 45.2,
    "sample_count": 368
  },
  "memory": {
    "measurement": "psutil",
    "avg_memory_mb": 245.3,
    "peak_memory_mb": 312.7,
    "sample_count": 368
  },
  "gpu": {
    "measurement": "nvidia_smi_or_pynvml",
    "avg_gpu_utilization_percent": 5.2,
    "peak_gpu_utilization_percent": 18.7,
    "avg_memory_mb": 1024.0,
    "peak_memory_mb": 1280.0,
    "sample_count": 368
  },
  "per_agent": { "...same structure as trace-based..." },
  "runtime_monitoring": { "...raw sample data..." },
  "session_id": "e097d42289108b2d"
}
```

---

## Usage

```bash
# Trace-based (default)
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics resource_utilization

# With runtime monitoring
python run_example.py --enable-runtime-monitoring
python run_evaluation.py --trace traces/... --layer performance --performance-metrics resource_utilization
```

---

## Dependencies

- **Trace-based mode**: No external dependencies — uses token counts and span counts from trace data
- **Runtime monitoring mode**: `psutil` (required), `pynvml` or `GPUtil` (optional, for GPU metrics)
- **Config**: `RESOURCE_MONITOR_INTERVAL_MS` (default: 500), `ENABLE_RUNTIME_MONITORING` (default: False)
