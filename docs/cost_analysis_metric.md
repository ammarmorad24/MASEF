# Cost Analysis — Performance Layer Metric

> **What question does cost analysis answer?**
> How much does running the multi-agent system cost — per model, per agent, and per task — and how much of the token budget is spent on reasoning?

Cost analysis estimates the monetary cost of a multi-agent execution using a dual strategy: extracting actual costs embedded in trace metadata (e.g., from OpenRouter responses) when available, and falling back to per-model pricing tables otherwise. Costs are decomposed per-model, per-agent, and per-task.

---

## How It Works

### 1. Token Accounting

Aggregate token consumption from all LLM spans across the session:

```
total_prompt     = Sum(s.token_prompt     for s in LLM_spans)
total_completion = Sum(s.token_completion for s in LLM_spans)
total_tokens     = Sum(s.token_total      for s in LLM_spans)
total_reasoning  = Sum(s.token_reasoning  for s in LLM_spans)
```

Reasoning ratio:

```
reasoning_ratio = total_reasoning / total_tokens
```

This quantifies the proportion of the token budget spent on chain-of-thought reasoning vs. direct response generation.

### 2. Per-Model Token Breakdown

LLM spans are grouped by `model_name`. For each model `m`:

```
prompt_tokens(m)     = Sum(s.token_prompt     for s in LLM_spans where model == m)
completion_tokens(m) = Sum(s.token_completion for s in LLM_spans where model == m)
total_tokens(m)      = Sum(s.token_total      for s in LLM_spans where model == m)
```

### 3. Cost Estimation (Dual Strategy)

For each model `m`, cost is determined by:

**Strategy A — Trace-Embedded Cost**: If the LLM response metadata contains cost information (e.g., OpenRouter's `response_metadata.token_usage.cost` or `response_metadata.cost_details.cost`), that actual cost is used directly.

**Strategy B — Pricing Table Fallback**: If no trace-embedded cost exists, cost is estimated from a per-model pricing table:

```
prompt_cost(m)     = (prompt_tokens(m) / 1000)     * price_per_1k_prompt(m)
completion_cost(m) = (completion_tokens(m) / 1000)  * price_per_1k_completion(m)
total_cost(m)      = prompt_cost(m) + completion_cost(m)
```

The pricing table can be overridden via the `COST_PRICING_OVERRIDES` environment variable (JSON format).

Free-tier models (e.g., Gemini free, Cerebras Qwen) have rates of `$0.00` per 1K tokens.

### 4. Per-Agent Cost Allocation

For each agent `a`, cost is allocated proportionally when trace-embedded costs are available:

```
proportion(a, m) = agent_span_tokens(a, m) / total_tokens(m)
agent_cost(a)    = Sum(per_model_cost(m) * proportion(a, m) for all models m)
```

When using pricing table estimates, each agent span's cost is computed individually:

```
agent_cost(a) = Sum(estimate_cost(m, s.prompt, s.completion) for each LLM span s of agent a)
```

### 5. Cost per Task

```
avg_cost_per_task_usd = total_cost / count(sessions)
```

---

## Output Schema

```json
{
  "total_tokens": {
    "prompt": 35600,
    "completion": 20402,
    "total": 56002,
    "reasoning": 10534
  },
  "per_model_tokens": {
    "gemma-4-26b-a4b-it": {
      "prompt": 35600,
      "completion": 20402,
      "total": 56002
    }
  },
  "per_agent_tokens": {
    "orchestrator_agent": {
      "prompt": 411,
      "completion": 1009,
      "total": 1420
    },
    "researcher_1_agent": {
      "prompt": 6820,
      "completion": 3904,
      "total": 10724
    }
  },
  "estimated_cost_usd": {
    "total": 0.0,
    "per_model": {
      "gemma-4-26b-a4b-it": 0.0
    },
    "per_agent": {
      "orchestrator_agent": 0.0,
      "researcher_1_agent": 0.0
    }
  },
  "cost_per_task": {
    "total_tasks": 1,
    "avg_cost_per_task_usd": 0.0
  },
  "reasoning_token_ratio": 0.188,
  "cost_sources": ["model_pricing_table"],
  "session_id": "e097d42289108b2d"
}
```

---

## Usage

```bash
python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics cost_analysis

# With pricing overrides
COST_PRICING_OVERRIDES='{"gemma-4-26b-a4b-it": {"prompt": 0.0005, "completion": 0.0015}}' \
  python run_evaluation.py --trace traces/research_team_trace.json --layer performance --performance-metrics cost_analysis
```

---

## Dependencies

- **Trace data**: LLM spans with `token_prompt`, `token_completion`, `token_total`, `token_reasoning`, `model_name`
- **Pricing table**: `layers/performance/pricing.py` — per-model USD rates per 1K tokens
- **Optional**: `COST_PRICING_OVERRIDES` environment variable for custom pricing
