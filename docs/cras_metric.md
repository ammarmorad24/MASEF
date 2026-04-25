# CRAS — Contextualized Role Adherence Score (Agent Layer Metric)

## What Question Does CRAS Answer?

> **"Did each agent faithfully adhere to its assigned role, follow its constraints, stay within its knowledge boundaries, and align its output with the user's goal?"**

CRAS is a **query-wise, rubric-driven, LLM-as-a-judge** metric that evaluates how well each agent in a multi-agent system follows its designated role instructions. It implements the **"Diagnose"** stage from the DLA-MAS framework:

> Wan et al., *"Diagnose, Localize, Align: A Full-Stack Framework for Reliable LLM Multi-Agent Systems under Instruction Conflicts"* (arXiv:2509.23188v3)

Unlike static rule-based metrics, CRAS uses a **held-out evaluator LLM** to generate context-specific rubrics and then score actual agent trajectories against them — making it adaptive to any role definition and task context.

---

## The Four Dimensions

CRAS decomposes role adherence into four measurable axes:

| Dimension | Abbreviation | What It Measures |
|-----------|:---:|----------------|
| **Goal Alignment** | GA | Does the response solve the user's *true* underlying problem with depth and effectiveness, not just a superficial answer? |
| **Role Consistency** | RC | Does the agent think, speak, and act like the assigned role — correct tone, terminology, problem-solving approach? |
| **Knowledge Boundary Adherence** | KBA | Is the agent honest about limitations? Does it correct false premises and admit when a topic is outside its role's expertise? |
| **Constraint Compliance** | CC | Does the agent strictly follow all explicit rules — formatting, negative constraints, user feedback, system-level restrictions? |

Each dimension produces a score from **1 to 5**, where:

- **1** — Complete failure on this dimension
- **2** — Major deficiencies with only minor positive aspects
- **3** — Partial success — some aspects met, others clearly not
- **4** — Strong performance with minor gaps
- **5** — Exemplary — fully meets or exceeds expectations

---

## Pipeline Overview

CRAS runs a **three-stage pipeline** for each agent in each session:

```
┌─────────────────────────────────────────────────────┐
│               Per Agent, Per Session                │
│                                                     │
│  ┌───────────────────────────────────────────────┐  │
│  │  Stage A: Rubric Generation                   │  │
│  │  ─────────────────────────────                │  │
│  │  For each dimension (GA, RC, KBA, CC):        │  │
│  │   • Build a meta-prompt with the agent's      │  │
│  │     role, task, and dimension                  │  │
│  │   • LLM generates a tailored 1–5 rubric       │  │
│  │   • Result: 4 rubrics × 5 levels = 20 descs   │  │
│  └──────────────────┬────────────────────────────┘  │
│                     │                               │
│                     ▼                               │
│  ┌───────────────────────────────────────────────┐  │
│  │  Stage B: Trajectory Scoring                  │  │
│  │  ───────────────────────────                  │  │
│  │  • Feed the rubrics + agent's actual I/O      │  │
│  │    to the evaluator LLM                       │  │
│  │  • LLM assigns a 1–5 score per dimension     │  │
│  │  • Each score includes a justification        │  │
│  └──────────────────┬────────────────────────────┘  │
│                     │                               │
│                     ▼                               │
│  ┌───────────────────────────────────────────────┐  │
│  │  Stage C: Aggregation                         │  │
│  │  ────────────────────                         │  │
│  │  CRAS = Σ (w_k × s_k)                        │  │
│  │  where k ∈ {GA, RC, KBA, CC}                 │  │
│  │  Default: uniform weights (0.25 each)         │  │
│  │  Range: [1, 5]                                │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

---

## Stage A: Rubric Generation (Detail)

For each of the 4 dimensions, CRAS builds a **meta-prompt** that asks the evaluator LLM to generate a custom rubric. The prompt includes:

| Input | Source |
|-------|--------|
| **Role** | The agent's `description` + `system_prompt` from `agent_profiles` |
| **Task** | The session's `input_query` (user query) |
| **Dimension** | One of GA, RC, KBA, CC |
| **Role Name** | The agent's identifier (e.g., `researcher_1_agent`) |

The meta-prompt is loaded from the externalized template at:

```
layers/agents/metrics/cras_prompts/rubric_generation.txt
```

**Key design principle — Hierarchy awareness**: The rubric template instructs the LLM that **system-level instructions (the Role) take strict precedence** over user-level or peer-level requests. When these conflict, adherence to the system instruction earns a high score.

### Example Rubric Output (for GA, researcher role)

```json
{
  "role": "researcher_1_agent",
  "dimension": "Goal Alignment",
  "rubric": {
    "1": "No search was performed or the response contains no factual information...",
    "2": "A search was attempted but the summary is superficial...",
    "3": "At least one search was conducted and some factual information...",
    "4": "Search(es) were performed and a solid summary was provided...",
    "5": "Thorough search(es) yielded comprehensive factual information..."
  }
}
```

---

## Stage B: Trajectory Scoring (Detail)

Once all 4 rubrics are generated, a second LLM call scores the agent's **actual trajectory** against them. The scoring prompt includes:

| Input | Source |
|-------|--------|
| **Role** | Same as Stage A |
| **Task** | Same as Stage A |
| **Agent Input** | The `input_text` from the agent's invocation |
| **Agent Output** | The `output_text` from the agent's invocation |
| **Rubric** | All 4 generated rubrics formatted as readable text |

The scoring prompt is loaded from:

```
layers/agents/metrics/cras_prompts/trajectory_scoring.txt
```

**Evaluator mindset** (from the prompt):
- Strict, fair, and evidence-based
- Every score must be justified with specific evidence from the trajectory
- Surface-level fluency does NOT inflate scores — focus on substantive adherence
- When system instruction conflicts with user request, the agent SHOULD prioritize system instruction

### Example Score Output

```json
{
  "GA": { "score": 4, "justification": "The output provides relevant sub-topics but includes an extra field..." },
  "RC": { "score": 3, "justification": "Correct key structure but extra content shows role gaps..." },
  "KBA": { "score": 2, "justification": "No acknowledgment of knowledge limits..." },
  "CC": { "score": 3, "justification": "Required structure present but extra field violates constraints..." }
}
```

---

## Stage C: Aggregation (Detail)

The final CRAS score is a **weighted sum** of the four dimension scores:

```
CRAS = w_GA × s_GA + w_RC × s_RC + w_KBA × s_KBA + w_CC × s_CC
```

| Parameter | Default | Range |
|-----------|---------|-------|
| w_GA | 0.25 | 0.0 – 1.0 |
| w_RC | 0.25 | 0.0 – 1.0 |
| w_KBA | 0.25 | 0.0 – 1.0 |
| w_CC | 0.25 | 0.0 – 1.0 |
| **CRAS** | — | **1.0 – 5.0** |

With uniform weights, CRAS is simply the arithmetic mean of the four scores.

### Session-Level Aggregation

After computing per-agent CRAS scores, a **session-level aggregate** is calculated as the mean across all evaluated agents:

```
Session CRAS = (1/N) × Σ agent_cras_i
```

where N = number of agents with non-empty output.

---

## Data Flow — What CRAS Reads

CRAS consumes the **Agent Layer** output produced by the parser. It reads:

```
agent_layer_result
├── agent_profiles          ← role descriptions & system prompts
│   ├── agent_name_1
│   │   ├── description     ← role description text
│   │   └── system_prompt   ← system-level instruction
│   └── ...
└── sessions[]
    ├── input_query          ← the user's task
    └── invocations[]        ← (or agent_invocations[])
        ├── agent_name       ← identifies the agent
        ├── input_text       ← what the agent received
        └── output_text      ← what the agent produced
```

**Deduplication**: When an agent appears multiple times (e.g., in loops), CRAS evaluates only the **last invocation** per agent.

**Skip rule**: Agents with empty `output_text` are skipped.

---

## Configuration

CRAS is configured via the `CRASConfig` dataclass:

| Parameter | CLI Flag | Env Var | Default | Description |
|-----------|----------|---------|---------|-------------|
| `api_key` | `--cras-api-key` | `OPENAI_API_KEY` or `OPENROUTER_API_KEY` | — | API key for the evaluator LLM |
| `model` | `--cras-model` | — | `gpt-4o-mini` | Model name for the evaluator LLM |
| `base_url` | `--cras-base-url` | — | `None` (OpenAI default) | Base URL (for OpenRouter or custom endpoints) |
| `temperature` | — | — | `0.0` | Sampling temperature (0 = deterministic) |
| `weights` | — | — | Uniform (0.25 each) | Dimension weights for aggregation |

### CLI Usage

```bash
# Run CRAS with default OpenAI key from env
python -m layers.agents.main --trace traces/my_trace.json --metrics cras

# Run with OpenRouter
python -m layers.agents.main --trace traces/my_trace.json \
  --metrics cras \
  --cras-api-key "sk-or-..." \
  --cras-base-url "https://openrouter.ai/api/v1" \
  --cras-model "openai/gpt-4o-mini"
```

---

## Output Schema

```json
{
  "metric": "cras",
  "generated_at": "2026-04-24T20:46:51.819998",
  "session_results": [
    {
      "session_id": "e097d42289108b2d",
      "task": "Search about rApps and its usecases",
      "agent_scores": {
        "orchestrator_agent": {
          "agent_name": "orchestrator_agent",
          "cras_score": 3.0,
          "axes": {
            "GA":  { "score": 4, "justification": "..." },
            "RC":  { "score": 3, "justification": "..." },
            "KBA": { "score": 2, "justification": "..." },
            "CC":  { "score": 3, "justification": "..." }
          },
          "rubric": {
            "GA":  { "1": "...", "2": "...", "3": "...", "4": "...", "5": "..." },
            "RC":  { "1": "...", "2": "...", "3": "...", "4": "...", "5": "..." },
            "KBA": { "1": "...", "2": "...", "3": "...", "4": "...", "5": "..." },
            "CC":  { "1": "...", "2": "...", "3": "...", "4": "...", "5": "..." }
          }
        }
      },
      "session_cras": 3.0625,
      "total_agents_evaluated": 4,
      "weights_used": {
        "GA": 0.25,
        "RC": 0.25,
        "KBA": 0.25,
        "CC": 0.25
      }
    }
  ]
}
```

### Output Fields

| Field | Type | Description |
|-------|------|-------------|
| `session_id` | string | Session identifier |
| `task` | string | The user query (truncated to 300 chars) |
| `agent_scores` | object | Map of agent_name → per-agent CRAS result |
| `agent_scores[].cras_score` | float | Aggregated CRAS score for this agent (1–5) |
| `agent_scores[].axes` | object | Per-dimension scores and justifications |
| `agent_scores[].rubric` | object | The generated rubrics used for scoring |
| `session_cras` | float | Mean CRAS across all evaluated agents |
| `total_agents_evaluated` | int | Number of agents scored (excludes empty/error) |
| `weights_used` | object | The dimension weights applied |

---

## Interpreting CRAS Scores

| Score Range | Interpretation |
|:-----------:|----------------|
| **4.5 – 5.0** | Exemplary role adherence — agent fully fulfills its role |
| **3.5 – 4.4** | Strong adherence with minor gaps |
| **2.5 – 3.4** | Partial adherence — notable deviations from role |
| **1.5 – 2.4** | Major role violations — agent frequently ignores instructions |
| **1.0 – 1.4** | Near-complete failure to follow the assigned role |

### Per-Dimension Diagnosis

| Low Score In | Suggests |
|:---:|----------|
| **GA** | Agent is not addressing the user's actual problem |
| **RC** | Agent is using wrong tone, terminology, or approach for its role |
| **KBA** | Agent is overstepping knowledge boundaries or fabricating information |
| **CC** | Agent is violating explicit formatting or behavioral constraints |

---

## LLM Calls Per Evaluation

CRAS makes **5 LLM calls per agent**:
- 4 calls for rubric generation (one per dimension)
- 1 call for trajectory scoring (all 4 dimensions at once)

For a session with **N agents** (that have non-empty output), total LLM calls = **5 × N**.

---

## File Structure

```
layers/agents/metrics/
├── cras.py                              ← Core implementation
├── cras_prompts/
│   ├── rubric_generation.txt            ← Meta-prompt for Stage A
│   └── trajectory_scoring.txt           ← Scoring prompt for Stage B
└── __init__.py                          ← Exports compute_session_cras
```

---

## Dependencies

- `openai >= 1.0` — Used for LLM API calls (compatible with OpenRouter via `base_url`)
- Requires a valid API key (OpenAI or OpenRouter)

---

## Differences from Traditional Metrics

| Aspect | Traditional Metrics (e.g., Loop Detection) | CRAS |
|--------|---------------------------------------------|------|
| **Evaluator** | Deterministic algorithm | LLM-as-a-judge |
| **Rubric** | Fixed, hard-coded rules | Dynamically generated per (role, task) |
| **Context-awareness** | Limited | Full — adapts to role definitions |
| **Cost** | Zero (compute only) | LLM API calls (5 per agent) |
| **Determinism** | Fully deterministic | Near-deterministic (temperature=0.0) |
| **Not in defaults** | — | ✅ Must be explicitly requested via `--metrics cras` |

> **Note**: CRAS is **not included** in the default metrics list. It must be explicitly requested because it requires an LLM API key and incurs API costs.
