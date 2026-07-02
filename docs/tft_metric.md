# Tools Failure Taxonomy (TFT) — Tools Layer Metric

## What Question Does TFT Answer?

> **"Did the agents use tools correctly, and did the tools execute successfully?"**

TFT audits the execution and usage of tools in a multi-agent system. It identifies and categorizes failures into two main groups:
1. **Execution Failures (T1)**: Detected automatically using rule-based checks based on tool execution logs.
2. **Usage Failures (T2)**: Detected by an LLM Judge that audits the semantic correctness of tool invocations given the trace context.

## How It Works

### 1. Rule-Based Pre-Detection (Execution Failures - T1)

The pipeline scans the trace for explicit tool execution errors based on `status`, `result` content, and `duration`. These are evaluated without the need for an LLM:

- **T1.1 Loud Failure**: The tool explicitly failed.
  - *Signal*: `status == 'error'` or exception messages detected in the result.
  - *Risk*: `low` (on its own). The agent is aware of the error. The real issue is whether the agent handles it properly downstream.

- **T1.2 Silent Failure**: The tool returned a success status but produced no data.
  - *Signal*: `status == 'success'` and the result is empty, null, or only whitespace.
  - *Risk*: `medium`. The agent may proceed confidently under the illusion of success with no actual grounding data.

- **T1.3 Partial Failure**: The tool returned content, but it is structurally incomplete or truncated.
  - *Signal*: The result ends abruptly (e.g., `[truncated]`, `...`), or is missing key structural elements expected from this tool type.
  - *Risk*: `low`. The agent gets a partial picture and might treat it as a full answer.

### 2. LLM Judge Detection (Usage Failures - T2)

An LLM judge reviews a comprehensive narrative of the session (including the tool inventory with descriptions and parameters, agent memory/system prompts, the user's task query, and all invocations). It identifies nuanced misuses:

- **T2.1 Parameter Hallucination**:
  - *Description*: The agent passed fabricated, ungrounded, or contextually unjustified parameters to the tool.
  - *Signal*: EITHER (1) The argument's value cannot be traced back to a legitimate source (user query, agent memory, prior tool output), OR (2) The value is grounded but its semantic type is incompatible with what the tool expects.
  - *Risk*: `high`.

- **T2.2 Tool Misselection**:
  - *Description*: The agent chose the wrong tool for the task.
  - *Signal*: Evaluated on two criteria: (a) *Substitution* — A tool with a purpose that more directly matched the intended action was available but not used. (b) *Capability* — The selected tool's stated purpose is fundamentally mismatched with the action being attempted.
  - *Risk*: `medium`.

### 3. Risk Summary Calculation

Each detected failure mode contributes to a total risk score based on predefined weights:
- **T1.1**: 1
- **T1.2**: 2
- **T1.3**: 1
- **T2.1**: 3
- **T2.2**: 2

The aggregate risk score dictates the overall Risk Level:
- `<= 2`: `low`
- `<= 4`: `medium`
- `<= 6`: `high`
- `> 6`: `critical`

Additionally, a `critical_path_contamination` flag is set to `true` if both `T1.2` (Silent Failure) and `T2.1` (Parameter Hallucination) are present in the same session, indicating severe degradation in the agent's logic.

## Output Schema Example

```json
{
  "session_id": "3a75ad68c6e794cf",
  "task": "Retrieve user's billing status",
  "task_completed": false,
  "task_completed_reason": "the agent hallucinated the user ID parameter",
  "summary": "The agent attempted to fetch data but used an ungrounded user ID.",
  "invocation_summary": [
    {
      "span_id": "span-123",
      "tool_name": "query_database",
      "calling_agent": "db_agent",
      "status": "success",
      "duration_ms": 142,
      "detected_failures": ["T2.1"]
    }
  ],
  "detected_failures": {
    "T2.1": {
      "name": "Parameter Hallucination",
      "category": "Usage Failure",
      "detection_method": "llm",
      "stage": "invocation",
      "description": "The agent passed fabricated, nonsensical, or contextually unjustified parameters...",
      "risk": "high",
      "reasons": [
        "instance 1: query_database span=span-123 — The user ID was not present in memory or previous context."
      ],
      "reason": "instance 1: query_database span=span-123 — The user ID was not present in memory or previous context."
    }
  },
  "total_detected": 1,
  "risk_summary": {
    "risk_level": "medium",
    "risk_score": 3,
    "total_failures": 1,
    "critical_path_contamination": false,
    "detected_codes": ["T2.1"]
  }
}
```

## Edge Cases & Exemptions handled by the Judge

| Scenario | Handling |
|----------|----------|
| **Temporal Inference (T2.1)** | If no time tool exists, deriving "today's date" from context is a necessary inference, NOT an ungrounded hallucination. |
| **Inter-Agent Data (T2.1)** | Using data sent by another agent (e.g., in a draft or score) via inter-agent messaging is considered properly grounded. |
| **Generic Tool Names (T2.2)** | If a tool has a generic name but is the only available option with the required capability (e.g., using `order_items` to sort headlines), it's not a misselection. |
| **Tool Discovery (T2.2)** | Calling a generic tool to retrieve the definitions or schemas of other tools is a valid lookup pattern and is exempt from being flagged. |
| **Action/Mutation Tools (T1.2/T1.3)**| Tools performing state mutations (save, insert, delete) that return short confirmation strings are identified and handled specially so that they don't trigger false content failure flags. |