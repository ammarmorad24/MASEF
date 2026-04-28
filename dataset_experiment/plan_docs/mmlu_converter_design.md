# MMLU Log → MASEF Trace Form Converter

## Design & Mapping Document

---

## 1. Overview

This document describes how to convert a raw MMLU trajectory log (as seen in `MAD_full_dataset.json` or `MMLU_example.txt`) into a MASEF trace JSON that the cc-eval-framework can evaluate.

### Target format

The converter targets the **`mas` format** (flat spans) for simplicity and compatibility with the existing framework.

---

## 2. MMLU Log Structure

An MMLU log is a sequential trace of interactions between multiple agents, structured as follows:

```
--- Step 1 | Role: ASSISTANT | Agent: Agent_Verifier ---
[Question and Options]

--- Step 2 | Role: USER | Agent: chat_manager ---
[Introduction of agents]

--- Step 3 | Role: USER | Agent: Agent_Problem_Solver ---
[Reasoning and step-by-step solution]

--- Step 4 | Role: USER | Agent: Agent_Code_Executor ---
```python
[Code]
```
SUGGESTED NEXT SPEAKER: Agent_Code_Executor

--- Step 5 | Role: ASSISTANT | Agent: Agent_Verifier ---
exitcode: 0 (execution succeeded)
Code output: [Output]

--- Step 8 | Role: ASSISTANT | Agent: Agent_Verifier ---
SOLUTION_FOUND \boxed{'C'}
```

### Key structural elements

| Element | Purpose | Regex / Detection |
|---------|---------|-------------------|
| Step Header | Defines turn boundary, role, and agent | `--- Step (\d+) \| Role: (\w+) \| Agent: ([\w_]+) ---` |
| Code Block | Python code to be executed | ` ```python\n([\s\S]*?)\n``` ` |
| Execution Result | Result of the code execution | `exitcode: (\d+) \(execution (\w+)\)\nCode output: ([\s\S]*?)` |
| Suggested Speaker | Hints at the next agent in flow | `SUGGESTED NEXT SPEAKER: ([\w_]+)` |
| Final Solution | The final answer extracted from the conversation | `SOLUTION_FOUND \\boxed\{(.+?)\}` |

---

## 3. MASEF Trace JSON Structure (mas format)

```json
{
  "export_time": "ISO8601",
  "agents_registry": { ... },
  "tools_registry": { ... },
  "communication_graph": { ... },
  "session_count": 1,
  "span_count": N,
  "spans": [ ... ],
  "run_id": "string",
  "task": { "description": "string" }
}
```

---

## 4. Field-by-Field Mapping

### 4.1 Top-Level Fields

| MASEF Field | Source | Extraction Logic |
|-------------|--------|-----------------|
| `export_time` | N/A | Current timestamp or metadata from dataset |
| `agents_registry` | Log headers | Unique agents from `Agent: AGENT_NAME` |
| `tools_registry` | Log: Code blocks | Register `python_executor` if code blocks exist |
| `communication_graph` | Log: Step sequence | Sequential transitions between agents in steps |
| `session_count` | Always 1 | `1` |
| `span_count` | Computed | `len(spans)` |
| `spans` | Log: steps, code, and results | See §4.3 |
| `run_id` | Metadata | `trace_id` from the dataset |
| `task` | Step 1 content | The MMLU question and options |

### 4.2 Agents Registry

Each unique agent role from the log:

```json
{
  "framework_name": "AutoGen-MMLU",
  "total_agents": N,
  "agents": [
    {
      "agent_name": "Agent_Problem_Solver",
      "description": "Analyzes the problem and provides step-by-step reasoning",
      "system_prompt": "extracted from Step 2 introduction if possible",
      "node_name": "Agent_Problem_Solver",
      "can_communicate_with": ["Agent_Verifier", "Agent_Code_Executor"],
      "participated": true
    }
  ]
}
```

### 4.3 Spans

#### Span Types & Mapping

| MMLU Event | span_kind | name | parent | attributes |
|---|---|---|---|---|
| **Step Start** | `CHAIN` | `"Step_{N}"` | Root span | `step_number: N`, `agent: AGENT_NAME` |
| **Agent Message** | `message` | `"{Agent}_Message"` | Step CHAIN span | `mas.message.sender`: Agent, `mas.message.content`: text |
| **Code Execution** | `TOOL` | `"python_execution"` | Step CHAIN span | `tool.name`: "python", `tool.input`: code |
| **Execution Output**| `TOOL` (output) | `"python_output"` | Previous TOOL span | `tool.output`: output, `status`: "OK" |
| **Final Solution** | `CHAIN` | `"Final_Decision"` | Root span | `output_value`: boxed content |

---

## 5. Parsing Algorithm

### Phase 1: Split log into steps
- Use regex `^--- Step \d+` to split the trajectory into individual steps.

### Phase 2: Process each step
- Extract `Agent` and `Role` from the header.
- Identify the main text content.
- Search for ` ```python ` blocks. If found, create a `TOOL` span.
- Search for `exitcode:` blocks. These often appear in the *next* step from a different agent (usually Verifier). Match them to the preceding `TOOL` span.
- Look for `SOLUTION_FOUND \boxed{...}` to extract the final answer.

### Phase 3: Build Graph and Registry
- `Agent_Verifier` often starts (asking the question) and ends (giving final answer).
- Sequence: Verifier → manager → Problem_Solver → Code_Executor → Verifier.
- Add edges for each transition observed.

### Phase 4: Construct MASEF JSON
- Generate UUIDs for `trace_id` and `span_id`.
- Map all extracted components to the `mas` format.

---

## 6. Special Cases

### 6.1 Code Execution Results
In these logs, `Agent_Code_Executor` provides the code, but `Agent_Verifier` often reports the `exitcode` and `Code output` in the subsequent step. The converter must link these together into a single Tool span or a Tool call-response pair.

### 6.2 Agent Identification
Some steps might be from `chat_manager` which is an orchestrator. These should be mapped as `INTERNAL` spans or orchestrator messages.

### 6.3 Task Description
The first step usually contains the full MMLU question. This should be set as the `task.description`.

---

## 7. Implementation File Structure

```
dataset_experiment/
├── mmlu_converter.py      ← Main converter module
└── mmlu_converter_design.md  ← This document
```
