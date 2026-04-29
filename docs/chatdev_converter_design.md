# ChatDev Log → MASEF Trace Form Converter

## Design & Mapping Document

---

## 1. Overview

This document describes how to convert a raw ChatDev trajectory log (a plain-text
string) into a MASEF trace JSON that the cc-eval-framework can evaluate across
its four layers (Artifact, Agent, Tool, Performance).

### Target format

The converter targets the **`mas` format** (flat spans) because:

- It is simpler than the `otel` format (no nested `sessions` grouping).
- It naturally maps ChatDev's sequential phase structure.
- The framework detects it when: `"spans" in data and data["spans"] and "span_kind" in data["spans"][0]`.

---

## 2. ChatDev Log Structure

A ChatDev log is a single text string with the following recurring blocks:

```
[YYYY-DD-MM HH:MM:SS INFO] flask app.py did not start for online log   ← noise line
[YYYY-DD-MM HH:MM:SS INFO] **[Preprocessing]**                          ← header block
[YYYY-DD-MM HH:MM:SS INFO] System: **[chatting]**                       ← phase config start
| Parameter | Value |                                                    ← markdown table
| --- | --- |
| **phase_name** | DemandAnalysis |
| **assistant_role_name** | Chief Product Officer |
| **user_role_name** | Chief Executive Officer |
...
[YYYY-DD-MM HH:MM:SS INFO] System: **[RolePlaying]**                    ← role assignment
| Parameter | Value |
| **assistant_role_name** | Chief Product Officer |
| **user_role_prompt** | ... |
...
[YYYY-DD-MM HH:MM:SS INFO] Chief Executive Officer: **[Start Chat]**   ← first message
[system prompt + phase prompt text]
[YYYY-DD-MM HH:MM:SS INFO] HTTP Request: POST ...                       ← API call
[YYYY-DD-MM HH:MM:SS INFO] **[OpenAI_Usage_Info Receive]**              ← token usage
prompt_tokens: 444
completion_tokens: 61
total_tokens: 505
[YYYY-DD-MM HH:MM:SS INFO] Chief Product Officer: **Agent1<->Agent2 on : Phase, turn N**   ← agent response
[response text]
[YYYY-DD-MM HH:MM:SS INFO] **[Seminar Conclusion]**:                    ← phase output
[conclusion text]
[YYYY-DD-MM HH:MM:SS INFO] **[Update Codes]**                           ← code artifact
[YYYY-DD-MM HH:MM:SS INFO] **[Software Info]**                          ← stats
💰**cost**=$0.00
❓**num_prompt_tokens**=1814
...
[YYYY-DD-MM HH:MM:SS INFO] **[Execute Detail]**                         ← phase transition
execute SimplePhase:[CodeReviewComment] in ComposedPhase:[CodeReview], cycle 1
```

### Key structural elements

| Element | Purpose | Regex / Detection |
|---------|---------|-------------------|
| Timestamp line | `[YYYY-DD-MM HH:MM:SS INFO]` | `\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) INFO\]` |
| `[chatting]` block | Phase configuration (roles, prompt, params) | `\*\*\[chatting\]\*\*` |
| `[RolePlaying]` block | Role assignment (system prompts) | `\*\*\[RolePlaying\]\*\*` |
| `[Start Chat]` | First message in a phase (from the `user_role`) | `(\w[\w ]+): \*\*\[Start Chat\]\*\*` |
| Agent response | LLM-generated message from a specific agent | `(\w[\w ]+): \*\*[\w ]+<->[\w ]+ on : [\w]+, turn \d+\*\*` |
| `[Seminar Conclusion]` | Phase output / consensus | `\*\*\[Seminar Conclusion\]\*\*` |
| `[OpenAI_Usage_Info]` | Token counts for the preceding LLM call | `\*\*\[OpenAI_Usage_Info Receive\]\*\*` |
| `[Update Codes]` | Code artifact modification | `\*\*\[Update Codes\]\*\*` |
| `[Software Info]` | Phase statistics | `\*\*\[Software Info\]\*\*` |
| `[Execute Detail]` | Phase transition marker | `\*\*\[Execute Detail\]\*\*` |
| `[Test Reports]` | Test execution result | `\*\*\[Test Reports\]\*\*` |
| `[Test Info]` | Test pass/fail | `\*\*\[Test Info\]\*` |
| ChatDev Starts/Ends | Run boundaries | `ChatDev (Starts\|Ends) \((\d+)\)` |
| Preprocessing block | Task metadata (task_prompt, project_name, config) | `\*\*\[Preprocessing\]\*\*` |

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

### Format detection

The framework's `_detect_format()` in `parser.py`:
```python
if "sessions" in data: return "otel"
if "spans" in data and data["spans"] and "span_kind" in data["spans"][0]: return "mas"
return "otel"
```

So we need: top-level `"spans"` list where each span has `"span_kind"`.

---

## 4. Field-by-Field Mapping

### 4.1 Top-Level Fields

| MASEF Field | Source | Extraction Logic |
|-------------|--------|-----------------|
| `export_time` | Log: ChatDev Starts timestamp | Parse `ChatDev Starts (YYYYMMDDHHMMSS)` → ISO format |
| `agents_registry` | Log: all `[chatting]` tables | Aggregate unique `assistant_role_name` + `user_role_name` across all phases |
| `tools_registry` | N/A (ChatDev has no tools) | Empty: `{"framework_name": "ChatDev", "total_tools": 0, "tools": []}` |
| `communication_graph` | Log: phase flow order | Derived from sequential phase execution + agent pairs |
| `session_count` | Always 1 | `1` |
| `span_count` | Computed | `len(spans)` |
| `spans` | Log: all messages, conclusions, code updates | See §4.3 |
| `run_id` | Log: project timestamp | `ChatDev Starts` timestamp |
| `task` | Log: task_prompt from Preprocessing | `{"description": task_prompt}` |

### 4.2 Agents Registry

Each unique agent role from the log becomes an entry:

```json
{
  "framework_name": "ChatDev",
  "total_agents": N,
  "agents": [
    {
      "agent_name": "CPO",
      "description": "Chief Product Officer - defines product strategy",
      "system_prompt": "(from assistant_role_prompt or user_role_prompt)",
      "tools_bound": [],
      "node_name": "Chief Product Officer",
      "factory_function": null,
      "can_communicate_with": ["Chief Executive Officer"],
      "participated": true
    }
  ]
}
```

**Extraction logic:**

1. Scan all `[chatting]` blocks. Each contains `assistant_role_name`, `user_role_name`, `assistant_role_prompt`, `user_role_prompt`.
2. Collect unique role names. A role name like "Chief Product Officer" maps to `agent_name: "CPO"`, `node_name: "Chief Product Officer"`.
3. `system_prompt` comes from `assistant_role_prompt` (if the agent was assistant) or `user_role_prompt` (if user).
4. `can_communicate_with` is derived from: within each phase, the two agents that converse can communicate with each other. Accumulate bidirectional edges across all phases.

**Agent name mapping table** (common ChatDev roles):

| node_name (from log) | agent_name (short key) |
|---|---|
| Chief Executive Officer | CEO |
| Chief Product Officer | CPO |
| Chief Technology Officer | CTO |
| Programmer | Programmer |
| Code Reviewer | CodeReviewer |
| Chief Human Resources Officer | CHRO |
| Software Test Engineer | TestEngineer |
| Counselor | Counselor |
| Art Designer | ArtDesigner |

**Note**: The same human may play different roles across phases (e.g., CTO appears in LanguageChoose, Coding, and EnvironmentDoc). We treat each unique role as a separate agent, following the MAS paradigm.

### 4.3 Spans

This is the core mapping. Each span in the `mas` format requires:

```json
{
  "name": "string",
  "trace_id": "string",
  "span_id": "string",
  "parent_span_id": "string or null",
  "start_time": "ISO8601 or null",
  "end_time": "ISO8601 or null",
  "duration_ms": "float or null",
  "status": "OK",
  "status_message": null,
  "kind": "INTERNAL",
  "service_name": "ChatDev",
  "span_kind": "CHAIN | message | TOOL",
  "openinference": { ... },
  "attributes": { ... },
  "events": [],
  "eval_metadata": {}
}
```

#### Span Types & Mapping

| ChatDev Log Event | span_kind | name | parent | openinference | attributes |
|---|---|---|---|---|---|
| **Phase start** (`[chatting]` block) | `CHAIN` | Phase name (e.g. "DemandAnalysis") | Root span | `input_value`: task_prompt, `output_value`: seminar conclusion | `phase_name`, `assistant_role_name`, `user_role_name`, `openinference.span.kind: CHAIN` |
| **Start Chat** message | `message` | `"{Sender}_StartChat"` | Phase CHAIN span | — | `mas.message.sender`: sender role, `mas.message.content`: prompt text, `openinference.span.kind: message` |
| **Agent response** (with `<->` header) | `message` | `"{Sender}_Response"` | Phase CHAIN span | `llm_model_name`, `llm_token_count_*` | `mas.message.sender`: sender role, `mas.message.content`: response text, `openinference.span.kind: message` |
| **Seminar Conclusion** | `message` | `"{Phase}_Conclusion"` | Phase CHAIN span | — | `mas.message.sender`: "system", `mas.message.content`: conclusion text, `openinference.span.kind: message` |
| **Update Codes** | `TOOL` | `"code_update_{file}"` | Phase CHAIN span | `input_value`: diff, `output_value`: filename | `tool.name`: "code_update", `tool.input`: diff text, `tool.output`: filename, `openinference.span.kind: TOOL` |
| **Software Info** | `CHAIN` | `"software_info_{phase}"` | Phase CHAIN span | — | Stats as key-value pairs in `eval_metadata` |
| **Test Reports** | `TOOL` | `"test_execution"` | Phase CHAIN span | `input_value`: test command, `output_value`: test result | `tool.name`: "test_execution", `openinference.span.kind: TOOL` |
| **Root span** (ChatDev run) | `CHAIN` | `"ChatDev_Run"` | null | `input_value`: task_prompt, `output_value`: final result | `openinference.span.kind: CHAIN` |

#### Span Hierarchy

```
ChatDev_Run (root CHAIN span)
├── DemandAnalysis (CHAIN)
│   ├── CEO_StartChat (message)
│   ├── CPO_Response (message) ← has token counts
│   ├── CEO_Response (message) ← has token counts
│   └── DemandAnalysis_Conclusion (message)
├── LanguageChoose (CHAIN)
│   ├── CEO_StartChat (message)
│   ├── CTO_Response (message)
│   └── LanguageChoose_Conclusion (message)
├── Coding (CHAIN)
│   ├── CTO_StartChat (message)
│   ├── Programmer_Response (message) ← has token counts
│   └── Coding_Conclusion (message)
├── CodeReviewComment (CHAIN)
│   ├── Programmer_StartChat (message)
│   ├── CodeReviewer_Response (message)
│   └── CodeReviewComment_Conclusion (message)
├── CodeReviewModification (CHAIN)
│   ├── CodeReviewer_StartChat (message)
│   ├── Programmer_Response (message) ← has token counts
│   ├── code_update_main.py (TOOL)
│   └── CodeReviewModification_Conclusion (message)
├── Test (CHAIN)
│   └── test_execution (TOOL)
├── EnvironmentDoc (CHAIN)
│   ├── CTO_StartChat (message)
│   ├── Programmer_Response (message)
│   └── EnvironmentDoc_Conclusion (message)
└── ... (Reflection, etc.)
```

### 4.4 Communication Graph

Derived from the sequential phase flow. Each phase involves a dialogue between
two agents (assistant_role and user_role). The graph captures:

- **Entry point**: First agent in first phase (usually CEO in DemandAnalysis)
- **Terminal agents**: Last agents in the final phase
- **Edges**: Sequential flow between agent pairs

```json
{
  "entry_point": "CEO",
  "terminal_agents": ["CTO"],
  "total_edges": N,
  "edges": [
    {
      "source": "CEO",
      "target": "CPO",
      "condition": "DemandAnalysis",
      "edge_type": "sequential",
      "traversed": true
    },
    {
      "source": "CPO",
      "target": "CEO",
      "condition": "DemandAnalysis_response",
      "edge_type": "sequential",
      "traversed": true
    }
  ],
  "adjacency_list": {
    "CEO": ["CPO", "CTO"],
    "CPO": ["CEO"],
    "CTO": ["Programmer"],
    ...
  }
}
```

### 4.5 Token Usage Mapping

Token counts from `[OpenAI_Usage_Info Receive]` blocks are attached to the
**preceding agent response span**:

```
Log:                          Maps to:
prompt_tokens: 444          → openinference.llm_token_count_prompt
completion_tokens: 61       → openinference.llm_token_count_completion
total_tokens: 505           → openinference.llm_token_count_total
```

The `llm_model_name` is extracted from `model_type` in the `[chatting]` table
(e.g., `ModelType.GPT_45` → `"gpt-4.5"`).

---

## 5. Parsing Algorithm

### Phase 1: Split log into phases

```
1. Find all [Execute Detail] markers → these delimit phases
2. Find the first [chatting] block → first phase config
3. Between each pair of [chatting] blocks, extract:
   - Phase configuration (from markdown table)
   - Role assignments (from [RolePlaying] table)
   - Messages (from [Start Chat] and Agent<->Agent headers)
   - Conclusions (from [Seminar Conclusion])
   - Code updates (from [Update Codes])
   - Token usage (from [OpenAI_Usage_Info])
   - Software stats (from [Software Info])
```

### Phase 2: Parse markdown tables

ChatDev uses `| **key** | value |` format. Parser:

```python
def parse_markdown_table(text):
    """Parse | **key** | value | tables into dict."""
    result = {}
    for line in text.split('\n'):
        m = re.match(r'\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|', line)
        if m:
            result[m.group(1)] = m.group(2)
    return result
```

### Phase 3: Extract messages

Messages follow two patterns:

**Pattern A — Start Chat:**
```
[timestamp INFO] AgentName: **[Start Chat]**
[message text until next timestamp line]
```

**Pattern B — Agent Response:**
```
[timestamp INFO] AgentName: **Agent1<->Agent2 on : PhaseName, turn N**
[message text until next timestamp line]
```

**Pattern C — Seminar Conclusion:**
```
[timestamp INFO] **[Seminar Conclusion]**:
[conclusion text until next ** marker]
```

### Phase 4: Build spans

For each phase:
1. Create a CHAIN span for the phase
2. For each message in the phase, create a child message span
3. Attach token counts from the nearest preceding `[OpenAI_Usage_Info]`
4. For code updates, create TOOL spans
5. For test results, create TOOL spans

### Phase 5: Build registries and graph

1. Collect all unique agent roles across all phases → `agents_registry`
2. Build communication edges from phase order → `communication_graph`
3. Extract task prompt from Preprocessing → `task`

---

## 6. Special Cases

### 6.1 Multi-cycle phases

ChatDev repeats `CodeReviewComment` + `CodeReviewModification` in cycles
(e.g., cycle 1, cycle 2, cycle 3). Each cycle gets its own CHAIN span with
the cycle number appended:

```
CodeReviewComment_cycle1 (CHAIN)
CodeReviewModification_cycle1 (CHAIN)
CodeReviewComment_cycle2 (CHAIN)
CodeReviewModification_cycle2 (CHAIN)
...
```

### 6.2 Reflection phase

The `Reflection` phase involves `CEO` + `Counselor` reviewing past conversations.
It may or may not change the output. Map it like any other phase.

### 6.3 Self-reflection

ChatDev sometimes has `need_reflect: True` which triggers an additional
reflection step. This is captured as a separate phase in the log.

### 6.4 Model type mapping

```
ModelType.GPT_45 → "gpt-4.5"
ModelType.GPT_4o → "gpt-4o"
ModelType.GPT_4 → "gpt-4"
```

The exact model name is not always available. We extract what we can from
`model_type` in the chatting table, defaulting to `"unknown"`.

### 6.5 Timestamps

ChatDev uses `YYYY-DD-MM` format (non-standard). Convert to ISO:

```python
def chatdev_timestamp_to_iso(ts_str):
    """Convert '2025-31-03 20:40:53' → '2025-03-31T20:40:53'"""
    # ChatDev uses YYYY-DD-MM, not YYYY-MM-DD
    parts = ts_str.split(' ')
    date_parts = parts[0].split('-')
    time_parts = parts[1].split(':')
    return f"{date_parts[0]}-{date_parts[2]}-{date_parts[1]}T{time_parts[0]}:{time_parts[1]}:{time_parts[2]}"
```

Wait — actually looking at the logs more carefully: `2025-31-03` means the
31st day can't be month 03, so this must be `YYYY-DD-MM` format. But the
ChatDev codebase uses Python's `%Y-%d-%m` format in some places. Let's
handle both cases: if the "month" > 12, it's YYYY-DD-MM, swap day/month.

### 6.6 Preprocessing block

The first block in the log contains:

```
**task_prompt**: write a program that generates Fibonacci numbers...
**project_name**: FibonacciNumbers
**config_path**: ...
**ChatDevConfig**: ...
**ChatGPTConfig**: temperature=0.2, ...
```

Extract:
- `task_prompt` → `task.description`
- `ChatGPTConfig` → root span `eval_metadata.llm_config`

---

## 7. Implementation File Structure

```
dataset_experiment/
├── chatdev_converter.py      ← Main converter module
└── chatdev_converter_design.md  ← This document
```

The converter will be a standalone script in `dataset_experiment/` (following
the existing convention of script-style, no-package code in that directory).

### Class design

```python
class ChatDevLogParser:
    """Parses a raw ChatDev trajectory string into structured events."""

    def parse(self, log_text: str) -> list[PhaseEvent]:
        """Main entry: split log into phases, extract events."""
        ...

class ChatDevTraceBuilder:
    """Builds a MASEF trace JSON from parsed ChatDev events."""

    def build(self, phases: list[PhaseEvent], log_text: str) -> dict:
        """Construct the complete trace JSON dict."""
        ...

def convert_chatdev_log(log_text: str, run_id: str = "") -> dict:
    """Convenience: parse + build in one call."""
    ...
```

### Data classes

```python
@dataclass
class PhaseEvent:
    phase_name: str
    cycle: int
    assistant_role: str
    user_role: str
    assistant_prompt: str
    user_prompt: str
    messages: list[MessageEvent]
    conclusion: str | None
    code_updates: list[CodeUpdateEvent]
    token_usages: list[TokenUsageEvent]
    software_info: dict
    start_time: str | None
    end_time: str | None

@dataclass
class MessageEvent:
    sender: str
    content: str
    is_start_chat: bool
    turn: int
    timestamp: str | None
    token_usage: TokenUsageEvent | None

@dataclass
class TokenUsageEvent:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float

@dataclass
class CodeUpdateEvent:
    filename: str
    diff: str
    timestamp: str | None
```

---

## 8. CLI Interface

```bash
# Convert a single log file
python chatdev_converter.py --input example_1.txt --output trace.json

# Convert from the MAD_full_dataset.json
python chatdev_converter.py --dataset MAD_full_dataset.json --output-dir traces/

# Convert a specific entry from the dataset
python chatdev_converter.py --dataset MAD_full_dataset.json --trace-id 5 --output trace_5.json
```

---

## 9. Validation

After conversion, verify the trace JSON:

1. **Format detection**: `python -c "import json; d=json.load(open('trace.json')); assert 'spans' in d and 'span_kind' in d['spans'][0]; print('mas format OK')"`
2. **Framework parse**: Run `ArtifactLayerParser.parse_file('trace.json')` and check for non-zero interactions.
3. **Full evaluation**: `python run_evaluation.py --trace-file trace.json`
