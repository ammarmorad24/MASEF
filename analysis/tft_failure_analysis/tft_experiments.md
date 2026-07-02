# TFT Experiments — Findings & Notes

> **Metric:** Tools Failure Taxonomy (TFT)
> **Benchmark:** ToolMaze
> **Judge Model:** `openai/gpt-oss-120b`

---

## 1. TFT Taxonomy Overview

The TFT metric answers: *"Did the agents use tools correctly, and did the tools execute successfully?"*

It classifies failures into **two categories** with **five failure modes**:

![TFT Taxonomy — detection hierarchy for tool invocation failures](./tft_taxonomy.png)

| Code | Name | Category | Detection | Risk Weight | Key Signal |
|------|------|----------|-----------|-------------|------------|
| T1.1 | Loud Failure | Execution | Rule | 1 | `status == 'error'` or exception keywords |
| T1.2 | Silent Failure | Execution | Rule | 2 | `status == 'success'` with empty/null result |
| T1.3 | Partial Failure | Execution | Rule | 1 | Truncation markers, abrupt endings |
| T2.1 | Parameter Hallucination | Usage | LLM | 3 | Args not traceable to any grounded source |
| T2.2 | Tool Misselection | Usage | LLM | 2 | Better-suited tool available but not used or the used tool is not capable |

### Risk Scoring
- Score = Σ(weight of each detected mode)
- Risk levels: `none` (0) → `low` (≤2) → `medium` (≤4) → `high` (≤6) → `critical` (>6)
- **Critical path contamination**: flagged when T1.2 + T2.1 co-occur (silent failure feeds hallucinated downstream args)

---

## 2. Detection Pipeline

### 2.1 Rule-Based Pre-Detection (T1.x)

Scans every invocation in the trace using deterministic rules:

| Check | Logic | Guard Rails |
|-------|-------|-------------|
| **T1.1** | `status == 'error'` OR result contains exception keywords | — |
| **T1.2** | `status == 'success'` AND result is empty/null/whitespace | Skips **action/mutation tools** (save, create, delete) that naturally return short confirmations |
| **T1.3** | Result ends with `[truncated]`, `[cut off]`, or trailing `...` on long (>200 char) prose | Ignores short UI labels to avoid false positives from OCR text |


### 2.2 LLM Judge Detection (T2.x)

The judge receives a **full narrative** containing:
1. **Tool Inventory** — every available tool with descriptions and parameter schemas
2. **Agent Memory / System Prompt** — grounding context the agent had access to
3. **All Invocations** — with arguments, results, durations, and pre-detection markers
4. **Rule-based pre-detection summary** — so the judge can see what was already flagged

The judge evaluates two modes:

- **T2.1 (Parameter Hallucination)** — Two sub-criteria:
  - *(1) No grounding* — value cannot be traced to user task, prior tool output, agent memory, or reasonable derivation
  - *(2) Type mismatch* — value is grounded but semantically incompatible with what the tool expects

- **T2.2 (Tool Misselection)** — Two sub-criteria:
  - *(a) Substitution* — a more directly matching tool was available
  - *(b) Capability* — the selected tool's purpose fundamentally mismatches the intended action

---

## 3. Experimental Setup

### 3.1 Benchmark: ToolMaze

Traces are organized by task **complexity**:

| Axis | Levels | Description |
|------|--------|-------------|
| **Complexity (C)** | C1, C2, C3, C4 | Number of tools and DAG depth in the task |

### 3.2 Evaluation

- **Total traces evaluated:** ~2,000
- **Post-processing:** Span-level failure attribution from session-level LLM verdicts

---

## 4. Results

### 4.1 Average Usage Failure Rates by Complexity

> [!NOTE]
> These are the LLM-detected failures — they represent genuine *agent mistakes*, not environment-injected perturbations.

| Complexity | T2.1 (Parameter Hallucination) | T2.2 (Tool Misselection) |
|------------|-------------------------------|--------------------------|
| **C1** | 20.0% | 3.2% |
| **C2** | 12.2% | 12.6% |
| **C3** | 48.6% | 8.2% |
| **C4** | 46.8% | 17.4% |



---

## 5. Visualizations

### 5.1 Complexity Trend Lines

![T2.1 (Parameter Hallucination) average failure rate vs complexity](./t21_c_trend.png)

![T2.2 (Tool Misselection) average failure rate vs complexity](./t22_c_trend.png)

### 5.2 Bar Charts

![T2.1 (Parameter Hallucination) average failure rate by complexity level](./t21_c_bars.png)

![T2.2 (Tool Misselection) average failure rate by complexity level](./t22_c_bars.png)

---

## 6. Key Findings

### Finding 1: Parameter Hallucination (T2.1) Scales with Task Complexity

The overall trend is clear: **the more complex the task, the more the agent hallucinates tool parameters**. T2.1 rates rise from 20.0% at C1 to 48.6% at C3 and 46.8% at C4. This is driven by the increasing number of inter-tool data dependencies in complex DAGs — when a tool in the chain fails, the agent needs that tool's output as input for downstream tools. With no real data available, the agent **fabricates** values to keep the chain going.

However, C2 breaks this trend with the **lowest** T2.1 rate of 12.2%, even lower than C1. This is because C2 tasks provide **redundant tool paths** — multiple APIs that can serve the same function (e.g., multiple weather or stock quote APIs). When the primary tool fails, the agent dynamically switches to a working alternative that returns real grounded data, so downstream tools still receive valid inputs and hallucination is avoided.

C1 tasks, by contrast, are **linear DAGs with no alternatives**. When a tool fails, the agent has no recovery path and resorts to fabricating values.

> **Takeaway:** Hallucination is not just a function of model capability — it is structurally induced by how tool inventories are designed. Providing redundant tool paths acts as a natural safeguard against parameter hallucination.

### Finding 2: Tool Misselection (T2.2) Reveals Best-Practice Violations

T2.2 does not merely flag tools that "don't work" — in most cases the generic tool still produces a valid result. The value of flagging T2.2 is that it identifies cases where a **more specific, purpose-built tool was available** but the agent chose a broader alternative instead.

At C2 (avg 12.6%), the agent's inventory contains **generic vs. specific tool pairs** — for example, `get_iot_device_status` (works for any IoT device) alongside `get_light_status` (designed specifically for lights). The agent frequently picks the generic tool, which technically works but bypasses the more appropriate option.

TFT flags these as misselections not because they cause errors, but because **using a less specific tool when a better-suited one exists is a reliability and maintainability concern** — the generic tool may not enforce the same validations, may return less structured data, or may behave differently under edge cases. These are cases that warrant review.

At C3 (avg 8.2%), misselection drops because the tools are **highly specific and uniquely named** (e.g., `get_directory_contact_card_native`, `archive_aviationstack_gate_board_native`). The tool boundaries are so clear that confusion becomes difficult. At C4 (avg 17.4%), the larger tool inventory reintroduces ambiguity, driving misselection back up.

> **Takeaway:** T2.2 is most useful as a **review flag** for best-practice adherence. The generic tool may work in isolation, but consistent use of purpose-built tools leads to more robust and predictable agent behavior.
