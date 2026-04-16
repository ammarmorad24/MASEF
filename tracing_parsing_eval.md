# LLM-as-a-Judge Evaluation: Telemetry Traces & Artifact Layer Parsing

## Evaluation Scope
- **Raw Trace:** [research_team_trace_20260416_221852.json](file:///home/marwantosolve/Documents/GRADUATION%20PROJECT/MASEF%20V2/MASEF/traces/research_team_trace_20260416_221852.json) (2107 lines, ~814 KB)
- **Artifact Layer:** [artifact_layer_traces.json](file:///home/marwantosolve/Documents/GRADUATION%20PROJECT/MASEF%20V2/MASEF/evaluation_output/research_team/artifact_layer_traces.json) (474 lines, ~197 KB)

---

## 1. Overall Verdict

| Dimension | Score (1-10) | Rationale |
|---|---|---|
| **Completeness** | 8/10 | Captures every agent in the pipeline; all 6 agents & 2 tool types present. Some minor gaps listed below. |
| **Accuracy** | 7/10 | Content is faithfully extracted. However, some thinking text leaks into `output_text` and some duplicate agent steps remain. |
| **Faithfulness to MAS** | 8/10 | The trace and parsing together tell a coherent, chronological story of the MAS workflow. |
| **Suitability for Fact Extraction** | 7/10 | Mostly good for downstream LLM judges, but residual issues could produce noise during automated fact extraction. |
| **Overall** | **7.5/10** | **Good but not yet production-ready for automated evaluation.** Specific issues below need fixing. |

---

## 2. What the Traces Capture WELL

### ✅ Full Agent Pipeline Coverage
The artifact layer correctly identifies and sequences all 6 agent roles:
1. **`research_team_query`** — Root orchestration span (step 1)
2. **`orchestrator`** — Topic decomposition into 2 sub-topics (steps 2–3)
3. **`researcher_1`** — Technical architecture research (steps 4, 7, 8, 13, 14)
4. **`researcher_2`** — Use-cases research (steps 5, 9, 10, 11, 16, 17, 19, 20)
5. **`writer`** — Draft synthesis (step 21)
6. **`critic`** — Quality review with score 9/10 (steps 22–23)
7. **`db_saver`** — Database archival with Paper ID #19 (steps 24–29)

### ✅ Tool Invocation Tracking
All 7 tool calls are captured:
- 5× `search_web` tool calls (steps 6, 9, 12, 15, 18) — each with query & mock result
- 2× `save_research` tool calls (steps 26–27) — with full arguments and success response

### ✅ System Prompts Preserved
All 6 agent system prompts are captured at the top-level, enabling a judge to understand each agent's mandate.

### ✅ Thinking/Reasoning Separation
The `thinking_text` field is populated for most agent interactions, successfully separating:
- Internal reasoning (query planning, self-correction, strategy formulation)
- Final output text (clean agent responses)

### ✅ Context Tools
The `context_tools` field correctly surfaces tool results that were available to an agent during its reasoning — critical for evaluating whether the agent used tool outputs properly.

### ✅ Session Metadata
- `input_query`: "Search about rApps and its usecases"
- `final_output`: Complete research paper captured
- `total_interactions`: 29, `total_tool_interactions`: 7, `total_agent_interactions`: 22
- `cross_link_index`: Full span-to-step mapping

---

## 3. Remaining Issues

### 🔴 Issue 1: Thinking Leakage into `output_text` (CRITICAL)
**Step 14** (`researcher_1`): The `output_text` begins with thinking/planning text:
```
"The search tool is returning irrelevant mock results. I will proceed by 
synthesizing the technical information from my internal knowledge base..."
```
This is reasoning chain text that should be in `thinking_text` only, not in `output_text`. A fact-extraction LLM would erroneously treat this self-referential meta-commentary as a factual claim.

> [!CAUTION]
> This directly undermines fact extraction. If a downstream judge extracts "the search tool is returning irrelevant mock results" as a fact, it will pollute the evaluation.

**Root Cause:** The raw `GenerateContent` span at line ~1405 in the trace has the thinking embedded as the *first* output content part (`contents.0`), and the actual summary as `contents.1`. The parser's `_looks_like_thinking` heuristic caught it for `thinking_text` but **also** left it in `output_text`.

### 🟡 Issue 2: Duplicate/Near-Duplicate Agent Steps
Several agent interactions appear twice with near-identical content:

| Pair | Source | Issue |
|---|---|---|
| Steps 4 & 8 | `researcher_1` | Same `thinking_text`, same tool call output |
| Steps 5 & 11 | `researcher_2` | Same `thinking_text`, same tool call output |
| Steps 7 & 8 | `researcher_1` | Same `thinking_text`, one has `context_tools`, other doesn't |
| Steps 10 & 11 | `researcher_2` | Same `thinking_text`, one has `context_tools`, other doesn't |
| Steps 13 & 14 | `researcher_1` | Step 13 clean, step 14 has leaked thinking |
| Steps 19 & 20 | `researcher_2` | Same content, slight formatting difference |
| Steps 24 & 25 | `db_saver` | Same tool call output |
| Steps 28 & 29 | `db_saver` | Same confirmation text |

> [!WARNING]
> These duplicates inflate `total_interactions` from ~15 real interactions to 29. A fact-extraction pipeline would double-count facts and produce inflated scores.

**Root Cause:** The raw trace contains **sibling LLM spans** (`ChatGoogleGenerativeAI` + `GenerateContent`) for every single LLM call. The deduplication logic improved from the first iteration but still lets both siblings through in many cases.

### 🟡 Issue 3: Duplicate `save_research` Tool Calls (Steps 26 & 27)
The `save_research` tool appears twice:
- Step 26: `tool:save_research` with `span_id: 43fa87f298aae6dd`
- Step 27: `tool:save_research` with `span_id: 74f08a38c5ab44eb`

Only one save actually happened (Paper ID: #19). The second is the sibling span's representation.

### 🟡 Issue 4: Duplicate Context Tools
In steps 7, 10, 13, 16, 19 — the `context_tools` array contains the same tool result **twice**:
```json
"context_tools": [
    "Tool Result (tool:search_web): [Mock Search]...",
    "Tool Result (tool:search_web): [Mock Search]..."
]
```
This is because both the `ChatGoogleGenerativeAI` and `GenerateContent` sibling spans report the same tool result.

### 🟢 Issue 5: Missing Session Timing (MINOR)
The artifact layer JSON doesn't include `start_time`, `end_time`, or `duration_ms` for the session. The raw trace has this data:
- Start: `2026-04-16T22:18:59.193469`
- End: `2026-04-16T22:22:02.828775`
- Duration: ~183.6 seconds

### 🟢 Issue 6: Critic Routing Step (Step 23)
Step 23 shows the critic agent with the entire state object as `input_text` and just `"db_saver"` as `output_text`. This is a LangGraph routing decision, not a meaningful agent response. It should be filtered out by the `_INTERNAL_CHAIN_NAMES` or `_ROUTING_PATTERNS` logic.

---

## 4. Does the Parsing Express "Everything the MAS Did"?

### What IS well-represented:
| MAS Activity | Captured? | Where |
|---|---|---|
| User query received | ✅ | Step 1 `input_text` |
| Topic decomposition into 2 sub-topics | ✅ | Step 2-3 orchestrator output |
| Researcher 1 search attempts (2 queries) | ✅ | Steps 6, 12 tool calls |
| Researcher 1 final summary | ✅ | Step 13 output |
| Researcher 2 search attempts (3 queries) | ✅ | Steps 9, 15, 18 tool calls |
| Researcher 2 final summary | ✅ | Step 19 output |
| Writer synthesizing final article | ✅ | Step 21 output |
| Critic scoring 9/10 with feedback | ✅ | Step 22 output |
| DB save with Paper ID #19 | ✅ | Steps 24, 26 |
| Final research paper | ✅ | Session `final_output` |
| Agent reasoning chains | ✅ | `thinking_text` fields |
| Tool results feeding agent decisions | ✅ | `context_tools` fields |

### What is MISSING or NOISY:
| MAS Activity | Issue |
|---|---|
| Session timing (3 min execution) | Missing from artifact |
| Token usage per agent | Not extracted |
| LLM model used (`gemma-4-26b-a4b-it`) | Not surfaced |
| Agent-to-agent handoffs | Implicit via step ordering, not explicit |
| Score/approval metadata | Embedded in text, not structured |

---

## 5. Recommendations for Production-Ready Quality

### Priority 1: Fix Sibling Span Deduplication (HIGH)
The parser already has dedup logic, but it's not catching all sibling pairs. The fix should:
1. Group spans by `parent_span_id`
2. When siblings share the same parent, keep only the `GenerateContent` span (it has cleaner structured output)
3. Apply this **before** interaction building, not after

### Priority 2: Fix Thinking Leakage (HIGH)
In `_extract_llm_output`, when a span has multiple output content parts where `contents.0` is thinking and `contents.1` is the actual text:
- Only `contents.1` should go to `output_text`
- `contents.0` should go to `thinking_text`
- Currently both may end up concatenated in `output_text`

### Priority 3: Filter Routing Steps (MEDIUM)
Add `"db_saver"` single-word routing outputs to the filter. Step 23's output of just `"db_saver"` is a graph routing decision, not agent content.

### Priority 4: Deduplicate Context Tools (LOW)
Before appending to `context_tools`, check if the same tool result string is already present.

### Priority 5: Add Session Timing (LOW)
Surface `start_time`, `end_time`, and `duration_ms` from the root span into the session object.

---

## 6. Summary Judgment

> [!IMPORTANT]
> **The traces and parsing are approximately 75% of the way to production quality.** The raw telemetry traces are rich and comprehensive — they capture everything the MAS did. The artifact layer parser successfully extracts the narrative flow and separates reasoning from output. However, **the sibling-span duplication issue inflates interaction counts by ~2x**, and **thinking leakage in step 14 would corrupt fact extraction**. With the 5 fixes above, this pipeline would be reliable for automated LLM-as-a-judge evaluation.
