# LLM-as-a-Judge: Full Layer Evaluation (Tools + Agents + Artifact)

## Overall Verdict

| Layer | Score | Status |
|---|---|---|
| **Artifact Layer** | 9.5/10 | ✅ Excellent — near production-ready |
| **Agents Layer** | 8.5/10 | ⚠️ Good — structurally sound, minor data quality issues |
| **Tools Layer** | 6.5/10 | ❌ Has the **same sibling-span duplication bug** we fixed in Artifact |

---

## 1. Tools Layer — `tools_layer_traces.json`

### What's Good ✅
- **Tool profiles** are complete: `search_web`, `save_research`, `query_research` all present with full schemas
- **Agent binding** is correct: `search_web` → researchers, `save_research` → db_saver, `query_research` → unbound
- **`invoked` / `invocation_count`** flags are accurate
- **Cross-link index** has span IDs that match the artifact layer ✅
- **Timing data** (start_time, end_time, duration_ms) present per invocation ✅
- **Calling agent** correctly resolved for all invocations ✅

### Critical Issue ❌ — Duplicate Tool Invocations (Same Bug as Artifact V1)

The tools layer reports **12 invocations** but there are only **6 real tool calls**. Every single tool call appears **twice** — once from the OpenInference TOOL span and once from the LangGraph wrapper span.

Evidence:

| Real Call | Span 1 (OpenInference) | Span 2 (LangGraph wrapper) |
|---|---|---|
| search_web #1 | `812137981f7b9ea2` — has `result` text, `raw_input` is plain string | `450ab76f8665659b` — has empty `result`, `raw_input` is `{'query': '...'}` |
| search_web #2 | `c9c054bf85dbbda6` — has `result` text | `b3efa2df9d7ae9b0` — empty `result` |
| save_research | `e8291c4ecbd6a3f7` — has `result` text | `d4489a8d61ab83f0` — empty `result` |

**Pattern:** For every tool call, there's a sibling pair. One span (OpenInference format) has the clean `result` text and a plain string `raw_input`. The other (LangGraph format) has an empty `result` and a dict-style `raw_input` with `{'query': '...'}`. This is the exact same sibling-span problem we fixed in the artifact parser — but the **tools parser never got the fix**.

### Minor Issues
- **`invocation_count: 10`** for search_web and **`2`** for save_research in tool_profiles are also inflated (should be 5 and 1)
- **`total_invocations: 12`** should be **6**
- Some duplicate spans have `"arguments": {}` (empty) — e.g., `tool-12` for save_research has no arguments while `tool-11` has the full content

---

## 2. Agents Layer — `agents_layer_traces.json`

### What's Good ✅
- **All 6 agents** captured and profiled: orchestrator, researcher_1, researcher_2, writer, critic, db_saver ✅
- **Communication graph** is complete and accurate:
  - `entry_point: orchestrator_agent` ✅
  - `terminal_agents: [db_saver_agent]` ✅
  - Parallel fan-out edges (orchestrator → both researchers) ✅
  - Conditional edges (critic → writer OR db_saver) ✅
- **`traversed` flags** are correct: critic→writer is `false` (no revision needed), critic→db_saver is `true` ✅
- **Handoff** correctly captured: critic → db_saver at step 4 ✅
- **6 agent invocations** with correct step ordering ✅
- **Intent extraction** works: "research", "write", "critique", "save_db", "end" ✅
- **System prompts** are complete for all agents ✅
- **`active_agents`** correctly lists all 6 ✅
- **Span IDs** match across layers (cross-linkable) ✅

### Issue 1 — Raw JSON in `input_text` / `output_text`

The `input_text` and `output_text` fields contain **raw, unprocessed JSON blobs** (the full LangGraph state). For example, step-4 (writer) has `input_text` that's a ~4000-character JSON string containing the entire state including all research findings, thinking tokens, and metadata.

This is **by design** for the agents layer (it captures orchestration I/O, not content), but it's worth noting that:
- The `output_text` for researcher agents contains **thinking tokens mixed with final text** (unlike artifact layer which separates them)
- The `input_text` is the full graph state, which is very noisy for downstream analysis

> [!NOTE]
> This is arguably correct for the agents layer — its purpose is orchestration flow, not content extraction. The artifact layer handles clean content. However, if you plan to use agents-layer I/O for evaluation, the raw JSON blobs will need post-processing.

### Issue 2 — `route_taken` Field

The `route_taken` field shows a hardcoded-looking string: `"orchestrator -> researchers (parallel) -> writer -> critic -> db_saver"`. This is good and accurate! But it appears to be generated from the communication graph edges rather than from actual span traversal, which means it might not adapt correctly if a different route is taken (e.g., revision loop).

### Issue 3 — No Session Timing

`start_time`, `end_time`, and `duration_ms` are not present in the session object (even though the agents parser does extract them from the root span — they just aren't being serialized in `_write_agents_layer_traces`).

---

## 3. Artifact Layer — `artifact_layer_traces.json`

### What's Good ✅
- **19 interactions** — correct, deduplicated count ✅
- **Thinking/output separation** works across all steps ✅
- **System prompts** injected on first agent appearance ✅
- **context_tools** properly links tool results to agent responses ✅
- **final_output** contains the full research paper ✅
- **Cross-link index** has 19 entries with correct span IDs ✅
- **Routing noise** filtered ✅
- **Sibling LLM deduplication** working ✅

### Minor Issue — `task_description` Empty
Line 6: `"task_description": ""` — should be populated with "Search about rApps and its usecases"

---

## Cross-Layer Consistency Check

| Check | Result |
|---|---|
| Tool span IDs match across tools↔artifact layers | ✅ `812137981f7b9ea2`, `c9c054bf85dbbda6`, `3dcdaa2b12de0494`, `c7177d8f9efa8ff6`, `f95a5805cf39c8de` all appear in both |
| Agent span IDs match across agents↔artifact layers | ✅ Agent CHAIN span IDs in agents layer correspond to parent spans in artifact |
| Agent names consistent | ⚠️ Tools/Agents use `_agent` suffix (e.g., `researcher_1_agent`), artifact uses node names (e.g., `researcher_1`). This is correct per-layer design but worth documenting |
| Tool counts | ❌ Tools layer says 12, artifact says 6 tool_calls. **Tools layer is wrong (2x inflated)** |
| Agent counts | ✅ Both layers agree on 6 agents |

---

## Priority Fix List

### 🔴 P0 — Tools Layer Sibling Deduplication

The tools parser (`layers/tools/parser.py`) needs the same sibling-span dedup logic we added to the artifact parser. The fix should:

1. Build a `parent_to_children` map (same as artifact parser)
2. For each parent with two TOOL children that have the same `tool_name`, keep the one with a non-empty `result` and skip the other
3. After dedup, `total_invocations` drops from 12 → 6, and `invocation_count` in tool_profiles becomes accurate

### 🟡 P1 — Tools Layer `invocation_count` in Profiles

The `invocation_count` in `tool_profiles` (10 for search_web, 2 for save_research) is sourced from the `tools_registry` in the raw trace, not recalculated after parsing. After fixing P0, this should either be recalculated from actual parsed invocations, or the registry counts should be fixed at trace-export time.

### 🟢 P2 — Session Timing in Agents Layer Output

Add `start_time`, `end_time`, `duration_ms` to the session dict in `_write_agents_layer_traces()` (agents/main.py line 172-182). The parser already extracts these — they just need to be serialized.

### 🟢 P3 — Artifact `task_description`

Populate from `raw.get("task", {}).get("description", "")` — the parser already tries this but the raw trace may store it differently. Check the trace JSON structure.
