# MASEF Trace Specification — Validation & Handling

> Companion to `masef_trace.schema.json`.
> This document defines what a MASEF trace **is**, the four **validation levels**, the
> **capability report** the dashboard shows before evaluation, and how the upload flow
> should **handle** an incoming trace.

---

## 1. Why a canonical format

Users will upload traces from arbitrary frameworks (LangGraph, CrewAI, AutoGen, OpenAI
Agents SDK, raw OpenInference, …). The evaluation engine cannot branch on every one of
them. So MASEF defines **one canonical trace format** — the shape our own tracer already
emits (`tracing/exporters.py`) — and treats every other format as an *adapter target*:

```
OpenInference / LangSmith / CrewAI / Harbor / custom
                     │
                  Adapter
                     ▼
              MASEF Trace  ◄── validated by masef_trace.schema.json
                     ▼
            Evaluation Engine (ROSCOE / ReCEval, tool-use, comms graph, cost)
```

The canonical format is deliberately the format produced today, so **our own traces pass
without conversion**. New sources get an adapter; the schema stays stable.

---

## 2. Anatomy of a trace

A trace = **static system description** + **runtime sessions**.

| Top-level key | Meaning | Required |
|---|---|---|
| `schema_version` | Spec version, e.g. `"1.0"` | recommended (warn if missing) |
| `agents_registry` | Every agent that exists (name, prompt, tools, who it talks to) | **yes** |
| `tools_registry` | Tools available + invocation counts | for tool metrics |
| `communication_graph` | Directed agent topology (edges, adjacency, which were traversed) | for comms metrics |
| `sessions[]` | One per run; holds the spans | **yes** |
| `export_time`, `session_count`, `span_count`, `metadata` | Provenance | optional |

Inside each **session**: `session_id`, `input_query`, `final_output`, `route_taken`,
and `spans[]`.

Inside each **span**: identity (`name`, `span_id`, `parent_span_id`), timing
(`start_time`, `end_time`, `duration_ms`), `status`, the parsed `openinference` block
(input/output values, model name, token counts, tool name…), and the raw `attributes`
dict (dynamic dotted OTel keys, left open).

Span roles are carried in `attributes["openinference.span.kind"]`: `LLM`, `TOOL`,
`CHAIN`, `RETRIEVER`, `EMBEDDING`.

---

## 3. Validation levels

JSON-Schema validation only proves **Level 0**. Levels 1–3 are *capability* checks run in
code on a Level-0-valid document. A trace is never "invalid" for lacking L2/L3 — it just
unlocks fewer metrics. This is the key idea: report **what can be evaluated**, not a bare
pass/fail.

| Level | Name | Gate | Unlocks |
|---|---|---|---|
| **L0** | Structural | `agents_registry` + `sessions[]` well-formed (the schema) | Trace is accepted |
| **L1** | Execution | spans have `span_id`, `parent_span_id`, `start_time`/`end_time` | Call tree, timeline, latency/throughput |
| **L2** | Evaluation-ready | LLM spans have `openinference.input_value`/`output_value`; TOOL spans have `tool_name`; token counts present | ROSCOE / ReCEval reasoning scores, tool-use scoring |
| **L3** | Research-grade | `communication_graph` with `traversed` edges, `tools_registry` invocation counts, token/cost, optional `ground_truth`/`references` | Coalition/network metrics, cost analysis, reference-based metrics |

Each level **includes** the ones below it.

---

## 4. Capability report (what the dashboard shows)

After L0 passes, compute a capability object and render it as the pre-run readout:

```json
{
  "schema_valid": true,
  "schema_version": "1.0",
  "max_level": "L2",
  "supports": {
    "call_tree":               true,
    "timeline_latency":        true,
    "reasoning_eval":          true,
    "tool_evaluation":         true,
    "communication_analysis":  true,
    "cost_analysis":           false,
    "ground_truth_comparison": false
  },
  "warnings": [
    "sessions[0].input_query is null — reasoning metrics will fall back to the root span input.",
    "schema_version missing — assuming latest."
  ],
  "errors": []
}
```

`supports` flags map directly to which metric checkboxes are **enabled vs greyed-out** in
the Performance tab. A greyed metric shows its reason on hover ("needs token counts").

---

## 5. Errors must be specific

Per the design spec, never emit "Invalid file." Point at the exact path:

| Bad | Good |
|---|---|
| Invalid file | `agents_registry` is missing — every MASEF trace must list its agents. |
| Schema error | `sessions[0].spans[14].span_id` is missing — span cannot be placed in the call tree. |
| Bad type | `sessions[0].duration_ms` expected number, got `"184272.6"` (string). |

Validator output contract:

```json
{
  "valid": false,
  "level": "L0",
  "errors": [
    { "path": "agents_registry", "message": "Missing agents registry." },
    { "path": "sessions[0].spans[14].span_id", "message": "Required field missing." }
  ],
  "warnings": []
}
```

---

## 6. Upload handling flow

```
upload .json
   │
   ▼
parse JSON ──fail──► error: "File is not valid JSON (line N)."
   │ ok
   ▼
detect format
   ├─ looks like MASEF (has agents_registry + sessions) ─► use as-is
   └─ known foreign shape (openinference spans only, crewai, …) ─► run adapter ─► MASEF
   │
   ▼
validate against masef_trace.schema.json  ── L0 fail ──► block, list specific errors
   │ pass
   ▼
compute capability report (L1/L2/L3 + supports + warnings)
   │
   ▼
render schema preview + capability + enabled metrics  ──►  [ Commit trace ]
```

**Pre-upload display** (the "show it before they upload" ask): on the intake panel, before
any file is chosen, show a compact reference card built from this spec — the required
top-level keys, a minimal valid example, and the four levels — so users know what shape to
bring. The schema file ships in this folder for that purpose.

Minimal L0-valid example to show:

```json
{
  "schema_version": "1.0",
  "agents_registry": { "agents": [ { "agent_name": "orchestrator" } ] },
  "sessions": [
    {
      "session_id": "s1",
      "spans": [
        { "name": "root", "span_id": "abc123", "parent_span_id": null }
      ]
    }
  ]
}
```

---

## 7. Validating in code

Python (matches the repo's stack):

```python
import json
from jsonschema import Draft202012Validator

schema = json.load(open("dashboard/masef_trace.schema.json"))
trace  = json.load(open(uploaded_path))

validator = Draft202012Validator(schema)
errors = [
    {"path": "/".join(map(str, e.path)) or "<root>", "message": e.message}
    for e in validator.iter_errors(trace)
]
valid = not errors
```

Then layer the capability checks (L1–L3) as plain functions over the parsed `trace`
(e.g. `has_token_counts(trace)`, `graph_has_traversed_edges(trace)`) and assemble the
report in §4. Keep `jsonschema` for L0 only; keep capability logic in Python so messages
stay in MASEF's voice.

---

## 8. Notes / known gaps in current traces

The reference trace (`traces/research_team_trace_*.json`) is **L2-capable** but:

- has **no** `schema_version` → tracer should add it;
- `session.input_query` / `final_output` / `route_taken` are `null` → the exporter should
  populate these from the root span (the data exists in `spans[0]`);
- no `ground_truth` / `references` / per-run `cost` → L3 reference-based and cost metrics
  stay locked until added.

These are warnings, not blockers — they tell the user (and us) exactly what to enrich to
climb a level.
