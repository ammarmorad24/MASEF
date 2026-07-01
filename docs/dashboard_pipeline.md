# MASEF Dashboard — Pipeline & Architecture

## Overview

Single-page Streamlit app with a custom stage router (not Streamlit multi-page). Five sequential stages connected via `st.session_state` as the shared data bus.

```
UPLOAD ──▶ VALIDATE ──▶ CONFIGURE ──▶ RUNNING ──▶ RESULTS
```

Entry point: `dashboard/main.py` — thin router that injects CSS, inits state, renders a topbar breadcrumb, and dispatches to the current stage's `render()`.

---

## Stage 1 — Upload (`stages/upload.py`)

**What happens:**
- User drops a `.json` trace file into a Streamlit file uploader.
- JSON is parsed; if malformed, an error shows.
- A reference card documents the expected trace format (required keys, validation levels, minimal example).

**State written:**
| Key | Value |
|---|---|
| `trace_json` | Parsed dict |
| `trace_name` | Original filename |
| `trace_path` | Temp file path on disk |

---

## Stage 2 — Validate (`stages/validate.py`)

**What happens:**
1. **L0 — Schema validation** (`validation/validator.py`): Validates `trace_json` against `tracing/masef_trace.schema.json` using `jsonschema` (Draft 2020-12). Produces errors with human-readable messages.
2. **L1–L3 — Capability analysis** (`validation/capability.py`): If L0 passes, progressively checks what the trace supports:
   - **L1**: Span tree (span_id, parent_span_id, timestamps on all spans)
   - **L2**: L1 + I/O values + (token counts or tool signals)
   - **L3**: L2 + traversed graph edges + token counts
3. **Capability map** — 7 boolean flags computed:
   - `call_tree`, `timeline_latency`, `reasoning_eval`, `tool_evaluation`, `communication_analysis`, `cost_analysis`, `ground_truth_comparison`
4. UI shows supported/locked capabilities with colored indicators, warnings, and a schema-preview dataframe.

**State written:**
| Key | Value |
|---|---|
| `validation` | `{"valid": bool, "level": "L0", "errors": [...], "warnings": []}` |
| `capability` | `{"max_level": "L0-L3", "supports": {7 bools}, "warnings": [...]}` |

---

## Stage 3 — Configure (`stages/configure.py`)

**What happens:**
1. **Run ID** — Auto-generated from trace name + timestamp, user-editable.
2. **Layer selection** — Checkboxes for 4 layers: Agents, Tools, Artifact, Performance. Each layer's checkbox defaults based on `Layer.default_on`.
3. **Metric selection** — Per-layer metric checkboxes. Metrics with a `requires` field are grayed out / locked if the trace's capability doesn't support them. E.g., `network_influence` requires `communication_analysis`.
4. **Artifact options** — Step selector, `no_llm_polish`, `code_eval` toggles (only if artifact layer is on).
5. **Command preview** — `command_builder.build_commands()` converts selections into `run_evaluation.py` CLI argv lists, displayed as a preview block.

**Layer/Metric registry** (`config/__init__.py`):
- Agents layer: 7 metrics (loop_detection, upr, network_influence, plan_adherence, coalition_detection, message_manipulation, information_diversity)
- Performance layer: 5 metrics (latency, throughput, resource_utilization, cost_analysis, scalability)
- Tools layer: no granular metrics
- Artifact layer: no granular metrics (has artifact-specific options instead)

**State written:**
| Key | Value |
|---|---|
| `selection` | Dict with enabled layers, metrics, artifact options |
| `run_id` | String identifier |

---

## Stage 4 — Running (`stages/running.py`)

**What happens — this is simulated, not real execution:**
1. `simulator.match_output_dir()` matches the uploaded trace to a **pre-computed** output directory under `evaluation_output/` using 3 strategies:
   - Exact `example_name` match in manifest
   - Fuzzy agent-name overlap (>50% Jaccard)
   - Fallback: first directory with a manifest
2. For each selected layer, `simulator.simulate_layer()` runs:
   - Reads template log lines (e.g., `"Computing ROSCOE scores for {n_agents} agents..."`)
   - Fills placeholders from actual result JSON files in the matched directory
   - Streams lines with randomized delays into a Streamlit log placeholder
   - Updates a progress bar per layer
3. Pipeline rail updates in real-time (idle → active → done for each layer).
4. Auto-advances to Results on completion.

**Why simulated?** The dashboard doesn't call `run_evaluation.py` live. It matches to pre-existing results and animates the UI to look like execution. The `SubprocessRunner` in `runner.py` exists but isn't wired into the running stage — only the simulator is used.

**State written:**
| Key | Value |
|---|---|
| `run_status` | `{"done": True, "layers": {per-layer ok/lines/returncode}, "run_dir": ..., "run_id": ...}` |
| `run_dir` | Path to matched `evaluation_output/<run>/` directory |

---

## Stage 5 — Results (`stages/results.py`)

The largest module (~1215 lines). Loads all result JSONs via `ResultStore` and renders 5 tabs:

### Tab: OVERVIEW
- Manifest summary (model, example name, timestamp)
- Pipeline rail visualization
- Table of all available result files

### Tab: PERFORMANCE
- **Latency**: end-to-end, per-agent bar chart, critical path, per-tool latency
- **Cost**: token consumption breakdown, per-agent stacked bar chart
- **Throughput**: requests/sec, tokens/sec, concurrent capacity
- **Resource utilization**: per-agent table

### Tab: ARTIFACT
- **ROSCOE scores**: combined + 6 sub-dimensions (consistency, compliance, feasibility, cognitive depth, inter-agent coherence, PVI, InfoGain)
- **Score flags** and detailed metric breakdowns
- **Per-agent faithfulness** bar chart, collective metrics
- **Progressive scores** with Z-score drift detection plots
- **Fact table**: facts-per-agent bar chart, drift-causing facts table
- **Hallucination**: grounded/ungrounded donut chart
- **Format compliance**: progressive plot, violations table

### Tab: TOOLS
- Tool profiles table
- Invocation timeline (per-tool latency bars)
- Per-agent tool usage stacked bars
- Invocation log table
- Session summaries

### Tab: AGENTS
- **Communication graph**: interactive Plotly network with curved edges, role-based coloring (entry=orange, terminal=green, tools=blue), topology stats
- **Loop detection**, **plan adherence**
- **Coalition detection**: risk level, info asymmetry, candidate coalitions
- **UPR** (unnecessary path ratio)
- **Message manipulation**: manipulation scores, knowledge fidelity chart
- **Information diversity**: IDS score, pair similarity, diversity contribution

### Export
Three download buttons via `export_tags.py`: CSV (flattened scalars), JSON (all results bundled), Markdown report.

---

## Cross-Cutting Concerns

### State Management (`state.py`)
- `Stage` enum: UPLOAD, VALIDATE, CONFIGURE, RUNNING, RESULTS
- `init_state()`: sets 10 session-state keys with defaults (all None except stage)
- `goto(stage)`: transitions stage
- `can_navigate_to(stage)`: blocks forward jumps and navigation during RUNNING
- `reset()`: returns everything to defaults

### Theme & Styling
- `.streamlit/config.toml`: dark base, orange primary (`#F2924A`), custom bg/text colors
- `theme.py`: named color constants + CSS injection
- `styles.css` (444 lines): topbar sweep animation, breadcrumbs, pipeline rail with pulsing dots, hero blocks, cards, buttons, dropzone, tabs, `prefers-reduced-motion`

### Components (`components/`)
| Component | What it renders |
|---|---|
| `hero()` | Branded stage header (kicker + title + subtitle) |
| `render_rail()` | Orange vertical pipeline connector with step states |
| `render_scorecard()` | Single metric card with colored accent border |
| `render_grid()` | Column layout of scorecards |
| `render_agent_graph()` | Interactive Plotly network graph (NetworkX → Plotly) |
| `render_export_tags()` | CSV / JSON / Report download buttons |

---

## Connection to MASEF Framework

| What | Where | How |
|---|---|---|
| Schema validation | `tracing/masef_trace.schema.json` | `validator.py` loads via relative path (3 parents up) |
| CLI commands | `run_evaluation.py` at repo root | `command_builder.py` builds argv lists targeting it |
| Pre-computed results | `evaluation_output/` at repo root | `simulator.py` matches traces; `ResultStore` reads JSONs |
| Subprocess execution | repo root as cwd | `runner.py` sets cwd (not currently wired in) |

---

## File Map

```
dashboard/
├── main.py                        # Entry: page config, theme, state init, stage router
├── .streamlit/config.toml         # Streamlit theme config
├── DASHBOARD_BUILD.md             # Build plan & architecture rules
├── MASEF_DESIGN_SPEC.md           # Visual design spec
└── app/
    ├── state.py                   # Stage enum, session state, transitions
    ├── theme.py                   # Color constants, CSS injection
    ├── styles.css                 # 444-line custom stylesheet
    ├── config/__init__.py         # Layer/Metric registry (dataclasses)
    ├── validation/
    │   ├── validator.py           # L0 JSON Schema validation
    │   └── capability.py          # L1–L3 capability checks
    ├── execution/
    │   ├── command_builder.py     # UI selections → CLI argv lists
    │   ├── runner.py              # SubprocessRunner (not wired in) + MockRunner
    │   └── simulator.py           # Matches traces → pre-computed output, fakes execution
    ├── results/
    │   ├── schemas.py             # Known result filename registry + labels
    │   └── store.py               # ResultStore: defensive JSON loading
    ├── stages/
    │   ├── upload.py              # File dropzone + reference card
    │   ├── validate.py            # L0 gate + capability readout
    │   ├── configure.py           # Layer/metric checkboxes + command preview
    │   ├── running.py             # Simulated pipeline execution
    │   └── results.py             # 5-tab visualization (1215 lines)
    └── components/
        ├── chrome.py              # hero() header
        ├── pipeline_rail.py       # Vertical step connector
        ├── scorecard.py           # Metric card
        ├── metric_grid.py         # Scorecard column layout
        ├── graph_view.py          # Interactive agent network graph
        └── export_tags.py         # CSV/JSON/Report downloads
```

---

## Key Observations

1. **Running stage is fully simulated** — `SubprocessRunner` exists but isn't used. The dashboard matches to pre-computed results and animates fake logs. Real execution via `run_evaluation.py` is built out in command_builder but never called.
2. **Results stage is massive** — `results.py` at ~1215 lines handles all 5 tabs with inline chart logic, drift detection, and defensive data access. Prime candidate for splitting.
3. **No caching** — `ResultStore` reloads JSON files on every rerun. No `@st.cache_data` usage for result loading.
4. **Capability gating works well** — The `requires` field on metrics cleanly locks features the trace can't support.
5. **Single-page routing** — Custom stage router instead of Streamlit multi-page. Works but means no URL-based navigation.
