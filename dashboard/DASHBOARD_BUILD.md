# MASEF Dashboard — Build Brief

> Read `MASEF_DESIGN_SPEC.md` first — it has the concept, palette, type system, stages, and per-tab visualization spec. This file is the **execution plan + engineering rules**.

---

## 1. Stack

- **Streamlit** (Python) — single app, shells out to the existing `run_evaluation.py` CLI and reads the result JSONs back. No second codebase.
- **Plotly** for charts (interactive, themeable to the dark palette). Use `streamlit-agraph` (or Plotly network) for the agent communication graph.
- **jsonschema** (Draft 2020-12) for trace validation against `masef_trace.schema.json`.
- Theming via `.streamlit/config.toml` + one injected `styles.css`.

**Honest limit:** Streamlit is not a free-form HTML/CSS canvas. We theme aggressively (colors, fonts, surfaces, the pipeline rail) but do not fight the framework for pixel-exact layouts. Where the design needs something Streamlit can't do natively, downgrade gracefully rather than hack fragile HTML.

---

## 2. SOLID / architecture rules

The app must be cleanly separated — **no monolithic `main.py`**. `main.py` is a thin router only.

- **Single responsibility**: validation, command-building, subprocess execution, result loading, and rendering are each their own module.
- **Open/closed**: adding a new layer or metric = adding a config entry + a renderer, never editing the core loop.
- **Dependency inversion**: rendering reads from a `ResultStore` interface, not from disk paths directly; execution goes through a `Runner` interface (so it can be mocked/tested without spawning real subprocesses).
- Every layer/metric is described by **declarative config** (see §5), not hardcoded branches.

---

## 3. Folder structure

```
dashboard/
  main.py                     # thin entry: st.set_page_config + stage router
  masef_trace.schema.json     # (already here) L0 validator
  MASEF_DESIGN_SPEC.md        # design spec
  MASEF_TRACE_SPEC.md         # trace format + levels + capability report
  DASHBOARD_BUILD.md          # this file
  .streamlit/
    config.toml               # base theme tokens
  app/
    state.py                  # session-state keys + stage enum + transitions
    theme.py                  # inject styles.css, fonts, palette constants
    styles.css
    validation/
      validator.py            # jsonschema L0 + L1/L2/L3 capability report
      capability.py           # supports{} computation + warnings
    execution/
      command_builder.py      # selection dict -> run_evaluation.py argv (§5)
      runner.py               # subprocess, stream stdout, per-layer status
    results/
      store.py                # ResultStore: load evaluation_output/<run>/*.json
      schemas.py              # typed access to each result shape (§6)
    stages/
      upload.py
      validate.py
      configure.py
      running.py
      results.py
    components/
      pipeline_rail.py        # the orange rail (signature element)
      scorecard.py
      graph_view.py           # agent communication graph
      metric_grid.py
      export_tags.py          # CSV / JSON / Report
```

---

## 4. Stage routing

One `stage` enum in session state: `UPLOAD → VALIDATE → CONFIGURE → RUNNING → RESULTS`. `main.py` dispatches to the matching `stages/*.py`. Each stage reads/writes well-known session keys (`trace_json`, `capability`, `selection`, `run_dir`, `run_status`). A persistent top bar shows the wordmark + a stage breadcrumb. Back-navigation allowed except mid-run.

---

## 5. Command matrix (selection → argv)

`command_builder.py` turns the configure-stage selection into real CLI calls. Ground truth is `howtorun.txt`. One subprocess **per selected layer**:

| Layer | Base command | Selectable flags |
|---|---|---|
| agents | `python run_evaluation.py --layer agents -t <trace>` | (metrics filtered in view; layer runs its metric suite) |
| tools | `python run_evaluation.py --layer tools -t <trace>` | — |
| artifact | `python run_evaluation.py --layer artifact --artifact-step <step> -t <trace>` | `--no-llm-polish`, `--mas-roscoe`, `--roscoe-groups <g>`, `-m <model>` |
| performance | `python run_evaluation.py --layer performance -t <trace>` | `--performance-metrics <m...>` |
| all | `python run_evaluation.py --layer all -t <trace>` | — |

Rules:
- Always pass `-o <output_root>` so the dashboard knows exactly where results land; resolve `<run>` dir from there.
- Artifact is multi-step (`parse → facts → roscoe → code_eval`); respect the step the user picked and the dependency order.
- Capture stdout/stderr line-by-line → stream to the running stage; mark a layer `error` on non-zero exit but keep other layers going.
- **Never interpolate user text into the shell unquoted.** Build argv as a list, no `shell=True`.

> ⚠️ `howtorun.txt` currently contains live API keys committed in plaintext — rotate them and move secrets to env/.env; the dashboard must read keys from the environment, never display them.

---

## 6. Result shapes the renderers consume

Confirmed from real files in `evaluation_output/`. `results/schemas.py` wraps each:

- `manifest.json` → `example_name`, `layers[]`, `paths{}` (per-result absolute paths), `updated_at`.
- `agents_network_influence.json` → `session_results[].agent_metrics{agent → in/out_degree, betweenness, closeness, reachable_agents, influence_capacity}` + `system{node_count, edge_count, density, diameter, topology_class, is_dag, top_hub, top_bottleneck, top_influencer, top_authority}`.
- `agents_coalition_detection.json` → `session_results[].{private_channels[], strongly_connected[], information_asymmetry{gini, agent_scores{}}, candidate_coalitions[], risk_summary{risk_level, risk_flags[], total_flags}}`.
- other `agents_*.json` → `{metric, generated_at, session_results[]}` (uniform envelope).
- `roscoe.json` → `{scores{24 floats}, score_descriptions{24 strings}, mas_detail{per_agent_faithfulness, cross_agent_consistency, propagation_quality, collective_metrics}, num_tool_facts, num_agent_facts}`.
- `hallucination.json` → `{summary{hallucination_rate, groundedness_score, grounded/partial/ungrounded counts, ...}, groundedness{fact_details[]}, clusters[], hallucinations[]}`.
- `performance_latency.json` → `{e2e_latency_ms, per_agent_latency{avg/min/max/p50/p95}, per_tool_latency, per_model_latency, critical_path[], critical_path_ms, parallelism_ratio, hotspots[]}`.
- `performance_cost_analysis.json` → `{total_tokens{prompt/completion/total/reasoning}, per_model_tokens, per_agent_tokens, estimated_cost_usd{total/per_model/per_agent}, reasoning_token_ratio}`.
- `performance_{throughput,resource_utilization,scalability}.json`, `tools_layer_traces.json`, `fact_table.json` — load defensively.

**Defensive loading is mandatory:** every result file may be absent (layer not run), partial, or have empty arrays (e.g. `hotspots: []`, `strongly_connected: []`). Render an empty-state, never crash.

---

## 7. Build order

1. Scaffold the app: `main.py` router, `app/state.py` stage enum, `theme.py` + `styles.css` + `.streamlit/config.toml` with the palette and fonts. Empty stages so the frame exists.
2. **Upload + Validate**: dropzone, JSON parse, `validator.py` (jsonschema L0) + `capability.py` (L1–L3 report). Specific error rendering. This is the gate — get it solid.
3. **Configure**: declarative layer/metric config → checklists, capability-driven greying, `command_builder.py` producing correct argv (unit-test against `howtorun.txt` examples).
4. **Running**: `runner.py` subprocess + stdout streaming, `pipeline_rail.py` (the signature orange rail), per-layer status.
5. **Results**: `store.py` defensive loaders, then tabs in order — Overview → Performance (easiest shapes) → Artifact → Agents (graph last). `export_tags.py`.
6. Polish: responsive collapse, focus rings, `prefers-reduced-motion`, the one load animation. Stop there.

---

## 8. Hard guardrails

- No purple/indigo, no gradients, no glassmorphism, no soft drop-shadows (hairlines instead), no emoji icons, no Inter + JetBrains Mono.
- No monolithic file — honor the module split in §3.
- No `shell=True`; no secrets in the UI or logs; argv as lists.
- No crashing on missing/partial result files — empty states everywhere.
- Don't center everything — dense panel, not a landing page.

## 9. Do instead

- Sharp 2px corners, 1px hairlines, the blue/orange/red functional color system exactly.
- Space Grotesk + IBM Plex Sans + IBM Plex Mono in their roles.
- The orange pipeline rail as the one real flourish.
- Specific, active-voice microcopy and real error messages.
- Declarative config + interfaces (Runner, ResultStore) so new layers/metrics drop in without touching the core.
