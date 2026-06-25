# Artifact Layer — MMLU Full-Run Verification & Issues

> **Goal:** Run the artifact layer (ROSCOE + ReCEval) over **all 141 MMLU traces** in
> `traces/annotated_mmlu_traces/*.json` on Colab, flawlessly, and produce paper-ready results
> validated against the `mast_annotation` ground truth.
>
> **Status:** The pipeline can parse and score MMLU traces, **but out of the box a full run
> produces only ONE result file (the last trace) and silently overwrites the other 140.**
> The blockers below must be cleared first. Nothing here has been run — this is a static audit
> of the current code (`backtoverify` branch, last commit `4384448`).

Legend: 🔴 blocker (run is wrong/incomplete without it) · 🟠 correctness (numbers misleading) · 🟢 nice-to-have

---

## 0. What I verified directly (not just inferred)

| Claim | Verified? | Evidence |
|---|---|---|
| All 141 MMLU traces share `framework_name = "AutoGen-MMLU"` | ✅ | `agents_registry.framework_name` in traces |
| Output dir collides without `--run-id` | ✅ | `layers/common/output_layout.py:42-58` returns `framework_name` when no `run_id` |
| Parser handles the MMLU `spans` schema (not `sessions`) | ✅ | `_detect_format` → `mas` branch; `_parse_mas` at `parser.py:467` |
| Parser only reads `tool.input`/`tool.output`, never `output_value` | ✅ | `parser.py:492-493` |
| `Final_Decision` CHAIN span (the answer, e.g. `"D"`) is dropped | ✅ | `_parse_mas` has no `CHAIN` branch; trace tail shows `Final_Decision → output_value:"D"` |
| MMLU span kinds = CHAIN(10), message(9), TOOL(2) per trace | ✅ | `mmlu_trace_100.json` |
| `mast_annotation` = 14 binary MAST failure flags (1.1–3.3) | ✅ | trace tail: `{"1.1":1,"1.2":0,...,"3.3":1}` |
| No batch runner / no aggregation / `mast_annotation` never read in code | ✅ | grep: 0 hits for batch, aggregate, `mast_annotation` consumers |

---

## 1. 🔴 BLOCKERS — must fix before the full run

### 1.1 Run-ID collision — all 141 traces overwrite one directory
`_extract_example_name()` (`output_layout.py:42-58`) returns the trace's `framework_name`
(`"AutoGen-MMLU"` for every MMLU trace) unless an explicit `run_id` is given. So every
invocation writes `evaluation_output/AutoGen-MMLU/roscoe.json` on top of the last one.
**Proof on disk:** `evaluation_output/AutoGen-MMLU/` is a single-trace state.

- **Fix:** pass `--run-id mmlu_trace_<NN>` on every call (both `run_evaluation.py:46` and
  `layers/artifact/main.py` accept it and pass it straight through).
- **Action:** write a driver script that loops the 141 files and threads the file stem as
  `--run-id`. None exists today (`find . -iname '*batch*'` → empty). See §6 for a ready script.

### 1.2 Tool output never captured for MMLU code execution
`_parse_mas` reads only `attrs["tool.input"]` / `attrs["tool.output"]` (`parser.py:492-493`).
MMLU `python_output` TOOL spans carry the result in `output_value`, not `tool.output`.
Result: `Agent_Code_Executor` is scored against **zero tool facts**, so its
`feasibility` and `consistency` default to a trivial **1.0** (visible in the existing
`AutoGen-MMLU/roscoe.json`: `Agent_Code_Executor.feasibility = 1.0`).

- **Fix (`parser.py:492-493`):**
  ```python
  inp = self._clean_text(attrs.get("tool.input", "") or attrs.get("input_value", ""), is_input=True)
  out = self._clean_text(attrs.get("tool.output", "") or attrs.get("output_value", ""), is_input=False)
  ```
- **Why it matters for the paper:** any claim about code-executor grounding/feasibility is
  currently meaningless. Must fix before reporting per-agent feasibility.

### 1.3 No way to skip `tool_opp` (LLM call) in `--artifact-step all`
`--artifact-step all` always runs the `tool_opp` LLM step (`main.py` tool_opp branch); there is
a `--no-llm-polish` flag for fact polish but **no** flag for tool_opp. For an API-free,
deterministic run you must either add `--no-tool-opp`, or run the steps individually and skip
tool_opp (see §6 option B).

- **Fix (small):** add a `--no-tool-opp` flag that short-circuits the tool_opp step.

### 1.4 Pre-warm the ReCEval PVI models once
The two T5-large PVI checkpoints are downloaded from Google Drive on first use
(`layers/artifact/roscoe/models.py`, gdown). On the first of 141 traces this is a multi-GB
download that can fail under Colab's network and abort the run.

- **Fix:** before the loop, run a one-line warm-up so the cache is populated:
  `python -c "from layers.artifact.roscoe.models import ensure_pvi_models; ensure_pvi_models()"`
  (confirm the exact function name in `models.py` — the loader that triggers the gdown download).

### 1.5 No per-trace crash isolation
`run_artifact_metrics` wraps ROSCOE in a broad `try/except` that prints `[ERROR]` and returns
without writing `roscoe.json`. Combined with §1.1, a single failing trace silently produces no
output and the loop marches on. With a proper driver (§6) using per-trace `--run-id` plus a
resume guard, a failed trace is detectable (missing `roscoe.json`) and re-runnable.

- **Fix:** in the driver, log failures to a file and treat a missing `roscoe.json` as "retry".
  Optionally catch `torch.cuda.OutOfMemoryError` at the top of `run_artifact_metrics` to
  skip-and-log instead of dying mid-loop.

---

## 2. 🟠 CORRECTNESS — verify/adjust before trusting the numbers

### 2.1 `compliance` / `feasibility` default to 1.0 when inputs are missing
- `chat_manager` has `system_prompt = null` in every MMLU trace → `compliance = 1.0` by default
  (`mas.py` compliance branch), inflating the MAS average by ~25% (1 of 4 agents).
- Agents with no tool facts get `feasibility = 1.0` (compounded by §1.2).
- **Action for paper:** report agents **with vs without** system prompt / tool facts separately,
  or exclude trivial-1.0 defaults from the averages. Do not present an inflated mean compliance.

### 2.2 `inter_agent` coherence is statistically meaningless on tiny traces
Existing run: `pairs_checked = 2, contradictions = 1 → score = 0.5`. A single contradicting pair
flips the metric from 1.0 to 0.5, and it carries weight in `mas_combined_score`.
- **Action:** gate reporting to `pairs_checked >= 5`; otherwise mark `n/a`. Verify how many
  cross-agent pairs typical MMLU traces yield (likely 1–3 → mostly n/a).

### 2.3 `graph_coherence = 0.7` with `circular_reasoning = true`
The formula `raw_score - 0.3` lets a 2-node cyclic graph score "good" (0.7)
(`reasoning_graph.py`). Looks wrong in a paper.
- **Action:** either floor `score = 0.0` when `circular_reasoning` is true, raise the penalty, or
  normalize by `max(num_nodes, 3)`. Decide and document.

### 2.4 Knowledge-dump threshold uses `consistency` as if it were entailment
`detect_knowledge_dumps` expects an entailment score but is fed `consistency`
(`faithfulness - contradiction`) from `mas.py`. Threshold `entailment < 0.35` was tuned for true
entailment → **over-flags** dumps. Existing trace shows 2 dumps (high).
- **Action:** either pass a true entailment value, or relabel this in the paper as
  "consistency-based dump detection" and note the threshold caveat.

### 2.5 ReCEval is degenerate for agents with < 3 facts
MMLU answers are short (often 1 message / 1-letter answer). PVI needs ≥ 2 facts; cognitive depth
maps PVI-mean-0 to sigmoid(0) = **0.5**, dragging `mas_cognitive_depth` toward 0.5 for short
traces.
- **Action:** skip or mark `n/a` ReCEval per agent when `len(agent_facts) < 3`; report coverage
  (how many agents actually had enough facts).

### 2.6 New dynamic FAISS threshold — verified safe for MMLU (no action)
`mas.py:201-212`: `if min(n_ctx, n_hyp) <= 50 or n_ctx*n_hyp < 500: full Cartesian`. MMLU agents
have ≤ ~15 facts, so intra-agent metrics always use full Cartesian NLI (accurate, cheap ~≤900
pairs/trace). FAISS still applies to inter-agent coherence. **No OOM/slowness risk on MMLU** —
the recent commit is fine here.

---

## 3. 🟢 VRAM / Colab feasibility

Phase budget (`models.py`): NLI+bge ≈ 2.5 GB · bge+2×T5-large ≈ 6.7 GB · bge+GPT-2-XL ≈ 6.7 GB.
Unload sequence between phases is correct (sentence→before inter-agent NLI; NLI→before PVI;
PVI→before InfoGain), with `_force_free()` between agents.

- **T4 (16 GB):** feasible **with** `--receval-no-infogain`. With InfoGain on it's still ~4.4 GB
  in the GPT-2 phase — should fit, but `--receval-no-infogain` is the safe choice for 141 runs.
- **L4/A100:** comfortable, InfoGain on is fine.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is already set in `models.py`.
- **Verify on first trace:** watch `nvidia-smi`; if OOM appears, add `--receval-no-infogain` (or
  drop `--receval` entirely for a ROSCOE-only run).

---

## 4. 🟠 Determinism / reproducibility (paper-critical)

- LLM polish/tool_opp use `z-ai/glm4.7` with `enable_thinking=True` → **non-deterministic even at
  temperature 0**. This is the biggest reproducibility hole.
  **→ Use `--no-llm-polish` (and skip tool_opp) for the canonical, reproducible run.**
- No `torch`/`numpy`/`random` seeds anywhere in `layers/artifact/` (grep: 0 hits).
  **→ Add at the top of `run_evaluation.py`:**
  ```python
  import torch, numpy as np, random
  torch.manual_seed(0); np.random.seed(0); random.seed(0)
  torch.use_deterministic_algorithms(True, warn_only=True)
  ```
- FP16 NLI/PVI/GPT-2 drift at the 4th–5th decimal across runs.
  **→ Report all metrics to 3 decimals; state `--no-llm-polish` as the canonical mode.**

---

## 5. 🔴 Aggregation & ground-truth validation — does not exist yet

- **No cross-trace aggregation** and **`mast_annotation` is never read** anywhere in the codebase
  (grep confirmed). `layers/common/mast.py` only *generates* fresh annotations via an LLM judge;
  it ignores the dataset's existing ground truth.
- `mast_annotation` is a dict of **14 binary MAST failure flags** (`1.1`–`3.3`). This is your
  validation target.
- **You must write** a ~100-line aggregation script that, after the 141 runs:
  1. loads every `evaluation_output/mmlu_trace_*/roscoe.json`,
  2. joins each trace's `scores` with its `mast_annotation`,
  3. computes per-metric **mean / std / coverage** across traces,
  4. computes **point-biserial correlation** between each ROSCOE/ReCEval scalar and each of the
     14 MAST flags,
  5. emits a CSV + a summary table.
- The headline paper finding is exactly "ROSCOE/ReCEval scores correlate with MAST failure
  modes" — the data supports computing it, but the code to produce it is missing.

---

## 6. Ready-to-use Colab recipe

### Pre-flight (once)
```bash
pip install -r requirements.txt
export NVIDIA_API_KEY=...        # only needed if you DON'T use --no-llm-polish
# warm the PVI weights so the first trace doesn't block on a multi-GB download
python -c "from layers.artifact.roscoe.models import ensure_pvi_models; ensure_pvi_models()"
```

### Option A — single command per trace (after applying fixes §1.1–§1.3)
```bash
for f in traces/annotated_mmlu_traces/*.json; do
  rid="$(basename "${f%.json}")"
  [ -f "evaluation_output/${rid}/roscoe.json" ] && continue   # resume
  python run_evaluation.py --layer artifact --artifact-step all \
    -t "$f" --run-id "$rid" \
    --mas-roscoe --receval --receval-no-infogain \
    --no-llm-polish --no-tool-opp \
    || echo "FAILED $rid" | tee -a mmlu_failures.log
done
```

### Option B — no code change to skip tool_opp (chain the steps manually)
```bash
for f in traces/annotated_mmlu_traces/*.json; do
  rid="$(basename "${f%.json}")"
  [ -f "evaluation_output/${rid}/roscoe.json" ] && continue
  python run_evaluation.py --layer artifact --artifact-step parse  -t "$f" --run-id "$rid"
  python run_evaluation.py --layer artifact --artifact-step facts  -t "$f" --run-id "$rid" --no-llm-polish
  ft="evaluation_output/${rid}/fact_table.json"
  python run_evaluation.py --layer artifact --artifact-step roscoe -f "$ft" --run-id "$rid" \
    --mas-roscoe --receval --receval-no-infogain || echo "FAILED $rid" | tee -a mmlu_failures.log
done
```

Outcome: **141 isolated** `evaluation_output/mmlu_trace_*/roscoe.json` files. Then run the
aggregation script from §5.

---

## 7. Prioritized to-do (single source of truth)

**Must fix (run is wrong/incomplete otherwise)**
- [ ] 1.1 Per-trace `--run-id` driver (no overwrites) 🔴
- [ ] 1.2 Capture `output_value` for MMLU TOOL spans in `_parse_mas` 🔴
- [ ] 1.3 Add `--no-tool-opp` flag (or use Option B) 🔴
- [ ] 1.4 Pre-warm PVI models before the loop 🔴
- [ ] 1.5 Driver-level failure logging + resume guard 🔴
- [ ] 5 Aggregation script + MAST correlation 🔴

**Verify / adjust before trusting numbers**
- [ ] 2.1 Split compliance/feasibility by has-prompt / has-tools 🟠
- [ ] 2.2 Gate `inter_agent` to `pairs_checked >= 5` 🟠
- [ ] 2.3 Fix circular-reasoning scoring 🟠
- [ ] 2.4 Align knowledge-dump threshold (entailment vs consistency) 🟠
- [ ] 2.5 Mark ReCEval `n/a` when `facts < 3`; report coverage 🟠
- [ ] 4 Add seeds; run `--no-llm-polish`; report 3 decimals 🟠
- [ ] 3 Confirm VRAM on first trace (`--receval-no-infogain` if T4) 🟠

**Nice-to-have**
- [ ] Capture `Final_Decision` CHAIN span to read the predicted answer directly (enables accuracy) 🟢
- [ ] Document the Colab quickstart + flags in README 🟢

---

## 8. Key file references
- `layers/common/output_layout.py:42-58` — run-id / example-name resolution (collision source)
- `layers/artifact/processing/parser.py:467-528` — `_parse_mas` (MMLU `spans` schema, tool/message handling)
- `layers/artifact/processing/parser.py:492-493` — TOOL input/output extraction (fix target §1.2)
- `layers/artifact/roscoe/mas.py:201-212` — dynamic FAISS threshold (verified safe)
- `layers/artifact/roscoe/mas.py` — compliance/feasibility defaults, ReCEval phase orchestration
- `layers/artifact/roscoe/models.py` — VRAM lifecycle, PVI gdown, `compute_safe_nli_batch`
- `layers/artifact/roscoe/receval_bridge.py` — PVI, InfoGain, cognitive depth, knowledge dumps
- `layers/artifact/main.py` — `run_artifact_layer` / `run_artifact_metrics`, step dispatch
- `run_evaluation.py` — CLI entry (single-trace; needs the driver wrapper)
- `evaluation_output/AutoGen-MMLU/roscoe.json` — the current single-trace result (proof of §1.1)
- `traces/annotated_mmlu_traces/*.json` — 141 traces; `mast_annotation` = 14 MAST flags (ground truth)
