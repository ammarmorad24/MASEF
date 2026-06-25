# Artifact Layer on Colab (MMLU) — Bottlenecks & Fixes

This document explains the bottlenecks that slow the **artifact layer** when run
over many MMLU traces on Google Colab, and the fixes applied to make
`mmlu_run_artifact.sh` actually run and run faster.

Pipeline in scope (no `code_eval`):

```
parse -> fact extraction -> LLM polish -> ROSCOE (MAS, full options) -> ReCEval (PVI + InfoGain)
```

---

## TL;DR — what changed

| # | Change | Files |
|---|--------|-------|
| F1 | Rewrote the run script: removed undefined `--judge-*` flags, kept the inline key, set a persistent HF cache, call the in-process batch runner | `mmlu_run_artifact.sh` |
| F2 | Added a declarative `reasoning` artifact step = parse+facts+polish+roscoe+receval (skips `code_eval`/`format_compliance`/`tool_opp`) | `layers/artifact/main.py`, `run_evaluation.py` |
| F3 | New **in-process batch runner** — loads all models once and loops over every trace in a single process | `run_mmlu_batch.py`, `layers/artifact/roscoe/base.py` |
| F4 | Shared scorer/`ModelManager` injection so the embedding model isn't loaded 2–3× | `layers/artifact/main.py`, `base.py` |
| F6 | Configurable polish delay; polish now uses the project default model (no reasoning-stream) | `layers/artifact/roscoe/trace_claims.py`, `core/llm.py` |
| F8 | Project-wide default LLM = `google/diffusiongemma-26b-a4b-it` via NVIDIA NIM | `core/llm.py`, `layers/config.py`, `layers/performance/pricing.py` |

---

## Correctness blockers (the batch couldn't run)

### I1 — The script failed on every trace
`mmlu_run_artifact.sh` passed `--judge-provider`, `--judge-model`, and
`--judge-api-key-env`, but `run_evaluation.py` never defined those flags. argparse
rejects unknown arguments, so every invocation exited with
`error: unrecognized arguments` before doing any work.

**Fix:** removed those flags. There is no judge in this pipeline (the judge only
existed for `code_eval`, which we don't run). The polish model is selected with
`-m` and otherwise defaults to the project default.

### I2 — `--artifact-step all` did extra, unwanted work
`run_artifact_layer` (`layers/artifact/main.py`) under `all` also runs
`code_eval` (an NVIDIA judge LLM call per code block), `format_compliance`, and
`tool_opp` (another LLM call plus a third embedding-model load). None of these are
in the requested pipeline.

**Fix:** added a dedicated **`reasoning`** step that runs only
parse → facts(+polish) → ROSCOE(+ReCEval), leaving the `all` behaviour untouched.

### I3 — Hardcoded API key (kept by request)
The `NVIDIA_API_KEY` is committed inline in the script. Per project convention
secrets should come from the environment, but **this was kept as-is by request**
for Colab convenience. If the repo is shared, rotate/remove the key.

---

## Performance bottlenecks

### B1 — Subprocess-per-trace cold start (the dominant cost)
The old loop launched a fresh `python run_evaluation.py` for every trace. Each
launch re-imported torch / transformers / sentence-transformers (~10–20s) and
rebuilt the `ModelManager` before any scoring. MMLU traces are tiny, so this fixed
overhead dominated and scaled linearly with trace count.

**Fix (F3):** `run_mmlu_batch.py` builds a single shared `ModelManager` and loops
over all traces in one process. `RoscoeFactScorer` now accepts an injected
`ModelManager` (`models=...`), so weights load **once** for the whole batch.

### B2 — Re-downloads on Colab's ephemeral disk
First use per session downloads bge-large-en-v1.5 (~1.3GB), nli-deberta-v3-large
(~870MB), gpt2-xl (~6GB), and the two PVI T5-large models from Google Drive via
`gdown` (~3GB, rate-limited and occasionally flaky — see
`layers/artifact/roscoe/models.py:ensure_pvi_models`). A runtime reset wipes
`~/.cache/huggingface` and `pvi_models/`, forcing a full re-download.

**Fix (F5, partial):** the script points `HF_HOME` at
`/content/drive/MyDrive/masef_cache/hf` when Drive is mounted, so HF weights
persist across sessions. For the PVI models, copy `pvi_models/` to Drive once and
symlink/restore it, or keep the Colab runtime warm. If `gdown` is rate-limited,
download the two zips manually from the folder URL in `ensure_pvi_models` and
extract them into `layers/artifact/roscoe/pvi_models/`.

### B3 — The embedding model was loaded 2–3× per run
bge-large was loaded separately in fact extraction (`trace_claims.py`, with
`scorer=None`), in ROSCOE (`base.py`), and again in `tool_opp` (`main.py`).

**Fix (F4):** the batch runner passes one `RoscoeFactScorer` (wrapping the shared
`ModelManager`) into both `generate_fact_table` and `run_artifact_metrics`, so
fact-extraction embeddings reuse the already-loaded model. `tool_opp`'s extra load
is gone because the `reasoning` step doesn't run it.

### B4 — ReCEval runs single-example forward passes (no batching)
PVI runs two T5-large forward passes per step (domain + meta + full chains per
agent, plus the global pipeline — `receval_bridge.compute_pvi_chain`); InfoGain
runs two GPT-2-XL passes per step (`compute_infogain_chain`). All one example at a
time. This is the heaviest compute once models are loaded, though tolerable on GPU
for short MMLU chains.

**Status:** documented as a future optimization (batch the per-step pairs). Not
changed now to avoid altering numeric results.

### B5 — GPT-2-XL InfoGain is the single largest piece
The InfoGain phase loads gpt2-xl (~6GB) on top of the PVI T5 models. **Kept** (GPU
Colab). To trade some signal for speed/VRAM, pass `--receval-no-infogain`.

### B6 — LLM polish latency
`_polish_claims_with_llm` (`trace_claims.py`) is sequential per agent/chunk with a
hardcoded inter-chunk `time.sleep(4)` and 25s×attempt retry backoff. The previous
default polish model (`z-ai/glm4.7`) ran with `enable_thinking=True`, emitting long
reasoning streams.

**Fix (F6):** the inter-chunk delay is now configurable via `MASEF_POLISH_SLEEP`
(seconds; the script sets `1`). Polish now uses the project default
`google/diffusiongemma-26b-a4b-it`, which is **not** subject to the
`enable_thinking` special-case, so it doesn't emit reasoning streams.

### B7 — Per-trace VRAM reload
The NLI → PVI → GPT-2-XL load/unload lifecycle is correct for a 16GB T4, but with
the old subprocess-per-trace model every model reloaded from disk each trace.
Sharing the `ModelManager` (F3) keeps imports and downloads out of the per-trace
loop; models still reload lazily after the ReCEval unload phases, which is expected
on a 16GB GPU.

---

## Project-wide default LLM (F8)

Anything that needs an LLM now defaults to **`google/diffusiongemma-26b-a4b-it`**,
served via NVIDIA NIM (`https://integrate.api.nvidia.com/v1`, `NVIDIA_API_KEY`),
since that is the only key configured. The default lives in one place:

- `core/llm.py` → `DEFAULT_MODEL` constant; the `LLMConfig` dataclass and every
  factory (`google`, `openrouter`, `groq`, `cerebras`, `nvidia`, `artifact`,
  `artifact_tool_opp`) default to it, and a bare `get_llm()` uses the NVIDIA path.
- `layers/config.py` → `FACT_LLM_MODEL` and `CODE_EVAL_MODEL` default to it
  (still overridable via their env vars).
- `layers/performance/pricing.py` → free-tier pricing entry added.

Example MAS apps under `examples/` still use their own explicit model/provider and
are out of scope for the evaluator default.

> If `google/diffusiongemma-26b-a4b-it` is **not** served by NVIDIA NIM, switch the
> default provider/base_url in `core/llm.py` to the correct endpoint.

---

## How to run on Colab

```bash
# 1) (Recommended) mount Drive so model weights persist across sessions
#    from google.colab import drive; drive.mount('/content/drive')

# 2) all traces
bash mmlu_run_artifact.sh

# 3) or a range (inclusive)
bash mmlu_run_artifact.sh 1 50
```

Results land in `evaluation_output/mmlu_batch_results/<run_id>/` per trace:
`fact_table.json`, `roscoe.json` (with `mas_*` scores + ReCEval PVI/InfoGain),
`artifact_layer_traces.json`, `receval_trees/`. There is **no** `code_blocks.json`
or `tool_opportunity.json` (those stages are intentionally skipped).

Useful env vars: `MASEF_POLISH_SLEEP` (inter-chunk polish delay, seconds),
`HF_HOME` (model cache location), `FACT_LLM_MODEL` / `CODE_EVAL_MODEL` (model
overrides).

---

## Before / after

| | Before | After |
|---|--------|-------|
| Runnable? | No — argparse error on every trace | Yes |
| Extra LLM stages | code_eval + tool_opp per trace | none |
| Python/torch import | once per trace | once per batch |
| Model downloads | every session (ephemeral) | once, persisted to Drive |
| Embedding model loads | 2–3× per trace | once, shared |
| Polish model | glm4.7 with thinking stream | diffusiongemma, no stream |

The dominant win is collapsing N process cold-starts into one. The remaining
per-trace cost is the genuine GPU work (NLI + PVI + InfoGain), plus lazy model
reloads after ReCEval's unload phases — expected on a 16GB T4.

## Future optimizations (not applied)
- Batch ReCEval per-step forward passes (B4) instead of one example at a time.
- Persist `pvi_models/` to Drive automatically.
- Optionally keep bge/NLI resident across traces by deferring the ReCEval unload
  until the end of the batch (needs careful VRAM budgeting on T4).
