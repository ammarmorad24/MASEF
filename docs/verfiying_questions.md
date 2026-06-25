# MASEF — Graduation Project Maturity Checklist (Answered)

> **Project:** MASEF — Multi-Agent System Evaluation Framework
> **What it is:** An offline, layered **CLI + Streamlit** toolchain that traces any LangGraph-based multi-agent system (MAS) with OpenTelemetry, then scores its reasoning, communication, tool use, cost, and performance through four evaluation layers.
> **What it is *not*:** A hosted web service. It has no REST API, no auth, no multi-tenancy, and is run locally per analysis. Answers below are framed honestly around that reality.

**Pipeline at a glance:**
`run_example.py` (trace a MAS) → `traces/*.json` → `run_evaluation.py --layer all` (agents / tools / artifact / performance) → `evaluation_output/<run_id>/*.json` → `streamlit run dashboard.py` (visualize).

---

## Part 1 — Software Maturity Checklist

### 1. Final Gate

**Can your system be deployed and accessed live right now?**
Not as a live service. MASEF is a local Python CLI tool with a local Streamlit dashboard — there is no Dockerfile, docker-compose, K8s manifest, or CI/CD config anywhere in the repo. It runs via three entry points: `run_example.py` (trace generation), `run_evaluation.py` (evaluation), and `streamlit run dashboard.py` (local UI, binds to localhost per `.streamlit/config.toml`).

**Can it handle multiple concurrent users without crashing? Evidence?**
No, and we do not claim it can. There is no concurrency or multi-tenancy design. Tracing uses process-global singletons (`tracing/config.py:30-32`), the `FileSpanExporter` writes to a single shared file with no locking (`tracing/exporters.py:142-169`), and the dashboard reads/writes shared `evaluation_output/` and `traces/` folders. It is a single-user, single-process batch analysis tool by design.

**Can a new user set it up from scratch in a few minutes?**
Yes. Setup is documented in `howtorun.txt`: `pip install -r requirements.txt`, export one LLM API key (Google / OpenRouter / Groq / Cerebras / NVIDIA), then run an example. No database server, no compilation, no external services — each example ships its own SQLite DB. The only slow path is first-time install of torch / sentence-transformers / faiss, and ReCEval metrics require a GPU (T4-class).

**Can you explain every major design and implementation decision?**
Yes — see §2 (architecture), §11 (engineering understanding), and the 19 design docs under `docs/` (one per metric). Each evaluation layer follows the same `parser → models → metrics → printer → main` structure, and the deepest component (ROSCOE/ReCEval) is documented equation-by-equation in `docs/roscoe_deep_dive.md`.

---

### 2. Architecture & Design

**What architecture did you choose (monolith / microservices / hybrid)? Why?**
A **single-process, layered pipeline** (a well-structured monolith). Data flows one direction through file-based handoffs: LangGraph execution → OpenTelemetry instrumentation → JSON trace → four evaluation layers → per-layer JSON → dashboard. We chose this because the workload is offline batch evaluation of trace files; a service/microservice boundary would add operational complexity with no benefit for a research tool.

**What trade-offs did you consider?**
- `SimpleSpanProcessor` (immediate flush) over `BatchSpanProcessor` for reliable trace capture (`tracing/config.py:47`).
- Deterministic vs LLM-polish modes for fact extraction (`--no-llm-polish`).
- Per-step re-runnable artifact stages (`--artifact-step parse|facts|polish|tool_opp|roscoe|code_eval`) so expensive NLI scoring isn't repeated.
- CPU-default with optional GPU for ROSCOE NLI; optional `psutil`/`tiktoken` with graceful fallback.
- FAISS ANN pre-filtering to avoid O(N²) inter-agent NLI (see §4b).

**What are the main components/services, and the responsibility of each?**
| Component | Responsibility |
|---|---|
| `run_example.py` | Generic CLI runner; configures tracing, dynamically loads an example, injects agent/tool/graph metadata via the registry contract |
| `tracing/` | OpenTelemetry infra — `config.py` (provider + LangChain instrumentation), `exporters.py` (`FileSpanExporter`), `schemas.py` (`SpanRecord`/`TraceSession`) |
| `examples/` | Three reference LangGraph MAS (`call_center`, `research_team`, `consensus_council`), each with the adapter `registry.py` |
| `layers/` | Four evaluation layers (`agents`, `tools`, `artifact`, `performance`) + `common/` layout helpers; `config.py` centralizes thresholds |
| `run_evaluation.py` | Top-level orchestrator; argparse front-end dispatching to each layer |
| `dashboard.py` | Streamlit UI (Dashboard / Fact Table / Hallucination / Performance / Run Evaluation tabs) |
| `core/` | `llm.py` (provider factory), `resource_monitor.py` (psutil/pynvml sampler), `state.py` (base TypedDicts) |

**Where can your system fail, and how did you handle that?**
Handled via ~99 try/except blocks plus graceful skips: optional-dependency probes (`core/resource_monitor.py:40-54`), LLM rate-limit retries with backoff (`core/llm.py` `max_retries=3`, `timeout=120s`), VRAM phase management + adaptive NLI batch sizing (`layers/artifact/roscoe/models.py`), FAISS→numpy fallback, and per-step independent CLI commands so one stage's failure doesn't poison the rest. **Gaps:** no circuit breaker, no queue/backpressure, no health check; failures past the retry budget print an error and terminate.

---

### 3. Functional Completeness

**Are all core features implemented and working end-to-end?**
Yes, demonstrated on the shipped examples. Concrete on-disk evidence: `traces/research_team_trace_20260417_003354.json` (184s session, 52 spans) flows through `run_evaluation.py` into `evaluation_output/research_team/` (14 output files including `roscoe.json`, `performance_latency.json`, `fact_table.json`), which the dashboard then renders. Verified on `call_center`, `research_team`, `consensus_council`, plus an `AutoGen-MMLU` import. It has **not** been proven on an arbitrary third-party MAS — each new MAS requires a ~50-line `registry.py` adapter.

**What are the main user flows, and are they fully tested?**
Three flows: (1) generate a trace, (2) run one or more evaluation layers, (3) view results in the dashboard. They are exercised manually (the committed outputs are the evidence) but **not** covered by an automated test suite.

**How do you handle invalid input and edge cases?**
At the CLI boundary via argparse: `--trace-file` existence checks, step-specific requirement enforcement, and `choices=` enums for every mode flag (so invalid values are impossible). Inside metrics there are defensive raises and empty-input guards (e.g. empty fact chains return neutral scores, single-fact agents short-circuit). Weakness: malformed trace JSON / missing span fields are handled inconsistently — many functions assume a correct schema.

---

### 4. Testing

**What types of tests did you implement (unit / integration / E2E)?**
Honestly: **none.** A repo-wide search for `test_*.py`, `*_test.py`, `conftest.py`, a `tests/` dir, `pytest.ini`, or `pyproject.toml` returns zero results. (The `unittest` code in `layers/artifact/code_eval/base.py` is *generated by an LLM to evaluate the MAS's code blocks* — it is not a test of MASEF.) This is the single weakest area of the project and the top priority for improvement.

**What critical scenarios are covered by tests?**
No assertion-bearing tests exist. Regression detection today is manual: hand-crafted "test trace" JSON fixtures (e.g. `trace_loop_detection.json`, `trace_plan_adherence.json`, `trace_upr.json`) are run interactively, and committed `evaluation_output/` snapshots act as informal baselines.

**What happens when something fails? Do you test failure cases?**
The code has real failure-handling paths (LLM retry on 429/timeout/queue, subprocess timeouts for code-eval, optional-dep fallbacks, VRAM cleanup), but **none of these are covered by automated failure tests** — if a retry path silently broke, nothing would catch it.

---

### 4b. Performance & Load Testing

**How many users / RPS / concurrency can your system handle?**
Not applicable as a service metric — MASEF is an offline batch CLI with no server. The only "RPS/throughput" numbers it produces describe the *traced* MAS, not MASEF itself (e.g. `performance_throughput.json` records `requests_per_second: 0.282`, `tokens_per_second: 303.9` for one analyzed session).

**What are your average and p95 latency?**
Again, measured for the analyzed MAS, not MASEF. For the research_team sample: end-to-end `184272 ms`, per-agent p50/p95 in `performance_latency.json` (slowest: `writer_agent` p95 ≈ 47.5 s; fastest: `search_web` tool p95 ≈ 12.8 ms). Methodology is documented in `docs/latency_analysis_metric.md` (interpolated percentiles, critical-path = longest DAG chain, parallelism ratio).

**Where is the performance bottleneck, and why?**
MASEF's own bottleneck is the **artifact layer's ML stack** (ROSCOE Tier-2 NLI + ReCEval), which is VRAM-bound on a T4 (DeBERTa-v3-large NLI + T5-large ×2 + GPT-2-XL). Documented in `docs/roscoe_deep_dive.md` and visible in the VRAM lifecycle helpers of `layers/artifact/roscoe/models.py`.

**Did you optimize anything? What changed before vs after?**
Yes, multiple rounds, all traceable in git:
- **FAISS ANN pre-filter** replaced O(N²) Cartesian NLI — on research_team this cut inter-agent NLI from 79,003 pairs to 2,244 (**97.2% reduction**).
- `9eac092` reduced NLI batch size + added `max_length` cap (fix OOM).
- `7f4caed` added per-iteration VRAM cleanup + embedding unload before NLI.
- `fb392e4` set `PYTORCH_CUDA_ALLOC_CONF` + adaptive batch sizing for constrained GPUs.
- `616c96b` switched GPT-2 to left-truncation.
Optimizations are qualitative ("prevent OOM"); numeric before/after timings are not recorded apart from the FAISS pair-count reduction.

---

### 5. Observability

**How do you know your system is healthy?**
No health endpoint (it's a batch CLI). Health is observed via exit code, `[OK]`/`[WARN]`/`[ERROR]` prints per layer, and the `RUN COMPLETE` summary at the end of `run_evaluation.py`.

**What metrics do you collect (latency, errors, throughput)?**
Three families: (1) **runtime** resource metrics via `core/resource_monitor.py` (CPU%, RSS MB sampled at 500 ms, optional NVML GPU); (2) **trace-derived performance** (latency, throughput, resource utilization, cost, scalability under `layers/performance/metrics/`); (3) **quality** metrics (agent-layer loop/UPR/network-influence/plan-adherence/coalition; tool-layer; artifact-layer ROSCOE + ReCEval reasoning scores).

**How do you debug a failure?**
Re-run `run_example.py --verbose` for message history + stack traces, or isolate a single `--artifact-step` to find the failing stage. The trace JSON is the primary debugging artifact — every span carries input/output, parent IDs, timing, and status. **Gap:** diagnostics use `print()`, not the Python `logging` module — no log levels or log files.

**Do you have logs that help trace a request?**
Yes — OpenTelemetry spans written to `traces/<example>_trace_<ts>.json`, session-grouped with parent/child relationships, plus a `cross_link_index` (span_id → interaction) so layered outputs tie back to the originating span. This trace-centric design is the core of the project.

---

### 6. Deployment & DevOps

**How do you deploy your system? (Docker / Compose / K8s)**
There is no deployment automation — no Dockerfile, compose, K8s, or CI/CD. Intended workflow is local: clone, `pip install`, set API keys, run.

**Can your system run with one command?**
Per phase, yes: `python run_example.py --example research_team --query "..."`, `python run_evaluation.py --layer all -t traces/<file>.json`, `streamlit run dashboard.py`. There is no single command that chains all three.

**How do you manage configuration across environments?**
No dev/stage/prod separation. Config is three-tiered: environment-variable API keys (`core/llm.py`), hard-coded defaults with env overrides (`layers/config.py`), and CLI flags. **Flag:** `howtorun.txt` and `.env` currently contain real-looking API keys in plaintext — these should be rotated and removed before the repo is ever made public.

**If deployment fails, how do you rollback?**
Not applicable in a service sense. Outputs are JSON under `evaluation_output/<run_id>/`, so "rollback" = delete that run dir and re-run, or pick a prior run in the dashboard. No migrations, no versioned schemas beyond a `service_version` string.

---

### 7. Security

**How do you authenticate users?**
There is no authentication — it's a local single-user tool with no user accounts or login.

**How do you authorize access (who can do what)?**
No authorization layer; whoever runs the CLI has full access to all functions and files.

**How do you prevent invalid or malicious input?**
CLI inputs are constrained by argparse `choices=` and existence checks. Evaluated *code* is scanned by a security regex bank (`_SECURITY_PATTERNS` in `code_eval/base.py` flags `eval`, `exec`, `os.system`, `pickle.loads`, SQL-concat, `innerHTML`, etc.), and generated tests run in a timeout-bounded subprocess. There is **no** prompt-injection / adversarial-input filter on agent traces.

**Where are your secrets stored, and how are they protected?**
The correct pattern is used in code — API keys are read from environment variables by name only, never hard-coded in `core/llm.py`. **However**, real keys are currently committed in `howtorun.txt` and `.env`; these must be rotated and the files git-ignored. This is a known, acknowledged risk while the repo is private.

---

### 8. API Design

**Do you have documented APIs (Swagger/OpenAPI)?**
No HTTP/REST API, so no OpenAPI spec. The equivalent public contract is the **Registry / Adapter Interface** documented in README ("Registry Contract"): every example exposes `build_agents_registry()`, `build_tools_registry()`, `build_communication_graph()` with fully specified return shapes. Internal layers share a uniform `run_<layer>_layer(trace_file, *, output_dir, run_id, metrics=...)` signature.

**Are your APIs consistent in structure and error handling?**
The layer functions are structurally consistent (same kwargs, same output-layout helper, unified `SpanRecord`/`TraceSession` dataclasses). Error handling is **inconsistent** — a mix of `parser.error()`, `ValueError`, silent `except: pass`, and `print("[WARN]")` with no unified error type or error-code scheme.

**How would you handle API changes (versioning)?**
No formal versioning. There's a `service_version="1.0.0"` in the OTel resource, the dashboard shows `v1.0.0`, but the README header says `2.0.0` — an inconsistency to fix. The registry contract is documented prose, not a JSON Schema; if field shapes change, downstream layers degrade silently rather than raising. A real maturity gap.

---

### 9. Data & Persistence

**How is your data structured? Why this design?**
File-based JSON pipeline. Raw OTel spans → session-grouped trace JSON → `artifact_layer_traces.json` → `fact_table.json` (agent/tool/system facts) → per-metric JSON outputs. Each MAS example also has a small SQLite DB (`examples/research_team/research.db`) for its own tool state. JSON-on-disk was chosen for transparency, diffability, and easy re-runs — no DB server to operate.

**How do you ensure data consistency and correctness?**
Consistency is by construction: each layer is a pure function over the previous layer's JSON, keyed by `run_id`, with no shared mutable state. The `cross_link_index` ties facts back to source spans. Correctness of the *scores* is checked manually against fixtures (no automated numeric regression tests yet).

**What happens if a transaction fails midway?**
There are no multi-step DB transactions. If a layer fails mid-run, partial JSON may remain on disk; the fix is to re-run that step (steps are independently re-runnable). The SQLite usage within examples is simple read/write, not multi-statement transactional logic.

---

### 10. Scalability & Reliability

**Can your system scale? How? (horizontal / vertical)**
Vertical scaling is real and implemented: NLI batch size adapts to free VRAM and FAISS pre-filter avoids O(N²). Horizontal scaling of MASEF itself is undefined (no service/queue) — you'd just run more CLI invocations on more machines. Notably, the framework *includes* a `scalability` metric (OLS regression of duration vs agent count) but it currently has only 1 run to compare, so its own scalability analysis is not yet populated.

**Is your system stateless where needed?**
Yes — each layer is stateless, reading/writing JSON files keyed by `run_id` with no in-memory cross-layer state and no shared broker.

**What happens under high load or partial failure?**
Graceful degradation, no orchestration: LLM rate-limit retries with backoff, optional-dependency fallbacks (psutil/pynvml, FAISS→numpy), and per-step isolation so a failed step can be re-run alone. Missing: circuit breaker, backpressure, dead-letter handling.

**Do you implement retries, timeouts, or fallback mechanisms?**
Yes — `max_retries=3` + `request_timeout=120s` in `core/llm.py`; per-chunk polish retries (backoff, 4 s between chunks for 15-RPM free tiers); code-eval subprocess timeouts; FAISS→numpy and psutil/tiktoken graceful fallbacks; LLM-polish length-mismatch fallback to raw claims.

---

### 11. Engineering Understanding

**Can you explain how each part works internally?**
Yes. Each layer is a `parser → metrics → printer` triple with documented contracts. The artifact layer (most complex) runs: parse → LLM fact extraction → ROSCOE Tier-1 (deterministic) → Tier-2 (NLI: consistency/compliance/feasibility/coherence) → Tier-3 ReCEval (PVI + InfoGain). All formulas are written up in `docs/`.

**Did you use any code you don't fully understand?**
We adapted established research components — **ROSCOE** (Meta) and **ReCEval** — plus heavy third-party ML libraries (sentence-transformers, transformers, torch, faiss, networkx) and downloaded model weights (DeBERTa-v3-large, T5-large ×2, GPT-2-XL, BAAI/bge-large-en-v1.5). We understand how we wire and call them, and `docs/roscoe_deep_dive.md` documents the math we adapted; the internal training of those pretrained checkpoints is outside our control (standard for any project using pretrained models).

**If something breaks, can you debug it yourself?**
Yes — via `--verbose`, per-step re-runs, the trace JSON, and `[OK]/[WARN]/[ERROR]/[VRAM]` print diagnostics. Adding a real `logging` config would make this stronger.

---

### 12. Reproducibility & Documentation

**Does your README include clear setup and run steps?**
Yes — a 1130-line README (architecture, project tree, registry contract, "Adding a New MAS Example", FAQ), plus a 192-line `howtorun.txt` copy-paste runbook, plus 19 metric design docs under `docs/`. Well above the bar for a graduation project.

**Can someone run your system without asking you questions?**
Largely yes: `pip install -r requirements.txt` + an API key + the documented commands. Caveats: dependency pinning is loose (only 3 packages have version constraints), so a fresh install months later may break; ReCEval needs a T4-class GPU and isn't auto-detected.

**Did you document architecture and APIs?**
Architecture yes (README + docs). "APIs" = the registry contract, documented in prose and by example in `examples/*/registry.py`. There is no auto-generated reference (no Sphinx/docstring docs).

---

### 13. Team Contribution

**What did each team member contribute?** (195 commits total)

| Member | Commits | Main contributions |
|---|---|---|
| **Marwan Osama** (`marwantosolve`) | ~154 | Main integrator/maintainer — `core/llm.py`, `resource_monitor.py`, `dashboard.py`, ReCEval bridge, FAISS pre-filtering, ROSCOE upgrade, fact-table extraction, most docs |
| **Ahmed Abdelaziz** | ~61 | Tool Layer (Layer 3), agent metrics (coalition/network-influence/knowledge-fidelity/td-credit), Performance Layer, recent VRAM/OOM/NLI-batch fixes, several metric docs |
| **Ammar Morad** (`ammarmorad24`) | ~37 | Initial OTel MAS prototype (first commit), ROSCOE port from Meta, MMLU dataset + annotated traces, format-compliance, ReCEval V2 (PVI/entail/contradict) |
| **Abdelrahman Ahmed Farouk** | ~25 | plan_adherence, loop_detection, information-diversity, UPR metrics + their test-trace fixtures and docs |
| `copilot-swe-agent[bot]` | 3 | GitHub Copilot agentic assistance |

**Does your Git history clearly show individual work?**
Yes — per-commit authorship is clean and feature ownership maps clearly to authors.

**How did you coordinate and review work?**
Branch-per-feature with PR-based review — 20+ "Merge pull request #N" commits (PRs #1–#33), with team members reviewing/merging each other's branches.

---

### 14. User Experience

**Are your user flows clear and logical?**
Yes for the intended audience (researchers/engineers). One verb per stage; argparse `choices=` makes invalid args impossible; each step writes a manifest so the next step finds its inputs automatically; `howtorun.txt` is a literal cookbook.

**Are there any broken or confusing interactions?**
Minor friction: `--receval` silently requires a GPU and a specific stage ordering; multiple conflicting `OPENROUTER_API_KEY` lines in `howtorun.txt` (last wins); a stale `fact_table_old.json` lingers in one output dir; the dashboard has no in-app metric glossary, so users cross-reference `docs/`.

**Does your system solve a real user problem?**
Yes, a real (if niche) one: LangGraph/AutoGen apps ship with no built-in reasoning evaluation. MASEF answers "is my MAS reasoning soundly, communicating efficiently, and worth its cost?" end-to-end. The main adoption friction is writing the per-MAS `registry.py` adapter.

---

### 15. Cost Awareness

**If deployed in cloud, what would it cost to run?**
There's no always-on service, so there's no standing cloud bill. Costs are per-analysis: (a) LLM API tokens for the traced MAS and the fact-polish/tool-opportunity/code-judge LLM calls, and (b) a GPU instance (T4-class) for the ROSCOE/ReCEval models when those metrics are enabled. The sample research_team run used Gemini's free tier ($0.00) while still tracking 56,002 tokens.

**What components are the most expensive?**
The GPU-bound artifact layer (NLI + ReCEval T5/GPT-2-XL) dominates compute cost, and LLM judge/polish calls dominate API cost. `layers/performance/pricing.py` ships a per-1K-token price table (e.g. GPT-4o $0.0025/$0.01, Claude 3.5 Sonnet $0.003/$0.015) and prefers OpenRouter's embedded actual cost when available; per-agent cost is allocated by token share (`docs/cost_analysis_metric.md`).

---

### 16. SLA & Production Metrics

**What is your target availability?**
None defined — MASEF is an offline analysis tool, not a 24/7 service, so an availability SLA doesn't apply.

**What is acceptable latency?**
For the tool itself, runtime is dominated by model loading + LLM calls and is treated as batch (minutes per full run), not interactive. The *latency the tool measures* (of the analyzed MAS) is reported with thresholds via the performance layer and flagged when an agent exceeds μ+2σ (`LATENCY_HOTSPOT_SIGMA` in `layers/config.py`).

**How do you handle downtime or degradation?**
Degradation is handled at the call level (LLM retries/timeouts, VRAM management, optional-dependency fallbacks) and by per-step re-runs. There is no uptime monitoring or alerting because there is nothing continuously running.

---

### 17. Demo Readiness

**Can you demonstrate a live system?**
Yes — a live local demo: run an example to generate a trace, run the evaluation, and open the dashboard. (Not a remote hosted URL.)

**Full user flow?**
Yes — trace → evaluate (all four layers) → dashboard, end-to-end on `call_center` / `research_team`.

**Load testing results?**
Only the per-trace performance metrics (latency/throughput/cost of the analyzed MAS). No service-level load test, since MASEF isn't a service.

**Monitoring / logs?**
Yes — show the OpenTelemetry trace JSON, the resource-monitor summary, and the dashboard's performance/hallucination panels.

**Can you simulate a failure and explain it?**
Yes — e.g. remove the API key (caught `ValueError`), feed a missing trace file (argparse error), or trigger a rate-limit to show the retry/backoff path. We can explain each.

---

### Final Question — If your system fails in production

- **Detect:** Non-zero exit code + `[ERROR]` prints; the run summary won't reach `RUN COMPLETE`; missing/partial files under `evaluation_output/<run_id>/`.
- **Debug:** Re-run with `--verbose`, isolate the failing `--artifact-step`, and inspect the trace JSON span where input/output diverged.
- **Fix:** Re-run the single failed step (steps are idempotent and independent), adjust config/flags (batch size, model, `--no-llm-polish`), and re-evaluate. The lack of automated tests means fixes are verified manually today — the planned improvement is a test suite.

---

## Part 2 — AI Component, Production-Grade Checklist

> MASEF has **two distinct AI surfaces**: the **evaluated MAS LLMs** (agent models that produce the traces) and the **evaluation models** (the NLI / embedding / GPT-2 / T5 / LLM-as-judge stack that scores those traces). Answers distinguish them where it matters.

### 0. AI Usage Justification

**Why are you using AI here?**
The properties MASEF measures — whether an agent's claims are consistent with its evidence, whether two agents contradict, whether a reasoning step adds information, whether code "works correctly" — are semantic judgements over open-ended natural language. These cannot be expressed as rules.

**What does AI enable that a rule-based system cannot?**
Entailment/contradiction detection (NLI), semantic alignment (embeddings), information-gain estimation (PVI/GPT-2), and code-quality judgement (LLM-as-judge). A rule system can't tell whether a paragraph is a genuine inference or a "knowledge dump."

**What happens if you remove the AI component?**
The deterministic metrics survive (format compliance, tool-success regex, latency/cost/throughput math, UPR substring matching), but the entire artifact-quality story — Consistency, Compliance, Feasibility, Inter-Agent Coherence, Cognitive Depth, Code Eval — disappears or degrades to lexical heuristics.

---

### 1. Model Understanding

**What model(s) are you using?**
- *Evaluated MAS LLMs* (`core/llm.py`): Gemini (2.0-flash / 2.5-pro), OpenRouter (gpt-oss-120b/20b, GPT-4o, Claude 3/3.5), Groq (llama-3.3-70b), Cerebras (qwen-3-235b), NVIDIA NIM (glm). Default `temperature=0.0`, `max_tokens=4000`.
- *Evaluation models* (`layers/artifact/roscoe/models.py`): embeddings `BAAI/bge-large-en-v1.5` (1024-d, FP16); NLI `cross-encoder/nli-deberta-v3-large`; ReCEval PVI = two fine-tuned T5-large; InfoGain = `gpt2-xl`; LLM-as-judge for code eval.

**How does it work at a high level?**
NLI returns P(contradict|entail) for premise/hypothesis pairs; embeddings give cosine similarity for alignment; PVI = log P(y|x) − log P(y|∅) over T5 logits; InfoGain compares GPT-2 log-probs of a hypothesis with vs without a new step.

**What are its limitations and failure modes?**
DeBERTa NLI OOMs on T4 without batch governance (handled by adaptive batching + FAISS pre-filter); entailment-based Graph Coherence falsely fails valid information lists (so it's dropped from the weighted score under `--receval`); GPT-2-XL has a hard 1024-token limit (handled by left-truncation); LLM polish can return wrong-length arrays (handled by fallback to raw claims). These are documented in `docs/roscoe_deep_dive.md`.

---

### 2. Data & Inputs

**What inputs does your model take?**
OTel trace JSON → `artifact_layer_traces.json` → `fact_table.json` (agent/tool/system facts). NLI takes premise/hypothesis pairs; PVI takes premise/conclusion fact pairs; InfoGain takes prefix-of-steps + new step + hypothesis.

**How do you validate and clean inputs?**
`trace_claims.py`: min/max claim length (20–500 chars, oversize split on `;`), code blocks replaced with truncated `[CODE: …]` placeholders, boilerplate filter (cosine > 0.85 vs system prompts), embedding dedup (cosine > 0.95). Hard truncation caps everywhere — NLI `max_length=256`, T5 `max_input=512`, GPT-2 `max_length=1024` with left-truncation.

**What happens with noisy / adversarial / unexpected input?**
There is **no** adversarial/prompt-injection filter. The system trusts the trace; the only defenses are the boilerplate filter and the LLM-polish length-mismatch fallback. This is a known gap.

---

### 3. Evaluation & Metrics

**How do you measure model performance?**
The metrics *are* the evaluation product. ROSCOE: Consistency = mean alignment − mean max contradiction; Compliance/Feasibility = 1 − contradiction(system, agent/tool); Inter-Agent Coherence = 1 − contradictions/cross-pairs; Graph Coherence = λ₂ of the reasoning-graph Laplacian. ReCEval: PVI mean/min, Cognitive Depth = σ(PVI), InfoGain, knowledge-dump count. Code-eval: LLM judge on syntax/logic/quality/correctness (weighted) + optional unittest pass-rate.

**Accuracy? F1? BLEU? Human evaluation?**
Not classification, so no single accuracy/F1/BLEU. Each metric is a continuous score. The only benchmark-style dataset present is MMLU (`traces/annotated_mmlu_traces`, `evaluation_output/AutoGen-MMLU`).

**What is your baseline? What is "good enough"?**
Thresholds are codified in `mas._flag`: ≥0.85 excellent, ≥0.70 good, ≥0.50 moderate, ≥0.30 warning, <0.30 critical. Concrete results: AutoGen-MMLU combined 0.481 (2 knowledge dumps); research_team combined 0.635 (0 knowledge dumps). There is no automated numeric regression suite — a known gap.

---

### 4. Testing AI Behavior

**How do you test the AI component?**
Manually, with hand-crafted trace fixtures and committed output snapshots. There is no automated AI-behavior test harness.

**Do you test edge cases / adversarial inputs / hallucinations?**
Edge cases are *handled* in code (empty fact chains → neutral scores, single-fact agents short-circuit, empty hypothesis → zeroed result), but not *tested* automatically. Hallucination is detected indirectly via the knowledge-dump heuristic and the `hallucination.json` output, not a red-team suite. No adversarial test set.

**Is output deterministic or variable, and how do you handle that?**
MAS LLMs default to `temperature=0.0` and evaluation runs use `torch.no_grad()` + FP16, so output is reproducible per machine; FP16/GPU non-determinism can shift scores at ~the 4th decimal.

---

### 5. Reliability & Failure Handling

**What happens when the AI gives wrong output / times out / fails completely?**
Wrong output is surfaced (low scores, flags, knowledge-dump entries) but not auto-corrected — MASEF is post-hoc evaluation, off the critical path. Timeouts/failures: `max_retries=3` + `120s` timeout (`core/llm.py`); polish retries with backoff classifying transient errors (429/rate/queue/504/timeout); code-eval subprocess timeout captured into a structured result; top-level ROSCOE try/except returns partial results.

**Do you have fallback logic / retries / human-in-the-loop?**
Retries and fallbacks yes (above, plus FAISS→numpy and raw-claims fallback). No human-in-the-loop and no circuit breaker beyond per-chunk fallback.

---

### 6. Safety & Governance

**Do you detect PII / harmful content?**
No. There is no PII detection, harmful-content classifier, or output safety filter anywhere in `layers/` or `core/`.

**Do you filter inputs / outputs?**
The only safety-adjacent feature is the code-eval security regex bank (`eval`, `exec`, `os.system`, `pickle.loads`, SQL-concat…), which scans *evaluated code*, not user input. API keys are read from env vars (correct), but PII/secrets can flow freely through traces into prompts and onto disk in plaintext. A real gap if pointed at production data.

---

### 7. Prompt / Model Design (for LLMs)

**What prompt design did you use? Why?**
Three named evaluation prompts: `polish_prompt.txt` (strict 1:1 array contract for compound→atomic claim splitting), `tool_opp_prompt.txt` (strict yes/no JSON for missed-tool detection), and the code-eval `JUDGE_PROMPT` + `TEST_GENERATOR_PROMPT` (4-axis 0–10 rubric, JSON-only). MAS prompts (`examples/*/agents.py`) use `HumanMessage` for Gemini compatibility and declare strict JSON return contracts.

**How do you ensure consistency / correctness?**
Structurally — length-checked JSON arrays, regex-extracted braces, defensive `json.loads`, and `temperature=0.0`. Mismatches fall back to safe defaults.

**Did you try different prompts? Compare results?**
Prompts were iterated during development, but there is no prompt registry, prompt-version pinning, or A/B benchmark recorded in the repo.

---

### 8. System Integration

**Where does AI sit in your architecture?**
Synchronous, blocking, batch. `run_evaluation.py` walks layers sequentially: parse → facts (LLM polish) → format → tool_opp (LLM) → ROSCOE (NLI/embeddings) → ReCEval (T5 + GPT-2-XL) → code_eval (LLM judge + subprocess).

**Is AI blocking user requests, or handled asynchronously?**
Blocking, within a single process — there is no async job queue. This is acceptable because MASEF is an offline batch tool, not a request/response service.

---

### 9. Performance & Cost

**What is the response time of the model?**
Evaluation is minutes-scale and memory-bound, not latency-optimized. FAISS cuts inter-agent NLI by ~97%; embeddings/NLI run FP16 on CUDA with VRAM-adaptive batch sizes.

**What is the cost per request (tokens/API)?**
Tracked precisely: `pricing.py` per-1K-token table + OpenRouter embedded cost, allocated per agent by token share. The sample run logged 56,002 tokens at $0.00 (Gemini free tier).

**Can your system scale with AI usage?**
Vertically (VRAM-adaptive). Horizontally it would need a job queue + worker pool, which is not built. ReCEval is GPU-only (~6.7 GB VRAM per phase).

---

### 10. Monitoring AI in Production

**How do you detect model degradation / bad outputs?**
Post-hoc via the metric scores, flags, knowledge-dump detection, format-compliance violations, and the hallucination output. No live drift monitor or alerting.

**Do you log prompts / responses?**
Yes — every LLM call's prompt, response, and thinking text live inside the OpenTelemetry spans saved to `traces/*.json`.

**Can you trace a bad decision?**
Yes — to span granularity, and you can replay/rescore it. ROSCOE also emits **progressive scores** (score after fact 1, 1–2, …, 1–N) pinpointing exactly where reasoning broke.

---

### 11. Explainability (Minimum Level)

**Can you explain why the model gave this output?**
Yes — per-agent sub-scores (consistency / compliance / feasibility / cognitive depth) + quality flags, all in `roscoe.json`.

**Can you show confidence / reasoning / supporting evidence?**
Knowledge-dump entries carry a human-readable `explanation` ("High info content PVI=0.844 but low logical connection entailment=0.000") and the offending fact text. Inter-agent contradictions surface as an `agent_pair_matrix`. Tool-opportunity output cites the closest tool, similarity score, and a one-line justification. Code-judge output includes sub-scores, `has_errors`, and free-text feedback. NLI/PVI confidence is the raw probability (no calibrated CI).

---

### 12. Improvement Strategy

**How will your model improve over time / handle drift?**
Improvement is currently artisanal and version-controlled (recent commits: NLI batch caps, VRAM cleanup, GPT-2 left-truncation). Pricing is runtime-overridable; model checkpoints are pin-able via config. There is **no** automated drift detection, fine-tuning loop, or retraining pipeline.

**Do you collect user feedback / corrections?**
No feedback channel writes back into prompts or models today. The dashboard + JSON reports are read-only outputs. A feedback loop is a clear future improvement.

---

### 13. Ethical & Responsible AI

**Does your system introduce bias?**
It inherits (unmeasured) bias from pretrained NLI/embedding models — we do not currently run a bias evaluation. The deliberate removal of Graph Coherence from the weighted score under `--receval` (because entailment can't distinguish genuine reasoning from knowledge dumps) is the closest fairness-of-judgement intervention.

**Does it misuse user data?**
No intentional misuse, but there is no PII redaction and traces are written to disk in plaintext — so production traces with user data would be exposed. API keys are read by name only.

**How do you ensure fairness / privacy?**
Limited today — this is an acknowledged gap. Privacy mitigation would require PII redaction before traces are persisted.

**When your AI gives a wrong/harmful answer — detect, prevent, improve?**
*Detect:* low consistency/compliance/cognitive-depth scores, knowledge-dump and format-compliance flags, code-judge `has_errors`, hallucination output. *Prevent reaching the user:* MASEF sits **off the critical path** (post-hoc evaluation), so it reports rather than gates — it does not currently block a bad MAS output from reaching an end user. *Improve afterward:* human-driven, via the dashboard and JSON reports feeding back into prompt/threshold tuning.

---

## Summary — Honest Maturity Snapshot

**Strengths**
- Complete, working end-to-end pipeline demonstrated on multiple examples.
- Genuinely sophisticated AI evaluation (adapted ROSCOE + ReCEval, NLI/PVI/InfoGain).
- Excellent observability *by design* — the whole product is trace-centric.
- Strong documentation (1130-line README, 19 metric docs, runbook).
- Real, version-controlled performance optimization (FAISS, VRAM management).
- Clear, PR-reviewed team contribution across 4 members.

**Top gaps to address before "production-grade"**
1. **Zero automated tests** — add a `pytest` suite (unit for metric math, integration for the pipeline, fixtures already exist).
2. **Secrets in `howtorun.txt` / `.env`** — rotate keys, git-ignore, use env vars only.
3. **No CI/CD or containerization** — add a Dockerfile + GitHub Actions running the test suite.
4. **`print()`-based diagnostics** — adopt the `logging` module with levels.
5. **Loose dependency pinning** — pin versions for reproducibility.
6. **No PII/safety filtering** — add redaction if traces may contain user data.
7. **Version inconsistency** — reconcile README v2.0.0 vs runtime v1.0.0.
8. **Inert scalability metric** — populate with multi-run data.
