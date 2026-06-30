# Artifact Layer — Complete Metric Reference

> **Scope:** Reference-free reasoning quality evaluation. This framework evaluates
> how *sound* the reasoning process is — not whether the final answer is factually
> correct. There are no gold labels in telemetry by design (like ROSCOE/ReCEval).

Every score-producing metric in `layers/artifact/`, grouped by module.

---

## Reasoning Scores (NLI-based) — `reasoning_eval/fact_scorer.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `faithfulness` | Agent claims grounded in tool/context facts | Embeds agent + context sentences with **bge-large-en-v1.5**, computes per-hypothesis max cosine similarity against all context embeddings, averages. Range [0,1]. |
| `repetition_step` | Non-redundancy across reasoning steps | For each step embedding, max cosine similarity to all prior steps; score = 1 − mean(max_prior_sim). Range [0,1]. |
| `informativeness_step` | Bidirectional semantic coverage (agent ↔ context) | Averages mean max-cosine-sim agent→context and context→agent (bge-large-en-v1.5). Range [0,1]. |
| `informativeness_chain` | Whole-chain semantic overlap | Joins each chain into one string, embeds, computes 0.5×(1+cos). Range [0,1]. |
| `discourse_representation` | Non-contradiction of agent claims against context | Runs all context × hypothesis pairs through **cross-encoder/nli-deberta-v3-large** NLI, takes max contradiction probability per hypothesis, returns mean(1 − max_contradiction). Range [0,1]. |
| `coherence_step_vs_step` | Internal non-contradiction between reasoning steps | Runs all hypothesis × hypothesis NLI pairs (nli-deberta-v3-large), max off-diagonal contradiction per step, returns mean(1 − max_contradiction). Range [0,1]. |

**Groups:** `semantic` = {faithfulness, repetition_step, informativeness_step, informativeness_chain}, `inference` = {discourse_representation, coherence_step_vs_step}.

---

## MAS Scores (Multi-Agent Scoring) — `reasoning_eval/mas_scorer.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `mas_combined_score` | Overall multi-agent reasoning quality | Weighted sum: intra_weight × mean(per_agent_weighted) + w5 × inter_agent_coherence + w6 × global_reasoning. Default weights: w1=0.25 consistency, w2=0.25 compliance, w3=0.15 feasibility, w4=0.10 graph_coherence, w5=0.15 inter-agent, w6=0.10 global. Cognitive mode shifts w4→0.20. Range [0,1]. |
| `mas_reasoning_quality_score` | Reasoning Quality Score (RQS) — primary reasoning-centric metric | Weighted sum of normalized PVI, InfoGain, conclusion groundedness, and consistency. Formula: w_pvi × sigmoid(pvi_mean) + w_infogain × sigmoid(infogain_mean) + w_groundedness × conclusion_groundedness + w_consistency × consistency. Empirical default weights: pvi=0.35, infogain=0.25, groundedness=0.25, consistency=0.15. Missing components are dropped and remaining weights renormalized. Emits `mas_reasoning_quality_components` (per-key mean of normalized components) alongside the scalar. Range [0,1]. |
| `mas_weighted_avg` | Mean intra-agent weighted score | Arithmetic mean of each agent's (w1×consistency + w2×compliance + w3×feasibility + w4×graph_coherence). Range [0,1]. |
| `mas_consistency` | Agent alignment to grounding context | Multiplicative gate: alignment (bge-large-en-v1.5 cosine sim) × (1 − FAISS-prefiltered NLI contradiction rate). Both components in [0,1]. Range [0,1]. |
| `mas_compliance` | Non-contradiction against system prompt directives | FAISS-filtered NLI contradiction (nli-deberta-v3-large) between system-prompt facts and agent facts; 1 − mean(max_contradiction). Range [0,1]. |
| `mas_feasibility` | Tool outputs consistent with system constraints | Same FAISS+NLI pipeline as compliance but between system facts (premises) and tool facts (hypotheses). Only computed for tool-calling agents; averaged over tool agents only. Range [0,1]. |
| `mas_entailment_graph_score` | Mean per-agent entailment-DAG longest-path score (NLI-based) | Arithmetic mean of per-agent `reasoning_graph_score` values. Formerly `mas_graph_coherence` (deprecated alias still emitted). Range [0,1]. |
| `mas_conclusion_groundedness` | Mean per-agent conclusion groundedness | Arithmetic mean of per-agent `conclusion_groundedness`. Range [0,1]. |
| `mas_inter_agent_coherence` | Cross-agent contradiction rate | Embeds all agent facts (bge-large-en-v1.5), FAISS ANN (tau=0.70) finds cross-agent similar pairs, NLI contradiction (nli-deberta-v3-large) on those pairs. Score = 1 − (contradictions / pairs_checked), threshold prob > 0.5. Range [0,1]. |
| `mas_entailment_global_score` | Entailment-DAG longest-path score (NLI-based) across all agents | Calls `reasoning_graph_score` on all agent facts concatenated. Formerly `mas_global_reasoning` (deprecated alias still emitted). Range [0,1]. |
| `mas_loop_detection` | Absence of repetitive reasoning across agents | Same as `repetition_step` (bge-large-en-v1.5 per-step max cosine to prior steps), renamed in MAS context. Range [0,1]. |
| `mas_tool_success_rate` | Fraction of tool calls that succeeded | Passed through from trace_metrics `tool_success_rate`. Range [0,1]. |
| `mas_claim_diversity` | Diversity of agent claims | Passed through from trace_metrics `claim_diversity`. Range [0,1]. |
| `mas_information_flow` | How much each agent builds on prior agents | Passed through from trace_metrics `information_flow`. Range [0,1]. |
| `mas_cognitive_depth` | Mean cognitive reasoning depth | Mean of per-agent sigmoid(pvi_mean). Range [0,1]. |
| `mas_pvi_mean` | Mean per-agent full-chain PVI | Arithmetic mean of each agent's full_pvi.pvi_mean. Range unbounded (typically ≈[-2, +2]). |
| `mas_global_pvi` | Pipeline-wide PVI | Calls `compute_global_pipeline_pvi` on all agent facts in pipeline order. Range unbounded. |
| `mas_infogain_mean` | Mean per-agent information gain | Arithmetic mean of each agent's infogain_mean. Range unbounded. |

---

## Cognitive Metrics — `reasoning_eval/cognitive.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `domain_pvi` | How much prior domain facts inform subsequent domain facts | Two fine-tuned **T5 seq2seq** models (PVI "inp" and "noinp"). PVI(step_i) = log P(fact_i \| facts[0:i]) [inp-model] − log P(fact_i \| "None") [noinp-model], averaged over target tokens. Premise formatted as `"Generate entailed sentence: <premises> ->"`. Range unbounded (positive = informative). |
| `meta_pvi` | Same as domain_pvi but on meta-reasoning facts only | Identical T5 PVI computation on meta-fact subset (classified by regex for planning/deciding patterns). Range unbounded. |
| `full_pvi` | PVI across full agent fact chain (domain + meta) | Identical T5 PVI computation on all facts chronologically. Range unbounded. |
| `global_pipeline_pvi` | Cross-agent reasoning continuity across MAS | Same T5 PVI chain on all agent facts concatenated in pipeline order. Range unbounded. |
| `infogain` | How much each step increases model confidence in the hypothesis | Uses **GPT-2-XL**. InfoGain(step_i) = mean log P(hypothesis \| steps[0:i+1] + "Therefore," + hypothesis) − mean log P(hypothesis \| steps[0:i] + "Therefore," + hypothesis), over hypothesis tokens. Left-truncation to 1024 tokens. Range unbounded (positive = step helps). |
| `cognitive_depth` | Overall reasoning depth (information-theoretic) | sigmoid(pvi_mean, k=1.0) = 1/(1+exp(−pvi_mean)). Maps unbounded PVI to [0,1]. |
| `knowledge_dumps` | Facts with high information content but poor logical connection | Flags facts where PVI > 0.3 AND agent's entailment/consistency score < 0.35. Returns count + list. Range integer ≥ 0. |

---

## Trace Metrics (Tier-1, Trace-Direct) — `reasoning_eval/trace_metrics.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `tool_success_rate` | Fraction of non-failing tool calls | Regex pattern matching on tool output for failure indicators (mock, error, exception, traceback, failed, timeout, not found, 404, 500, invalid). Score = succeeded/total. Range [0,1]. |
| `claim_diversity` | Semantic diversity of claims within each agent | Embeds per-agent claims (bge-large-en-v1.5), mean pairwise cosine similarity (off-diagonal), returns 1 − mean_sim, averaged across agents. Range [0,1]. |
| `echo_chamber_score` | Absence of cross-agent output copying | For each agent pair, embeds outputs (bge-large-en-v1.5), mean cosine of full N×M matrix; score = 1 − mean(all pairwise sims). Range [0,1]. |
| `information_flow` | How much each agent builds on prior agents' work | For each non-first agent, max cosine similarity of each embedding against all prior agents' embeddings (bge-large-en-v1.5), averaged per agent, then globally. Range [0,1]. |
| `thinking_output_ratio` | Depth of deliberation before output | Ratio of thinking_text char length to output_text char length, capped at 5.0, divided by 5.0. Mean across agents. Range [0,1]. |
| `tool_opportunity` | Absence of missed tool call opportunities | Embeds thinking text + tool descriptions (bge-large-en-v1.5). Thinking steps not followed by a tool call: max cosine to any tool. Steps > threshold 0.35 are flagged. Score = 1 − (flagged/total_thinking_steps). Optional LLM refinement confirms via JSON judgment. Range [0,1]. |

---

## Format Compliance — `reasoning_eval/format_compliance.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `overall_compliance_rate` | Fraction of constrained outputs that comply with format directives | Regex-mines system prompts for format directives (JSON schema + "ONLY", JSON examples, controlled vocabulary, XML tags, markdown, negative constraints). Validates each output (JSON parsing + key/type checks, vocabulary match, XML parsing, bullet detection, forbidden content). Any critical-severity violation = non-compliant. Score = compliant/total_constrained. Range [0,1]. |
| `per_agent_compliance` | Per-agent format compliance rate | Same detection and validation as above, computed per agent. Range [0,1]. |

---

## Graph Metrics — `reasoning_eval/reasoning_graph.py` + `graph_coherence.py`

| Metric | What It Measures | How / Method |
|---|---|---|
| `reasoning_graph_score` | Quality of the entailment chain through reasoning steps | Embeds facts (bge-large-en-v1.5), FAISS pre-filter (tau=0.60) for similar pairs, directional NLI entailment (nli-deberta-v3-large, threshold=0.5) builds a directed graph. Longest DAG path via NetworkX (breaking cycles). Score = longest_path/n − 0.3×circular_penalty. Range [0,1]. |
| `graph_coherence_score` | Structural connectivity of the fact similarity graph | Builds weighted undirected adjacency matrix from bge-large-en-v1.5 cosine sims (tau=0.70). Computes graph Laplacian L=D−A, extracts Fiedler value (λ₂ via eigvalsh). Maps to [0,1] via scaled sigmoid: 2/(1+exp(−2×λ₂)) − 1. **Note: currently unused — no caller in the pipeline.** |

---

## Code Evaluation — `code_eval/base.py`

### LLM-as-Judge (mode: `judge`)

| Metric | What It Measures | How / Method |
|---|---|---|
| `judge.syntax_score` | Syntactic validity | LLM (default: google/diffusiongemma via OpenRouter) scores code 0-10 via structured prompt. Range [0,10]. |
| `judge.logic_score` | Logic correctness | Same LLM judge, logic dimension. Range [0,10]. |
| `judge.quality_score` | Style and readability | Same LLM judge, quality dimension. Range [0,10]. |
| `judge.correctness_score` | Functional correctness | Same LLM judge, correctness dimension. Range [0,10]. |
| `judge.overall_score` | Weighted judge total | 0.2×syntax + 0.3×logic + 0.2×quality + 0.3×correctness. Range [0,10]. |

### Generated Tests (mode: `tests`)

| Metric | What It Measures | How / Method |
|---|---|---|
| `test.overall_score` | Whether generated tests pass on the code | LLM generates unittest code (Python only), writes to temp file, executes via subprocess with timeout, parses unittest output. Score = (passed/generated) × 10. Range [0,10]. |

### Benchmarks (mode: `benchmarks`)

| Metric | What It Measures | How / Method |
|---|---|---|
| `benchmark.cyclomatic_complexity` | Code branching complexity | Regex counts decision-point keywords (if, elif, for, while, and, or, except, ternary, case, &&, \|\|) + 1 base. Range [1, ∞). |
| `benchmark.lines_of_code` | Non-empty non-comment line count | Counts lines that are non-empty and don't start with '#'. Range [0, ∞). |
| `benchmark.max_nesting_depth` | Maximum indentation depth | Leading whitespace / 4 per line, returns max. Range [0, ∞). |
| `benchmark.codebleu_score` | CodeBLEU similarity to reference | **Reserved field — never populated (always None).** Range [0,1] when provided. |

### Summary Scores

| Metric | What It Measures | How / Method |
|---|---|---|
| `code.overall_judge_score` | Mean judge score across all code blocks | Arithmetic mean of judge.overall_score. Range [0,10]. |
| `code.overall_test_score` | Mean test score across all code blocks | Arithmetic mean of test.overall_score. Range [0,10]. |

---

## Totals

| Category | Count |
|---|---|
| Reasoning (NLI-based) | 6 |
| MAS | 18 |
| Cognitive | 7 |
| Trace (Tier-1) | 6 |
| Format Compliance | 2 |
| Graph | 2 |
| Code Eval | 10 |
| **Total** | **51** |

*Note: Per-agent MAS breakdowns (per_agent.consistency, .compliance, .feasibility, .graph_coherence, .weighted_score, .cognitive_depth, .reasoning_quality_score, .reasoning_quality_components, .reasoning_quality_weights) are detail-level decompositions, not independent metrics. Deprecated aliases `mas_graph_coherence` and `mas_global_reasoning` are still emitted for backward compatibility.*
