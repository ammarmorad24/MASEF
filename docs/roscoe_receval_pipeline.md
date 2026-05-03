# MASEF Artifact Evaluation: The ROSCOE + ReCEval Pipeline
  
> **Complete technical reference** for the command:
> ```bash
> python run_evaluation.py \
>     --layer artifact --artifact-step roscoe \
>     -f evaluation_output/AutoGen-MMLU/fact_table.json \
>     --mas-roscoe --receval
> ```
  
This document traces every computation from CLI invocation through final score output. All equations are verified against the source code.
  
---
  
## Table of Contents
  
1. [Phase 1: Initialization & Data Loading](#phase-1-initialization--data-loading )
2. [Phase 2: Tier 1 — Trace-Direct Metrics](#phase-2-tier-1--trace-direct-metrics )
3. [Phase 3: Tier 2 — Intra-Agent ROSCOE](#phase-3-tier-2--intra-agent-roscoe )
4. [Phase 4: Tier 2 — Inter-Agent ROSCOE](#phase-4-tier-2--inter-agent-roscoe )
5. [Phase 5: Tier 3 — ReCEval Cognitive Metrics](#phase-5-tier-3--receval-cognitive-metrics )
6. [Phase 6: Aggregation & Output](#phase-6-aggregation--output )
7. [Metric Summary Table](#metric-summary-table )
8. [VRAM Lifecycle Diagram](#vram-lifecycle-diagram )
  
---
  
## Phase 1: Initialization & Data Loading
  
### 1.1 Call Chain
  
```
run_evaluation.py  →  argparse parses --receval flag
  └─ run_artifact_layer()          [layers/artifact/main.py:687]
       └─ run_artifact_metrics()   [layers/artifact/main.py:308]
            └─ RoscoeFactScorer()  [layers/artifact/roscoe/base.py]
                 └─ ModelManager() [layers/artifact/roscoe/models.py]
```
  
`run_evaluation.py` converts the CLI flags into Python parameters:
- `--mas-roscoe` → `mas_roscoe_groups=["mas_weighted"]`
- `--receval` → `receval_enabled=True`
- `--receval-no-infogain` → `receval_infogain=False` (inverted via `not`)
  
### 1.2 Fact Table Structure
  
The `fact_table.json` contains three ordered arrays, each element being an atomic fact:
  
| Array | Source | `step` value | Example |
|-------|--------|-------------|---------|
| `system_facts` | System prompts | `-1` | "The Researcher agent must use web_search for all queries" |
| `tool_facts` | Tool call outputs (ground truth) | `≥ 0` | "web_search returned: 5G uses OFDM modulation" |
| `agent_facts` | Agent reasoning outputs | `≥ 0` | "5G networks use OFDM for sub-carrier allocation" |
  
Facts are **chronologically ordered** by `step`, which preserves the causal order of the multi-agent conversation.
  
### 1.3 Lazy Model Manager
  
`ModelManager` is initialized but **no models are loaded into VRAM yet**. Each model is only loaded at the exact moment it is first needed, via lazy getter methods (`get_sentence_model()`, `get_nli_model()`, etc.). All models use `FP16` precision on CUDA to halve memory consumption.
  
### 1.4 Fact Chain Construction
  
`build_agent_fact_chains()` groups facts into per-agent `AgentFactChain` objects:
  
```python
@dataclass
class AgentFactChain:
    agent_name: str
    agent_facts: List[str]     # all facts from this agent
    tool_facts: List[str]      # ground truth (tools this agent called, or upstream facts)
    system_facts: List[str]    # system prompt constraints for this agent
    domain_facts: List[str]    # subset: factual domain assertions
    meta_facts: List[str]      # subset: planning/reasoning about process
```
  
**Context assignment logic:** If an agent called tools directly (`has_tools=True`), its `tool_facts` are the tool outputs. If not, its context is the **cumulative upstream facts** from all previous agents — this is how ROSCOE measures whether downstream agents build upon upstream reasoning.
  
**Domain/Meta splitting** uses regex patterns ported from ReCEval:
- **Meta-fact**: `"The researcher decided to search for 5G standards"` → matches `^The (agent|researcher|...) (decided|planned|...)`
- **Domain-fact**: `"5G networks use OFDM modulation"` → no match, classified as domain
  
---
  
## Phase 2: Tier 1 — Trace-Direct Metrics
  
Before loading any heavy models, `compute_trace_metrics()` runs fast heuristic metrics on `artifact_layer_traces.json`. These are <img src="https://latex.codecogs.com/gif.latex?O(N)"/> or <img src="https://latex.codecogs.com/gif.latex?O(N^2)"/> with small constants (embedding math only, no NLI).
  
### 2.1 Tool Success Rate
  
Scans each `tool_call` interaction's `output_text` against failure regex patterns (`error`, `timeout`, `404`, `mock`, `invalid`):
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?TSR%20=%20/frac{|/{tools%20/text{%20without%20failure%20patterns}/}|}{|/{all/;tool/;calls/}|}"/></p>  
  
  
### 2.2 Claim Diversity
  
For each agent, embeds all claims using `bge-large-en-v1.5`, computes the mean pairwise cosine dissimilarity:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?Diversity_a%20=%201%20-%20/frac{1}{N_a(N_a%20-%201)}%20/sum_{i%20/neq%20j}%20/cos(/mathbf{e}_i,%20/mathbf{e}_j)"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?N_a"/> is the number of claims from agent <img src="https://latex.codecogs.com/gif.latex?a"/>. A score of 1.0 means all claims are completely different; 0.0 means the agent is repeating itself.
  
### 2.3 Echo Chamber Score (Cross-Agent Similarity)
  
For each pair of agents <img src="https://latex.codecogs.com/gif.latex?(a_1,%20a_2)"/>, computes the mean cosine similarity between their embedding matrices:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?EchoChamber%20=%201%20-%20/frac{1}{|Pairs|}/sum_{(a_1,%20a_2)}%20/text{mean}(/mathbf{E}_{a_1}%20/cdot%20/mathbf{E}_{a_2}^T)"/></p>  
  
  
Low score = agents are blindly copying each other (echo chamber detected).
  
### 2.4 Tool Opportunity Score
  
Embeds each agent's `thinking_text` and all available `tool.description` strings. If the max cosine similarity between a thinking step and any tool exceeds <img src="https://latex.codecogs.com/gif.latex?/tau%20=%200.35"/>, **and** no tool call followed within 5 interactions, it flags a missed opportunity:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?ToolOpp%20=%201%20-%20/frac{|/{flagged/;steps/}|}{|/{all/;thinking/;steps/}|}"/></p>  
  
  
### 2.5 Thinking/Output Ratio
  
Measures reasoning depth per agent by comparing character counts:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?Ratio_a%20=%20/min/left(/frac{|/text{thinking/_chars}_a|}{|/text{output/_chars}_a|},%205.0/right)%20/%205.0"/></p>  
  
  
High ratio = agent thinks deeply before outputting. Zero = shallow pass-through.
  
---
  
## Phase 3: Tier 2 — Intra-Agent ROSCOE
  
This is where the heavy models are loaded. `compute_mas_roscoe()` in `mas.py` computes 4 metrics per agent.
  
### 3.1 FAISS Pre-filtering (The Speed Engine)
  
**Problem:** Comparing <img src="https://latex.codecogs.com/gif.latex?N"/> facts requires <img src="https://latex.codecogs.com/gif.latex?/binom{N}{2}"/> NLI inferences. For 200 facts, that's 19,900 DeBERTa forward passes — infeasible on a T4.
  
**Solution:** `faiss_filter.py` reduces this to <img src="https://latex.codecogs.com/gif.latex?O(N%20/log%20N)"/>:
  
1. Embed all facts with `bge-large-en-v1.5` → <img src="https://latex.codecogs.com/gif.latex?/mathbf{E}%20/in%20/mathbb{R}^{N%20/times%201024}"/>
2. L2-normalize: <img src="https://latex.codecogs.com/gif.latex?/hat{/mathbf{e}}_i%20=%20/mathbf{e}_i%20/%20/|/mathbf{e}_i/|_2"/>
3. Build FAISS `IndexFlatIP` (inner product = cosine similarity after normalization)
4. `range_search(τ=0.70)` returns only pairs with <img src="https://latex.codecogs.com/gif.latex?/cos(/hat{/mathbf{e}}_i,%20/hat{/mathbf{e}}_j)%20&gt;%200.70"/>
5. **Only these pairs** are sent to `DeBERTa-v3-large` for NLI classification
  
The FAISS stats are logged, typically showing 85-95% reduction in NLI calls.
  
For small pair counts (<img src="https://latex.codecogs.com/gif.latex?N_{ctx}%20/times%20N_{hyp}%20&lt;%20100"/>), the code falls back to the Cartesian product since FAISS overhead would exceed the savings.
  
### 3.2 Metric 1: Consistency (Agent vs. Context)
  
**Question:** Does the agent's output faithfully reflect the evidence it was given (tool outputs or upstream facts)?
  
Two components are computed and combined:
  
**a) Embedding Alignment** (`_embedding_alignment` in `base.py`):
  
For each agent fact <img src="https://latex.codecogs.com/gif.latex?f_k"/>, find the maximum cosine similarity to any context fact. The similarity is rescaled from <img src="https://latex.codecogs.com/gif.latex?[-1,1]"/> to <img src="https://latex.codecogs.com/gif.latex?[0,1]"/>:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?y_k%20=%20/max_{c%20/in%20Context}%20/frac{1%20+%20/cos(/mathbf{e}_{f_k},%20/mathbf{e}_c)}{2}"/></p>  
  
  
**b) FAISS-Filtered Contradiction** (`_faiss_filtered_contradiction` in `mas.py`):
  
For each agent fact <img src="https://latex.codecogs.com/gif.latex?f_k"/>, find the maximum NLI contradiction probability against all context facts (only checking FAISS-filtered pairs):
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?contra_k%20=%20/max_{c%20/in%20Context}%20P_{NLI}(/text{contradiction}%20/mid%20c,%20f_k)"/></p>  
  
  
**c) Progressive Consistency** — computed cumulatively over the first <img src="https://latex.codecogs.com/gif.latex?i"/> facts:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{Consistency_i%20=%20/max/left(0,%20/;/frac{1}{i}/sum_{k=1}^{i}%20y_k%20-%20/frac{1}{i}/sum_{k=1}^{i}%20contra_k/right)}"/></p>  
  
  
The final consistency score is <img src="https://latex.codecogs.com/gif.latex?Consistency_N"/> (evaluated at all <img src="https://latex.codecogs.com/gif.latex?N"/> facts). The progressive array is stored for the dashboard line chart.
  
**Intuition:** High alignment + low contradiction = the agent is faithfully using its evidence. If an agent invents facts not grounded in tool outputs, alignment drops. If it contradicts tool outputs, the contradiction term increases.
  
### 3.3 Metric 2: Compliance (Agent vs. System Prompt)
  
**Question:** Does the agent violate the constraints defined in its system prompt?
  
Uses the same FAISS-filtered contradiction, but between system facts and agent facts:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{Compliance_i%20=%201%20-%20/frac{1}{i}/sum_{k=1}^{i}%20/max_{s%20/in%20System}%20P_{NLI}(/text{contradiction}%20/mid%20s,%20f_k)}"/></p>  
  
  
**Intuition:** A compliance of 1.0 means no agent fact contradicts the system prompt. A compliance of 0.5 means, on average, there's a 50% contradiction probability between the agent's claims and its instructions.
  
The progressive array enables the dashboard to show compliance over time — a sudden drop reveals the exact fact where the agent started deviating.
  
### 3.4 Metric 3: Feasibility (Tool Outputs vs. System Prompt)
  
**Question:** Do the tools the agent invoked produce results that are compatible with the system prompt's constraints?
  
Only computed for agents with `has_tools=True`:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{Feasibility%20=%201%20-%20/frac{1}{|T|}/sum_{t%20/in%20ToolFacts}%20/max_{s%20/in%20System}%20P_{NLI}(/text{contradiction}%20/mid%20s,%20t)}"/></p>  
  
  
**Intuition:** If the system prompt says "only use peer-reviewed sources" but the search tool returns Reddit posts, feasibility will drop.
  
### 3.5 Metric 4: Graph Coherence (Reasoning Structure)
  
**Question:** Do the agent's facts form a logically connected chain, or are they a disconnected bag of assertions?
  
This is computed by `reasoning_graph_score()` in `reasoning_graph.py` using a **directed entailment graph**:
  
**Step 1: Build Entailment Matrix**
  
For each FAISS-filtered pair <img src="https://latex.codecogs.com/gif.latex?(i,j)"/> with <img src="https://latex.codecogs.com/gif.latex?/cos%20&gt;%200.60"/>, run NLI in both directions:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?E_{i%20/to%20j}%20=%20/begin{cases}%20P_{NLI}(/text{entailment}%20/mid%20f_i,%20f_j)%20&amp;%20/text{if%20}%20P%20&gt;%200.5%20//%200%20&amp;%20/text{otherwise}%20/end{cases}"/></p>  
  
  
**Step 2: Build Directed Graph**
  
Create a `networkx.DiGraph` where edge <img src="https://latex.codecogs.com/gif.latex?(i%20/to%20j)"/> exists if <img src="https://latex.codecogs.com/gif.latex?E_{i%20/to%20j}%20&gt;%200"/>, weighted by the entailment probability.
  
**Step 3: Longest DAG Path + Circular Reasoning Detection**
  
```python
try:
    path = nx.dag_longest_path(G)          # longest chain of logical entailments
except nx.NetworkXUnfeasible:
    circular = True                         # cycles detected → circular reasoning!
    # Remove cycle edges, then find longest path in acyclic remainder
```
  
**Step 4: Score**
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{GraphCoherence%20=%20/max/left(0,%20/;/frac{|/text{longest/_path}|}{N}%20-%200.3%20/cdot%20/mathbb{1}[/text{circular}]/right)}"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?N"/> is the total number of facts. A score of 1.0 means every fact entails the next in one unbroken logical chain. The 0.3 penalty fires when the agent's reasoning contains logical cycles (A→B→C→A).
  
### 3.6 Weighted Intra-Agent Score
  
Each agent's 4 metrics are combined with fixed weights:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?IntraScore_a%20=%200.25%20\cdot%20Consistency%20+%200.25%20\cdot%20Compliance%20+%200.15%20\cdot%20Feasibility%20+%200.10%20\cdot%20GraphCoherence"/></p>  
  
  
(When ReCEval is enabled, <img src="https://latex.codecogs.com/gif.latex?GraphCoherence"/> is **removed from the score entirely** and replaced by <img src="https://latex.codecogs.com/gif.latex?CognitiveDepth%20=%20\sigma(PVI_{mean})"/>, with rebalanced weights — see §6.1.)
  
---
  
## Phase 4: Tier 2 — Inter-Agent ROSCOE
  
After evaluating agents individually, the pipeline evaluates the MAS as a collective.
  
### 4.1 Inter-Agent Coherence
  
**Question:** Do agents contradict each other?
  
1. Flatten all agent facts into a single array with agent labels
2. Embed all facts, run FAISS `range_search(τ=0.70)`
3. `filter_cross_agent_pairs()` keeps only pairs where the two facts belong to **different** agents
4. Run NLI on these cross-agent pairs
5. A pair is a contradiction if <img src="https://latex.codecogs.com/gif.latex?P_{NLI}(/text{contradiction})%20&gt;%200.5"/>
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{InterAgentCoherence%20=%201%20-%20/frac{|/{contradictions/}|}{|/{cross/text{-}agent/;pairs/;checked/}|}}"/></p>  
  
  
The per-agent-pair breakdown is stored in a matrix (e.g., `Researcher|Writer: 2/15 contradictions`) for the dashboard.
  
### 4.2 Global Reasoning Graph
  
Runs the same `reasoning_graph_score()` from §3.5, but on **all facts from all agents combined** in chronological order. This measures whether the entire multi-agent conversation forms one coherent logical chain, or if agents are reasoning in disconnected silos.
  
---
  
## Phase 5: Tier 3 — ReCEval Cognitive Metrics
  
Because `--receval` was passed, the pipeline now enters the cognitive evaluation phase in `receval_bridge.py`. This is where MASEF goes beyond semantic correctness to measure **reasoning quality**.
  
### 5.1 VRAM Lifecycle Management
  
ReCEval requires models that cannot coexist with ROSCOE's NLI model on a T4 (16 GB). The pipeline uses explicit load/unload cycles:
  
```python
# Phase 1 complete — NLI no longer needed
scorer.models.unload_nli()          # del model + torch.cuda.empty_cache()
  
# Phase 2: Load PVI models (two fine-tuned T5-Large, ~6 GB total)
scorer.models.get_pvi_models()      # lazy-loads from local cache or Google Drive
  
# Phase 2 complete
scorer.models.unload_pvi()          # free 6 GB
  
# Phase 3: Load InfoGain model (GPT-2-XL, ~6 GB)
scorer.models.get_infogain_model()  # lazy-loads gpt2-xl in FP16
scorer.models.unload_infogain()     # free 6 GB
```
  
All forward passes use `torch.no_grad()` context + `FP16` precision. Peak VRAM: **~6.7 GB** (well within T4's 16 GB).
  
### 5.2 PVI (Pointwise V-Information)
  
**Question:** *"Do the preceding facts make this conclusion more predictable than random chance?"*
  
PVI uses **two fine-tuned T5-Large models** (downloaded from Google Drive on first run):
  
| Model | Input | Purpose |
|-------|-------|---------|
| `T5-inp` (<img src="https://latex.codecogs.com/gif.latex?g"/>) | premises + conclusion | Measures <img src="https://latex.codecogs.com/gif.latex?P(/text{conclusion}%20/mid%20/text{premises})"/> |
| `T5-noinp` (<img src="https://latex.codecogs.com/gif.latex?g&#39;"/>) | "None" + conclusion | Measures <img src="https://latex.codecogs.com/gif.latex?P(/text{conclusion}%20/mid%20/emptyset)"/> — the baseline |
  
Both models were fine-tuned on the task `"Generate entailed sentence: [premises] -> [conclusion]"`.
  
**Per-step computation** (sliding window over the fact chain):
  
For each fact <img src="https://latex.codecogs.com/gif.latex?f_i"/> (where <img src="https://latex.codecogs.com/gif.latex?i%20/geq%201"/>), the premises are all preceding facts <img src="https://latex.codecogs.com/gif.latex?f_0,%20f_1,%20/ldots,%20f_{i-1}"/>:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{PVI_i%20=%20/frac{1}{|T|}/sum_{t%20/in%20tokens(f_i)}%20/log%20P_g(t%20/mid%20f_{&lt;i})%20-%20/frac{1}{|T|}/sum_{t%20/in%20tokens(f_i)}%20/log%20P_{g&#39;}(t%20/mid%20/emptyset)}"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?|T|"/> is the number of tokens in the conclusion, and the log-probabilities are extracted from the T5 decoder output via softmax.
  
**Interpretation:**
| PVI value | Meaning |
|-----------|---------|
| <img src="https://latex.codecogs.com/gif.latex?PVI%20&gt;%200"/> | The preceding facts genuinely help predict this step → **useful reasoning** |
| <img src="https://latex.codecogs.com/gif.latex?PVI%20/approx%200"/> | The conclusion is equally likely with or without premises → **obvious/trivial** |
| <img src="https://latex.codecogs.com/gif.latex?PVI%20&lt;%200"/> | The premises make the conclusion *less* predictable → **non-sequitur** |
  
PVI is computed on three chains per agent:
- **`full_pvi`**: all agent facts (domain + meta)
- **`domain_pvi`**: only domain assertions
- **`meta_pvi`**: only planning/reasoning steps
  
Plus a **global pipeline PVI** across all agents chronologically — this detects cross-agent reasoning gaps (e.g., a Critic that ignores the Researcher's logic).
  
### 5.3 InfoGain (Information Gain)
  
*(Skipped if `--receval-no-infogain` is passed.)*
  
**Question:** *"Does this reasoning step bring us closer to the final answer, or is it redundant?"*
  
Uses **GPT-2-XL** as a language model to measure how much a reasoning step increases the model's confidence in the hypothesis (agent's final output):
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{InfoGain_i%20=%20/frac{1}{|T|}/sum_{t%20/in%20tokens(H)}%20/log%20P_{GPT2}(t%20/mid%20f_{/leq%20i}%20/oplus%20H)%20-%20/frac{1}{|T|}/sum_{t%20/in%20tokens(H)}%20/log%20P_{GPT2}(t%20/mid%20f_{&lt;i}%20/oplus%20H)}"/></p>  
  
  
where <img src="https://latex.codecogs.com/gif.latex?H"/> is the hypothesis text, <img src="https://latex.codecogs.com/gif.latex?f_{/leq%20i}"/> means all steps up to and including step <img src="https://latex.codecogs.com/gif.latex?i"/>, and <img src="https://latex.codecogs.com/gif.latex?/oplus"/> represents string concatenation with `" Therefore,"` as a separator.
  
**Interpretation:**
| InfoGain value | Meaning |
|----------------|---------|
| <img src="https://latex.codecogs.com/gif.latex?InfoGain%20&gt;%200"/> | This step increases confidence in the hypothesis → **productive reasoning** |
| <img src="https://latex.codecogs.com/gif.latex?InfoGain%20/approx%200"/> | This step adds nothing new → **neutral/filler** |
| <img src="https://latex.codecogs.com/gif.latex?InfoGain%20&lt;%200"/> | This step *decreases* confidence → **redundant or misleading** |
  
The hypothesis defaults to the agent's last fact if not explicitly provided. It is truncated to 300 characters to fit within GPT-2's 1024-token context window.
  
### 5.4 Cognitive Depth (Pure Information-Theoretic Score)
  
Cognitive Depth replaces raw Graph Coherence in the weighted score when ReCEval is enabled. It is **pure PVI** — graph coherence is intentionally excluded:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?CognitiveDepth_a%20=%20\sigma(PVI_{mean,a})%20=%20\frac{1}{1%20+%20e^{-PVI_{mean,a}}}"/></p>  
  
  
**Why no graph coherence?** Graph coherence is built on `_bulk_entailment()` — the same NLI model class that ReCEval was designed to go beyond. Blending PVI with entailment-based graph coherence would contradict the entire motivation for the integration. When you pass `--receval`, you're saying *"I need reasoning metrics that go deeper than entailment."* The system respects that by making the cognitive depth score purely information-theoretic.
  
Graph coherence remains in the output as a **standalone diagnostic** (visible in `graph_coherence` per agent), but it does not influence the combined score.
  
| PVI Mean | σ(PVI) | Interpretation |
|----------|--------|----------------|
| 2.0 | 0.88 | Premises strongly predict each step → **deep reasoning** |
| 0.5 | 0.62 | Moderate informational flow → **adequate** |
| 0.0 | 0.50 | Premises add nothing beyond chance → **neutral/trivial** |
| -1.0 | 0.27 | Premises make conclusions *less* predictable → **incoherent** |
  
### 5.5 Knowledge Dump Detection
  
**Question:** *"Is the agent dumping Wikipedia facts without reasoning through them?"*
  
This is a **gated heuristic** that combines PVI with ROSCOE's consistency score:
  
```
Gate: Is the agent's overall Consistency < 0.35?
  ├─ No  → skip (agent has decent logical connection, no dump)
  └─ Yes → scan each step:
           If PVI_i > 0.3 → flag as "knowledge dump"
```
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?/boxed{KnowledgeDump(f_i)%20=%20/begin{cases}%20/text{flagged}%20&amp;%20/text{if%20}%20Consistency_a%20&lt;%200.35%20/;/wedge/;%20PVI_i%20&gt;%200.3%20//%20/text{clear}%20&amp;%20/text{otherwise}%20/end{cases}}"/></p>  
  
  
**Intuition:** High PVI means the fact is topically relevant (the premises do predict it). But low consistency means it doesn't logically connect to the evidence. This combination — relevant but ungrounded — is exactly what happens when an agent dumps memorized facts instead of reasoning from its inputs.
  
---
  
## Phase 6: Aggregation & Output
  
### 6.1 Weight System
  
The weights change depending on whether ReCEval is enabled:
  
**ROSCOE-only mode** (no `--receval`):
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?IntraScore_a%20=%200.25%20\cdot%20Consistency%20+%200.25%20\cdot%20Compliance%20+%200.15%20\cdot%20Feasibility%20+%200.10%20\cdot%20GraphCoherence"/></p>  
  
  
**ReCEval mode** (`--receval` enabled) — weights rebalanced:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?IntraScore_a%20=%200.20%20\cdot%20Consistency%20+%200.20%20\cdot%20Compliance%20+%200.15%20\cdot%20Feasibility%20+%200.20%20\cdot%20CognitiveDepth"/></p>  
  
  
| Weight | ROSCOE-only | ReCEval mode | Rationale |
|--------|-------------|--------------|----------|
| w1 (Consistency) | 0.25 | **0.20** | Slight reduction to make room for cognitive depth |
| w2 (Compliance) | 0.25 | **0.20** | Same |
| w3 (Feasibility) | 0.15 | 0.15 | Unchanged |
| w4 (Graph Coh / Cog Depth) | 0.10 | **0.20** | Doubled — when you opt into `--receval`, reasoning depth matters |
| w5 (Inter-Agent) | 0.15 | 0.15 | Unchanged |
| w6 (Global Reasoning) | 0.10 | 0.10 | Unchanged |
  
### 6.2 Combined Score
  
The final MAS combined score aggregates intra-agent, inter-agent, and global reasoning:
  
<p align="center"><img src="https://latex.codecogs.com/gif.latex?Combined%20=%20\left(\frac{1}{|A|}\sum_{a%20\in%20A}%20IntraScore_a\right)%20\cdot%20(1%20-%20w_5%20-%20w_6)%20+%20InterAgent%20\cdot%20w_5%20+%20GlobalReasoning%20\cdot%20w_6"/></p>  
  
  
With <img src="https://latex.codecogs.com/gif.latex?w_5%20=%200.15"/>, <img src="https://latex.codecogs.com/gif.latex?w_6%20=%200.10"/>, the intra-agent portion carries 75% of the final score.
  
### 6.3 Output Files
  
**`roscoe.json`** — contains everything:
- `scores`: all top-level aggregated metrics
- `scores_progressive`: step-by-step arrays for line charts
- `mas_detail.per_agent_weighted`: per-agent breakdown
- `mas_detail.inter_agent`: contradiction matrix
- `mas_detail.receval`: PVI scores, InfoGain scores, knowledge dumps
- `mas_progressive`: per-agent compliance/consistency over time
  
### 6.4 Terminal Output
  
`print_mas_scores()` outputs a formatted summary with severity flags:
- 🟢 `excellent` (≥ 0.85)
- 🟡 `moderate` (0.5–0.85)
- 🔴 `critical` (< 0.5)
  
### 6.5 Dashboard
  
`roscoe_dashboard.html` loads `roscoe.json` and renders:
- Overview cards (combined score, consistency, PVI mean, cognitive depth)
- Per-agent bar charts (with/without tools groups)
- Progressive line charts (compliance, consistency, PVI, InfoGain over time)
- Inter-agent contradiction matrix
- Knowledge dump table
  
---
  
## Metric Summary Table
  
| Tier | Metric | Formula | Models | Catches |
|------|--------|---------|--------|---------|
| **1** | Tool Success Rate | <img src="https://latex.codecogs.com/gif.latex?1%20-%20failures/total"/> | None (regex) | Broken tools |
| **1** | Claim Diversity | <img src="https://latex.codecogs.com/gif.latex?1%20-%20/overline{cos}"/> | bge-large | Self-repetition |
| **1** | Echo Chamber | <img src="https://latex.codecogs.com/gif.latex?1%20-%20/overline{cross/text{-}cos}"/> | bge-large | Agent copying |
| **1** | Tool Opportunity | <img src="https://latex.codecogs.com/gif.latex?1%20-%20flagged/total"/> | bge-large | Missed tool calls |
| **2** | Consistency | <img src="https://latex.codecogs.com/gif.latex?/overline{alignment}%20-%20/overline{contradiction}"/> | bge + DeBERTa | Hallucinations |
| **2** | Compliance | <img src="https://latex.codecogs.com/gif.latex?1%20-%20/overline{contradiction_{sys}}"/> | FAISS + DeBERTa | Prompt violations |
| **2** | Feasibility | <img src="https://latex.codecogs.com/gif.latex?1%20-%20/overline{contradiction_{tool,sys}}"/> | FAISS + DeBERTa | Invalid tool use |
| **2** | Graph Coherence | <img src="https://latex.codecogs.com/gif.latex?longest/_path/N%20-%20penalty"/> | FAISS + DeBERTa | Fragmented reasoning |
| **2** | Inter-Agent | <img src="https://latex.codecogs.com/gif.latex?1%20-%20contradictions/pairs"/> | FAISS + DeBERTa | Agent conflicts |
| **3** | PVI | <img src="https://latex.codecogs.com/gif.latex?/log%20P_g(y|x)%20-%20/log%20P_{g&#39;}(y|/emptyset)"/> | T5-Large ×2 | Trivial/non-sequitur steps |
| **3** | InfoGain | <img src="https://latex.codecogs.com/gif.latex?/log%20P(H|steps_{/leq%20i})%20-%20/log%20P(H|steps_{&lt;i})"/> | GPT-2-XL | Redundant reasoning |
| **3** | Cognitive Depth | <img src="https://latex.codecogs.com/gif.latex?\sigma(PVI_{mean})"/> | T5-Large ×2 | Shallow reasoning |
| **3** | Knowledge Dumps | Gate: <img src="https://latex.codecogs.com/gif.latex?Consist%20&lt;%200.35%20/wedge%20PVI%20&gt;%200.3"/> | Blended | Fact dumping |
  
---
  
## VRAM Lifecycle Diagram
  
```
Time ──────────────────────────────────────────────────────────►
  
Phase 1: ROSCOE Core                    ~2.5 GB peak
├── LOAD  bge-large-en-v1.5            ░░░░░░░░░░░░░░░░░░░░░░░░░░░░
├── LOAD  nli-deberta-v3-large         ██████████████████
│   ├── Tier 1: trace metrics
│   ├── FAISS pre-filtering
│   ├── Intra-agent: consistency, compliance, feasibility
│   ├── Graph coherence (entailment graph)
│   └── Inter-agent coherence
└── UNLOAD nli-deberta                 ▓▓ free 1.8 GB
  
Phase 2: ReCEval PVI                    ~6.7 GB peak
├── LOAD  T5-inp (FP16)                       ████████████████
├── LOAD  T5-noinp (FP16)                     ████████████████
│   ├── Per-agent PVI (domain + meta + full)
│   └── Global pipeline PVI
├── UNLOAD T5-inp                              ▓▓ free 3 GB
└── UNLOAD T5-noinp                            ▓▓ free 3 GB
  
Phase 3: ReCEval InfoGain               ~6.7 GB peak
├── LOAD  GPT-2-XL (FP16)                            ████████████
│   └── Per-agent InfoGain
└── UNLOAD GPT-2-XL                                  ▓▓ free 6 GB
  
Phase 4: Output
├── Cognitive depth + knowledge dump computation (CPU-only math)
├── Score aggregation
├── Write roscoe.json
└── Print terminal summary
  
░ = bge-large (stays loaded throughout, 0.7 GB)
█ = active heavy model
▓ = explicit unload + torch.cuda.empty_cache()
```
  
  