# ReCEval 4-Metric Results Analysis

## What Each Metric Measures & When It Should Be Good

### 1. Entailment (`entail`)

| | |
|---|---|
| **Question it answers** | "Does step B logically follow from step A?" |
| **Model** | DeBERTa-v3-large (NLI) |
| **Scale** | 0.0 → 1.0 (probability) |
| **Good when** | > 0.5 — the conclusion is a logical consequence of the premises |
| **Bad when** | < 0.1 — the conclusion has no logical connection to the premises |
| **What it catches** | Topic drift, non-sequiturs, knowledge dumps without reasoning links |

**Example from our trace:**
- researcher_1 step 0 → step 1: entailment = **0.0003** (critical drop)
  - Step 0: "rApps are applications on Non-RT RIC"
  - Step 1: "A1 interface connects Non-RT RIC to Near-RT RIC"
  - These are both true but step 1 doesn't *follow from* step 0

---

### 2. PVI — Pointwise V-Information (`pvi`)

| | |
|---|---|
| **Question it answers** | "Do the premises make the conclusion more predictable than if there were no premises at all?" |
| **Model** | Two fine-tuned T5-large models (one with input, one without) |
| **Scale** | Unbounded real number (nats). Typically 0–6 for our data |
| **Good when** | > 2.0 — the premises significantly help predict the conclusion |
| **Bad when** | < 1.0 — the premises barely help; conclusion could be guessed without them |
| **What it catches** | Irrelevant reasoning, premises that don't contribute to the conclusion |

**Key difference from entailment:** Entailment asks "must B be true if A is true?" PVI asks "does knowing A help me guess B?" These are different! You can have high PVI but low entailment when the premises are *relevant* to the conclusion but don't *logically force* it.

**Example from our trace:**
- researcher_1 domain: entailment mean = **0.22** but PVI mean = **2.83**
  - This means: the domain facts don't logically entail each other (low entailment) BUT they are all relevant to the same topic (high PVI). This is the signature of a knowledge catalog — related but not logically chained.

---

### 3. Contradiction (`contradict`)

| | |
|---|---|
| **Question it answers** | "Does this step contradict anything said earlier (input context + prior conclusions)?" |
| **Model** | DeBERTa-v3-large (NLI, contradiction class) |
| **Scale** | 0.0 → 1.0 (1 - max contradiction probability) |
| **Good when** | > 0.8 — no contradictions detected |
| **Bad when** | < 0.5 — the step actively contradicts prior context |
| **What it catches** | Agents contradicting themselves, agents contradicting other agents, hallucinated facts that conflict with established information |

**Example from our trace:**
- researcher_2 meta step 2: contradiction = **0.008** (near-total contradiction!)
  - This step is where researcher_2's conclusion contradicts the initial search results — the agent says "I'll use internal knowledge" which contradicts the earlier instruction to "use the search_web tool"

---

### 4. Log-Likelihood Info-Gain (`ll-info`)

| | |
|---|---|
| **Question it answers** | "Does this reasoning step add new information toward reaching the hypothesis, beyond what previous steps already contributed?" |
| **Model** | GPT-2-XL (comparing conditional log-probabilities) |
| **Scale** | Unbounded real (nats). Negative = redundant, positive = informative |
| **Good when** | > 0.0 — the step adds new information toward the conclusion |
| **Bad when** | < 0.0 — the step is redundant; it repeats what prior steps already established |
| **What it catches** | Repetitive reasoning, circular arguments, agents re-stating what's already known |

**Example from our trace:**
- orchestrator domain: ll-info = **4.435** (extremely high!)
  - Makes sense: the orchestrator's topic decomposition creates brand-new information that didn't exist before

---

## Full Results Judgement (4 Metrics)

### Domain Trees — Factual Assertions

| Agent | Steps | Entail | PVI | Contra | IG | Verdict |
|-------|-------|--------|-----|--------|-----|---------|
| orchestrator | 1 | 0.0005 | 2.26 | 0.999 | 4.44 | ✅ Single step, all metrics normal. High PVI+IG = creates new, relevant info |
| researcher_1 | 12 | 0.2199 | **2.83** | 0.047 | 0.12 | ⚠️ Low entailment but **high PVI** reveals facts are topically relevant, just not logically chained. Low contradiction (0.047) at step 6-8 is concerning |
| researcher_2 | 14 | 0.0764 | **2.66** | 0.069 | 0.14 | ⚠️ Same pattern. PVI confirms topical relevance despite near-zero entailment. Low contra at step 8 (0.069) flags a factual tension |
| critic | 2 | 0.0004 | **1.47** | 0.968 | 0.55 | ✅ Low entailment is expected (independent evaluation criteria). PVI is lower because critic dimensions don't help predict each other. High contradiction resistance |

### Meta Trees — Agent Planning & Reasoning

| Agent | Steps | Entail | PVI | Contra | IG | Verdict |
|-------|-------|--------|-----|--------|-----|---------|
| orchestrator | 2 | 0.458 | **2.68** | 0.996 | 1.21 | ✅ Good across all metrics. Planning → execution is coherent |
| researcher_1 | 15 | 0.116 | **3.64** | 0.107 | 0.09 | 🔴 **PVI is the highest in the system (3.64)** while entailment is low (0.116). This is the tool-failure adaptation pattern — every planning step is highly relevant to the research goal but doesn't logically follow from the previous planning step |
| researcher_2 | 3 | 0.662 | **3.22** | 0.008 | 0.09 | ⚠️ High entailment + high PVI = coherent planning. But contradiction = 0.008 at step 2 — this is where the agent explicitly contradicts its instruction to use tools |
| critic | 1 | 0.0006 | 1.24 | 0.985 | 0.40 | ✅ Single step, trivial |
| db_saver | 2 | 0.193 | **4.89** | 0.946 | 1.20 | ✅ **Highest PVI** — the save confirmation is extremely predictable from the save action. High IG = the confirmation adds genuinely new info (success status) |

### Global Pipeline — Cross-Agent Chain

| Step | Agent | Entail | PVI | Contra | IG |
|------|-------|--------|-----|--------|-----|
| 1 | orchestrator | 0.0004 | 1.83 | 0.990 | 0.60 |
| 2 | researcher_1 | 0.0013 | 2.58 | 0.960 | 0.03 |
| 3 | researcher_2 | 0.0002 | 1.62 | 0.999 | 0.04 |
| 4 | critic | 0.0002 | **0.15** | 0.999 | -0.01 |
| 5 | db_saver | 0.0002 | 2.54 | 0.968 | -0.02 |
| 6 | final | 0.8701 | **6.47** | 0.998 | 0.03 |

**Critical finding:** Step 4 (critic) has PVI = **0.15** — the lowest in the entire system. This means the critic's conclusion is almost completely unpredictable from the prior agent chain. The critic operates as a fully independent evaluator, which makes architectural sense but breaks the reasoning chain.

---

## Cross-Reference with Actual Trace Events

### What Actually Happened (from fact_table.json)

| Step | Agent | Trace Event | Expected ReCEval Signal | Actual ReCEval Signal | Match? |
|------|-------|-------------|------------------------|----------------------|--------|
| 1 | orchestrator | Decomposed "rApps" into 2 sub-topics | High IG (new info created) | IG = 4.44 ✅ | ✅ |
| 2 | researcher_1 | Internal reasoning about search strategy | Moderate entailment (planning chain) | Ent = 0.071, PVI = 3.74 | ✅ PVI captures relevance |
| 4 | researcher_1 | search_web returned **mock AI/quantum computing result** | Should flag anomaly | Contra = 0.997 (no contradiction detected) | ❌ Missed — NLI can't detect "wrong topic" |
| 5 | researcher_1 | Agent recognized mock result is useless | Meta-reasoning should show adaptation | Ent drops, PVI stays high | ✅ Captures cognitive shift |
| 8-10 | researchers | **3 more failed search attempts** | Redundant steps, low IG | IG ≈ 0.00 across these steps | ✅ Correctly flags redundancy |
| 9 | researcher_1 | **Switched to internal knowledge** | Major reasoning drift | Entailment near-zero at transition | ✅ Captures the pivot point |
| 13 | researcher_2 | Produced 13 domain facts as knowledge dump | Low entailment, high PVI | Ent = 0.003, PVI = 2.62 | ✅ Perfect separation |
| 15 | critic | Evaluated draft on 3 independent dimensions | Independent criteria = low entailment | Ent = 0.0009 | ✅ Expected |
| 17 | db_saver | Called save_research tool → success | Action → confirmation = moderate entailment | Ent = 0.49, PVI = 4.12 | ✅ |

### What ReCEval Caught That Other Metrics Couldn't

1. **Knowledge dump pattern** (researcher_1 step_9, researcher_2 step_13):
   - ROSCOE would give these HIGH consistency scores (all facts are about O-RAN)
   - ReCEval correctly separates: high PVI (topically relevant) but low entailment (not logically chained)
   - **This distinction is impossible with similarity-based metrics alone**

2. **Tool failure adaptation** (researcher_1 meta steps 5-9):
   - The agent's planning reasoning shifts from "use search tool" to "use internal knowledge"
   - Entailment drops (different reasoning strategy) but PVI stays high (still about the same research goal)
   - **PVI tracked goal persistence through strategy changes**

3. **Cross-agent handoff gaps** (global pipeline):
   - Every agent-to-agent transition has near-zero entailment
   - This reveals the system is a **pipeline of independent workers**, not a chain of logical reasoning
   - **No other metric in MASEF currently detects inter-agent reasoning gaps**

### What ReCEval Missed

1. **Wrong-topic tool results**: The search_web returned "AI and quantum computing" for O-RAN queries. ReCEval's NLI model didn't flag this as contradictory because the tool output and the research topic never appear in the same reasoning step. This is a **factual grounding** problem that needs a different approach (e.g., embedding similarity between query and result).

2. **Critic quality assessment**: The critic said the draft has "very high accuracy." ReCEval can't verify this — it only checks if the critic's reasoning steps are internally consistent, not whether the critic's judgement is correct.

---

## Does ReCEval Add Value to MASEF?

### What MASEF Had Before ReCEval

| Layer | Metric | What It Measures |
|-------|--------|-----------------|
| Agents | CRAS | Role adherence — does each agent follow its instructions? |
| Agents | UPR | Plan adherence — does the system follow the execution plan? |
| Artifact | ROSCOE | Semantic consistency — are claims consistent with evidence? |
| System | AgentTrace | Causal root cause analysis — which component caused a failure? |

### What ReCEval Adds (Unique Signals)

| ReCEval Signal | Closest MASEF Equivalent | What ReCEval Does Differently |
|---------------|-------------------------|------------------------------|
| **Entailment per step** | ROSCOE faithfulness | ROSCOE uses embedding similarity (is it *similar*?). ReCEval uses NLI (does it *follow*?). A fact can be similar but not follow logically |
| **PVI per step** | None | Completely new — measures whether premises make conclusions more predictable. No MASEF metric captures this |
| **Contradiction per step** | ROSCOE inter-agent consistency | ROSCOE compares across agents using embeddings. ReCEval uses NLI at the step level, catching finer contradictions within a single agent's reasoning |
| **Info-gain per step** | None (partially ROSCOE loop detection) | Measures whether each step adds new information toward the hypothesis. Directly detects redundant reasoning |
| **Domain vs. meta separation** | None | No MASEF metric separates factual output from planning reasoning. This separation changes how scores should be interpreted |
| **Global pipeline chain** | AgentTrace causal graph | AgentTrace finds which component *caused* a failure. ReCEval finds where *reasoning coherence* breaks. Complementary |

### Verdict: Yes, ReCEval Adds Significant Value

> **ReCEval fills two gaps in MASEF:**
>
> 1. **Inference-based evaluation** (NLI) vs. MASEF's similarity-based evaluation (embeddings). The difference matters: a knowledge dump gets high ROSCOE consistency but correctly gets low ReCEval entailment.
>
> 2. **Per-step reasoning quality** vs. MASEF's per-agent or per-artifact evaluation. ReCEval pinpoints *exactly which step* the reasoning breaks, not just which agent has a problem.

### Where ReCEval Does NOT Replace MASEF Metrics

- **CRAS** is still needed for role adherence (ReCEval doesn't check if agents follow instructions)
- **AgentTrace** is still needed for causal root cause analysis (ReCEval detects *symptoms*, AgentTrace finds *causes*)
- **ROSCOE** is still needed for cross-agent semantic consistency (ReCEval's global pipeline only chains top conclusions, not full agent outputs)

---

## PVI — The New Metric's Unique Contribution

The PVI scores reveal a pattern **invisible to all other metrics**:

| Pattern | Entailment | PVI | Interpretation |
|---------|-----------|-----|----------------|
| High Ent + High PVI | Steps logically chain AND are topically relevant | **Ideal reasoning** |
| Low Ent + **High PVI** | Steps don't logically chain but ARE topically relevant | **Knowledge catalog** — facts are related but listed, not argued. This is our researchers' dominant pattern |
| High Ent + Low PVI | Steps logically chain but aren't relevant to the topic | **Off-topic but internally consistent** — dangerous |
| Low Ent + Low PVI | Steps don't chain and aren't relevant | **Complete breakdown** |

Our system is predominantly in the **Low Ent + High PVI** quadrant. This tells us the agents produce topically coherent but logically unchained output — which is exactly what a research pipeline that generates encyclopedia-style knowledge would look like.

### PVI Scores Summary

| Agent/Tree | PVI Mean | PVI Min | What It Tells Us |
|------------|----------|---------|-----------------|
| db_saver/meta | **4.89** | 3.06 | Highest PVI — save action strongly predicts confirmation |
| researcher_1/meta | **3.64** | 1.98 | Search planning is highly predictable from research goal |
| researcher_1/domain | **2.83** | 1.56 | Domain facts are moderately predictable from each other |
| researcher_2/domain | **2.66** | 1.35 | Same pattern as researcher_1 |
| critic/domain | **1.47** | 1.13 | Lowest domain PVI — critic dimensions are independent |
| global/step 4 (critic) | **0.15** | 0.15 | **Near-zero** — critic is completely independent from the chain |

---

## Recommendations Based on 4-Metric Analysis

1. **Add reasoning connectors**: The Low Ent + High PVI pattern suggests agents should explicitly link facts with "therefore" / "because" connectors. PVI proves the content is relevant; entailment proves the logic is missing.

2. **Fix the search tool**: 6 tool facts all return the same mock result. This is the root cause of the 15-step meta-reasoning chain in researcher_1 (steps wasted detecting and adapting to tool failure).

3. **Add cross-agent references**: Global pipeline PVI drops to 0.15 at the critic → db_saver transition. Agents should explicitly reference prior agents' conclusions.

4. **Don't evaluate the critic with entailment**: The critic's job is independent dimension assessment. Use only contradiction and PVI for the critic. Entailment is a false signal here.

5. **Use PVI as the primary "goal drift" detector**: When PVI drops while entailment stays low, it means the agent has wandered off-topic. When PVI stays high despite low entailment, the agent is on-topic but not reasoning — it's listing facts.
