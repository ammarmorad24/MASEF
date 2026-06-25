# MASEF Artifact Layer — The Complete ROSCOE Pipeline

> **Purpose:** This document is a presentation-ready, step-by-step explanation of everything that happens inside the MASEF Artifact Evaluation pipeline — from raw OpenTelemetry traces to the final reasoning scores. Every equation, every code snippet, and every score referenced here is taken directly from the actual codebase and real evaluation outputs.

---

## 0. Triggering the Pipeline

The full pipeline is invoked with a single command:

```bash
python run_evaluation.py \
    --layer artifact \
    --artifact-step roscoe \
    -f evaluation_output/AutoGen-MMLU/fact_table.json \
    --mas-roscoe \
    --receval
```

This triggers four sequential phases:

| Phase | What Happens | Models Used |
|-------|-------------|-------------|
| **Parsing** | Raw `traces.json` → `fact_table.json` | `BAAI/bge-large-en-v1.5` + LLM polish |
| **Tier 2 — Semantic NLI** | Consistency, Compliance, Feasibility, Inter-Agent Coherence | `DeBERTa-v3-large` + FAISS |
| **Tier 3 — ReCEval** | PVI, InfoGain, Cognitive Depth, Knowledge Dumps | `T5-Large` (×2) + `GPT-2-XL` |
| **Tool Opportunity** | Missed tool-call detection | Embeddings + `z-ai/glm4.7` via Nvidia NIM |

---

## 1. Trace Parsing and Fact Extraction

### 1.1 From Raw Traces to Structured Interactions

Before any scoring, MASEF parses the raw OpenTelemetry output (`traces.json`) into `artifact_layer_traces.json`. The `_parse_interactions` function in `trace_claims.py` groups the chaotic span data into logical streams:

```python
# trace_claims.py — _parse_interactions()
for ix in session.get("interactions", []):
    ix_type = ix.get("interaction_type", "")
    source  = ix.get("source", "")

    if ix_type == "agent_response" and source.startswith("agent:"):
        agent = source.split(":", 1)[1]
        thinking = ix.get("thinking_text", "") or ""
        output   = ix.get("output_text", "")  or ""
        combined = f"{thinking}\n\n{output}".strip()

        for sent in _sentence_split(combined):
            agent_sentences[agent].append(sent)
            agent_sentence_steps[agent].append(step)

    elif ix_type == "tool_call" and source.startswith("tool:"):
        # ...resolve which agent called this tool via parent_span_id
```

This produces three fact categories:
- **System Facts** — the instructions given to each agent (`step = -1`)
- **Agent Facts** — the `thinking_text` + `output_text` of every agent response
- **Tool Facts** — the exact outputs returned by tool calls (e.g., Python execution)

### 1.2 The Compound-Splitting Trick (Fact ID Persistence)

NLI models need **atomic** claims. A compound sentence like *"We have assembled a great team today to answer questions and solve tasks"* would confuse NLI if scored against a fact matching only one half.

MASEF solves this with an LLM polish pass (`_polish_claims_with_llm`). The LLM receives a JSON array and returns a **1-to-1 mapped** array of sub-arrays:

```python
# Input to LLM polish:
["We have assembled a great team today to answer questions and solve tasks."]

# LLM returns a split sub-array:
[["We have assembled a great team today to answer questions.",
  "We have assembled a great team today to solve tasks."]]
```

The code then flattens this but assigns the **same `fact_id`** to both sub-facts. From `AutoGen-MMLU/fact_table.json`:

```json
{
  "claim": "We have assembled a great team today to answer questions.",
  "step": 2, "agent": "chat_manager", "fact_id": 10
},
{
  "claim": "We have assembled a great team today to solve tasks.",
  "step": 2, "agent": "chat_manager", "fact_id": 10
}
```

**Why this matters:** ROSCOE evaluates them as independent facts, but sharing `step: 2` and `fact_id: 10` preserves the global chronological timeline for progressive tracking and dashboard visualization.

### 1.3 Long Code Block Summarization

If an agent outputs a massive Python script, the parser wraps it in `[CODE: ...]`. The polishing LLM converts it into a 1-line pseudocode summary:

- *Before:* `[CODE: # To determine which scenario...]`
- *After:* `"The code defines scenarios to analyze which involves morally wrong actions based on ordinary moral standards in the US as of 2020."` → `fact_id: 12` in AutoGen-MMLU

This lets NLI models check whether the code's **intent** aligns with the prompt, instead of choking on raw syntax.

### 1.4 Boilerplate Filtering and Deduplication

Two additional cleaning passes run before scoring:

1. **Boilerplate filter** — embeds agent sentences and system prompts, removes any agent sentence with cosine similarity > 0.85 to a system prompt (prevents scoring echoed instructions as "reasoning").
2. **Embedding dedup** — within each agent, removes near-duplicate sentences (cosine > 0.95), keeping the first occurrence.

From `AutoGen-MMLU/fact_table.json` summary:
```
19 raw → 14 (boilerplate) → 14 (dedup) → 14 final agent claims + 1 tool fact + 5 system facts = 22 total
```

---

## 2. Tier 2 — The Semantic NLI Engine

Once `fact_table.json` is polished and chronologically ordered, the pipeline hands it to `compute_mas_roscoe()` in `mas.py`.

### 2.1 The FAISS Pre-filtering Speed Hack

Comparing every fact against every other fact requires $O(N^2)$ NLI passes. For 398 facts (the `research_team` run), that's **79,003** pair evaluations through `DeBERTa-v3-large` — an instant GPU OOM crash.

MASEF solves this in `faiss_filter.py`:

```python
# faiss_filter.py — get_candidate_pairs()
emb = embeddings.astype(np.float32).copy()
faiss.normalize_L2(emb)                    # L2-normalise in-place

index = faiss.IndexFlatIP(d)               # inner product = cosine on unit vectors
index.add(emb)

# range_search: returns ALL pairs where IP ≥ τ
limits, distances, indices = index.range_search(emb, tau)
```

The pipeline:

$$\mathbf{e}_i \xrightarrow{L_2\text{-norm}} \hat{\mathbf{e}}_i = \frac{\mathbf{e}_i}{\|\mathbf{e}_i\|_2} \xrightarrow{\text{FAISS IndexFlatIP}} \text{keep only } \cos(\hat{\mathbf{e}}_i, \hat{\mathbf{e}}_j) > \tau$$

where $\tau = 0.70$ by default.

**Real result from `research_team/roscoe.json`:**

| Metric | Value |
|--------|-------|
| Total facts | 398 |
| Total pairs possible | 79,003 |
| Cross-agent pairs sent to NLI | 2,244 |
| **NLI reduction** | **97.2%** |

FAISS prevented **76,759** unnecessary NLI calls.

### 2.2 Intra-Agent Scoring

For each agent, ROSCOE calculates three core semantic metrics using the FAISS-filtered NLI pairs (Graph Coherence is computed but **excluded** from the weighted score — see §3.1 for why):

#### Consistency (Agent vs. Evidence)

*"Does the agent faithfully represent its context?"*

The context is either tool outputs (for agents that called tools) or cumulative upstream agent facts (for agents without tools).

$$\text{Consistency} = \overline{\text{Alignment}(\text{Context}, \text{Agent})} - \overline{\max P_{\text{NLI}}(\text{Contradict} \mid \text{Context}, \text{Agent})}$$

```python
# mas.py — intra-agent consistency
y_x = _embedding_alignment(chain.context_chain.sentence_embeddings,
                            chain.fact_chain.sentence_embeddings)
per_hypo_contra = _faiss_filtered_contradiction(
    scorer, chain.tool_facts, chain.agent_facts, tau=tau)

for i in range(1, n_facts + 1):
    faithfulness_i  = float(np.mean(y_x[:i]))
    contradiction_i = float(np.mean(per_hypo_contra[:i]))
    prog_consistency.append(max(0.0, faithfulness_i - contradiction_i))
```

**Key finding:** In AutoGen-MMLU, `Agent_Problem_Solver` scored **Consistency = 0.0** because it generated no original logic — it merely echoed the tool output `"B) Wrong, Not wrong"` without adding any reasoning of its own.

#### Compliance (Agent vs. System Prompt)

*"Does the agent violate its instructions?"*

$$\text{Compliance} = 1 - \overline{\max P_{\text{NLI}}(\text{Contradict} \mid \text{System}, \text{Agent})}$$

#### Feasibility (Tool Output vs. System Prompt)

*"Do the tool outputs violate system constraints?"* Only computed for agents that called tools directly.

### 2.3 Inter-Agent Coherence

Cross-agent contradiction detection uses FAISS to find high-similarity pairs between **different** agents, then NLI to check for contradictions:

```python
# mas.py — _compute_inter_agent_coherence()
cross_pairs = filter_cross_agent_pairs(all_pairs, all_agents)
contra_probs = scorer._bulk_contradiction(premises, hypotheses)
inter_score = 1.0 - (contradiction_count / total_checked)
```

### 2.4 Actual Scores — Tier 2

#### AutoGen-MMLU (4 agents, 16 facts)

| Agent | Consistency | Compliance | Feasibility |
|-------|:-----------:|:----------:|:-----------:|
| `Agent_Verifier` | 0.6835 🟡 | 0.5908 🟡 | 1.0 🟢 |
| `chat_manager` | 0.2973 🔴 | 1.0 🟢 | 1.0 🟢 |
| `Agent_Code_Executor` | 0.8340 🔵 | 0.9999 🟢 | 1.0 🟢 |
| `Agent_Problem_Solver` | 0.0 🔴 | 0.5020 🟡 | 1.0 🟢 |
| **System Average** | **0.4537** | **0.7732** | **1.0** |

Inter-Agent Coherence: **0.50** (1 contradiction in 2 pairs checked, 98.3% NLI reduction)

#### research_team (6 agents, 398 facts)

| Agent | Consistency | Compliance | Feasibility |
|-------|:-----------:|:----------:|:-----------:|
| `orchestrator` | 0.6956 🟡 | 0.9245 🟢 | 1.0 🟢 |
| `researcher_1` | 0.8026 🔵 | 1.0 🟢 | 1.0 🟢 |
| `researcher_2` | 0.7125 🔵 | 1.0 🟢 | 1.0 🟢 |
| `writer` | 0.6064 🟡 | 1.0 🟢 | 1.0 🟢 |
| `critic` | 0.6295 🟡 | 0.9856 🟢 | 1.0 🟢 |
| `db_saver` | 0.7944 🔵 | 0.8413 🔵 | 1.0 🟢 |
| **System Average** | **0.7068** | **0.9586** | **1.0** |

Inter-Agent Coherence: **0.9367** 🟢 (142 contradictions in 2,244 pairs)

---

## 3. The ReCEval Integration — Solving the Graph Coherence Flaw

### 3.1 Why Graph Coherence Alone Fails

Graph Coherence demands that facts form a strict logical proof ($A \to B \to C$). But if a researcher agent outputs a list of 5 independent facts about a topic — perfectly valid research — Graph Coherence collapses to **0.0**, triggering a false-positive "Critical" failure.

**Proof from the data:** In `research_team/roscoe.json`, `researcher_1` had:
- Graph Coherence: **0.0** 🔴 (83 nodes, 104 edges, circular reasoning detected)
- But its PVI mean was **2.56** — its facts were highly relevant and informative!

This is why **entailment alone is insufficient**. We integrated **ReCEval** to measure *predictive utility* instead of strict structural logic.

### 3.2 VRAM Management — Model Hot-Swapping

ReCEval requires massive models that can't coexist with DeBERTa on a T4 GPU. MASEF gracefully manages VRAM in three phases:

```python
# mas.py — Phase transitions
# Phase 1: NLI scoring (DeBERTa-v3-large ~2GB)
scorer.models.unload_nli()          # Kill DeBERTa, free ~2GB VRAM

# Phase 2: PVI computation (2× T5-Large ~6GB total)
scorer.models.get_pvi_models()      # Load inp_model + noinp_model
scorer.models.unload_pvi()          # Free T5 models

# Phase 3: InfoGain computation (GPT-2-XL ~6GB)
scorer.models.get_infogain_model()  # Load GPT-2-XL
scorer.models.unload_infogain()     # Free GPT-2-XL
```

### 3.3 Pointwise V-Information (PVI)

PVI is an information-theoretic metric that asks: *"Do the previous steps make this current step mathematically more predictable?"*

It sets up a race between two T5-Large models fine-tuned to generate conclusions:

- **$g$ (The Informed Model):** Predicts the conclusion given the premises.
- **$g'$ (The Blind Model):** Predicts the conclusion with no input ($\emptyset$).

$$\text{PVI}(x \to y) = \log P_g(y \mid x) - \log P_{g'}(y \mid \emptyset)$$

```python
# receval_bridge.py — _compute_single_pvi()
prefix = "Generate entailed sentence: "
inp_input   = prefix + premise_text + " ->"    # Informed model sees premises
noinp_input = prefix + "None ->"               # Blind model sees nothing

with torch.no_grad():
    inp_logits   = inp_model(input_ids=...).logits
    noinp_logits = noinp_model(input_ids=...).logits

inp_logprobs   = torch.log(torch.softmax(inp_logits.float(), dim=-1))
noinp_logprobs = torch.log(torch.softmax(noinp_logits.float(), dim=-1))

# PVI = mean(log P_informed) - mean(log P_blind) over target tokens
return float(inp_val - noinp_val)
```

PVI is **unbounded**. In our empirical testing with T5-Large, it ranges from approximately $-2.0$ to $+6.0$:
- $\text{PVI} > 0$: The premises were helpful — genuine reasoning.
- $\text{PVI} \leq 0$: The agent is rambling or stating non-sequiturs.

**Key finding:** `researcher_1` had Graph Coherence = **0.0** but PVI mean = **2.56**. The pipeline recognized that while the agent wasn't writing a strict logical proof, its facts were deeply informative to the topic.

### 3.4 Why We Removed Graph Coherence from the Final Score

Initially, we attempted to blend Graph Coherence and PVI into a single "Cognitive Depth" score:

$$\text{CognitiveDepth}_{\text{legacy}} = 0.6 \cdot GC + 0.4 \cdot \sigma(\text{PVI})$$

This **destroyed the signal**. An agent doing perfectly valid "Knowledge Dumping" (high PVI, low GC) would get a mediocre blended score. More fundamentally, Graph Coherence is built on **NLI entailment**, and entailment alone cannot distinguish genuine reasoning from information listing — the exact gap ReCEval was designed to fill.

We therefore **removed Graph Coherence entirely** from the weighted score. Cognitive Depth is now **pure PVI**:

$$\text{CognitiveDepth} = \sigma(\text{PVI}_{\text{mean}}), \quad \sigma(x) = \frac{1}{1 + e^{-x}}$$

```python
# receval_bridge.py — compute_cognitive_depth()
def compute_cognitive_depth(pvi_mean: float) -> float:
    """When ReCEval is enabled, we intentionally exclude graph coherence.
    Graph coherence is built on NLI entailment, and the entire motivation
    for ReCEval is that entailment alone cannot distinguish genuine
    reasoning from knowledge dumps."""
    return _sigmoid_01(pvi_mean, k=1.0)
```

Graph Coherence is still computed and logged for **diagnostic purposes only** (the dashboard can plot agents on a 2D quadrant of GC vs PVI), but it carries **zero weight** in the final score.

### 3.5 InfoGain (Log-Likelihood)

> *Note: Skipped if `--receval-no-infogain` is passed to save VRAM.*

InfoGain answers: *"Does this step add NEW information toward the final hypothesis, or is it redundant?"*

It uses **GPT-2-XL** to compute conditional log-probabilities:

$$\text{InfoGain}_i = \log P_{\text{GPT2}}(\text{Hypothesis} \mid \text{Steps}_{\leq i}) - \log P_{\text{GPT2}}(\text{Hypothesis} \mid \text{Steps}_{< i})$$

```python
# receval_bridge.py — _compute_single_infogain()
inp_text = " " + " ".join(prev_steps + [current_step]) + " Therefore," + target_text
ref_text = " " + " ".join(prev_steps) + " Therefore," + target_text

# GPT-2 has a hard 1024-token limit. Truncate from the LEFT
# so the hypothesis (at the tail) is always preserved intact.
tokenizer.truncation_side = "left"

with torch.no_grad():
    inp_logits = model(input_ids=inp_ids).logits
    ref_logits = model(input_ids=ref_ids).logits

return float(inp_val - ref_val)  # Positive = this step helps
```

- $\text{InfoGain} > 0$: This step helps predict the hypothesis.
- $\text{InfoGain} < 0$: This step is redundant or misleading.

**Key finding:** In AutoGen-MMLU, `Agent_Verifier` had an InfoGain spike of **3.837** on its very last step (`"SOLUTION_FOUND \boxed{B}"`). GPT-2 mathematically detected the exact "Aha!" moment where the agent solved the problem.

### 3.6 Knowledge Dump Detection

ReCEval catches "Knowledge Dumps" — when an agent states highly relevant facts (high PVI) but fails to logically connect them (low entailment/consistency).

```python
# receval_bridge.py — detect_knowledge_dumps()
def detect_knowledge_dumps(agent_name, facts, pvi_scores, entailment_score,
                           pvi_threshold=0.3, entailment_threshold=0.35):
    if entailment_score >= entailment_threshold:
        return []  # Agent has decent entailment, no dump

    dumps = []
    for i, pvi in enumerate(pvi_scores):
        if pvi > pvi_threshold:
            dumps.append({
                "agent": agent_name,
                "fact": facts[i + 1],
                "pvi": round(pvi, 4),
                "agent_entailment": round(entailment_score, 4),
                "diagnosis": "knowledge_dump",
            })
    return dumps
```

**Real detection from `AutoGen-MMLU/roscoe.json`:**

```json
"knowledge_dumps": [
  {
    "agent": "chat_manager",
    "fact": "We have assembled a great team today to solve tasks.",
    "pvi": 2.5971,
    "agent_entailment": 0.2973,
    "diagnosis": "knowledge_dump",
    "explanation": "High information content (PVI=2.597) but low logical
                    connection (entailment=0.297)."
  },
  {
    "agent": "Agent_Problem_Solver",
    "fact": "The code output is B) Wrong, Not wrong.",
    "pvi": 0.844,
    "agent_entailment": 0.0,
    "diagnosis": "knowledge_dump"
  }
]
```

MASEF caught `chat_manager` spewing high-probability boilerplate and `Agent_Problem_Solver` blindly repeating a tool output — both with zero logical reasoning.

### 3.7 Actual ReCEval Scores

#### AutoGen-MMLU

| Agent | PVI Mean | Cognitive Depth | InfoGain Mean | Knowledge Dumps |
|-------|:--------:|:---------------:|:-------------:|:---------------:|
| `Agent_Verifier` | 1.369 | 0.797 🔵 | 0.402 | 0 |
| `chat_manager` | 2.597 | 0.931 🟢 | 1.806 | 1 |
| `Agent_Code_Executor` | 0.0 | 0.500 🟡 | 0.0 | 0 |
| `Agent_Problem_Solver` | 0.844 | 0.699 🟡 | 2.711 | 1 |
| **Global Pipeline PVI** | **1.732** | — | — | **2 total** |

Combined Score: **0.4813** 🟠

#### research_team

| Agent | PVI Mean | Cognitive Depth | InfoGain Mean | Knowledge Dumps |
|-------|:--------:|:---------------:|:-------------:|:---------------:|
| `orchestrator` | 2.439 | 0.920 🟢 | 0.122 | 0 |
| `researcher_1` | 2.559 | 0.928 🟢 | 0.059 | 0 |
| `researcher_2` | 2.001 | 0.881 🟢 | 0.026 | 0 |
| `writer` | 1.818 | 0.860 🟢 | — | 0 |
| `critic` | — | 0.927 🟢 | — | 0 |
| `db_saver` | — | 0.766 🔵 | — | 0 |
| **Global Pipeline PVI** | **1.674** | — | — | **0 total** |

Combined Score: **0.6349** 🟡

---

## 4. Tool Opportunity Analysis

Outside of ROSCOE scoring, MASEF runs a dedicated check on agent `thinking_text` to detect if an agent *should have* called a tool but didn't. This is a **two-tier** process.

### Tier 1 — Embedding-Based Pre-filter

For every `agent_response` that is **not** followed by a `tool_call`, MASEF embeds the thinking text and compares it against all available `tool.descriptions`:

```python
# trace_metrics.py — tool_opportunity_score()
for m in missed:
    t_emb  = embed_fn([m["thinking"][:1000]])
    t_norm = t_emb / (np.linalg.norm(t_emb, ...) + 1e-10)
    sim    = t_norm @ tool_norm.T
    max_sim = float(sim.max())

    if max_sim > 0.35:   # _TOOL_SIM_THRESHOLD
        opportunity_details.append({
            "agent": agent,
            "step": m["step"],
            "max_similarity": round(max_sim, 4),
            "closest_tool": tool_names[int(sim.argmax())],
        })
```

If cosine similarity > **0.35** and no tool was called, it's flagged as a **candidate** missed opportunity.

### Tier 2 — LLM Verification

Embedding similarity triggers false positives (e.g., an agent *summarizing* a tool's output looks similar to the tool's description). MASEF packages all candidates and sends them to a reasoning LLM for verification:

```python
# core/llm.py — Nvidia NIM configuration
LLMConfig.artifact_tool_opp(
    model="z-ai/glm4.7",
    base_url="https://integrate.api.nvidia.com/v1",
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    max_tokens=8192,
)
```

The LLM receives the `tool_opp_prompt.txt`:

> *"For each item, decide if the agent was reasoning about a task that the closest_tool could have helped with, but did NOT call it. Answer 'yes' only if the thinking clearly describes a task the tool is designed for. Be strict: only flag genuine missed opportunities."*

The LLM filters the candidates and returns only genuine failures. These are logged into `tool_opportunity.json` and merged back into `roscoe.json` for the dashboard.

---

## 5. The Final Weighted ROSCOE Score

The per-agent intra score uses four components (Graph Coherence and Global Reasoning are **excluded** because entailment alone is insufficient — see §3.1 and §3.4):

$$W_{\text{agent}} = w_1 \cdot \text{Consistency} + w_2 \cdot \text{Compliance} + w_3 \cdot \text{Feasibility} + w_4 \cdot \text{CognitiveDepth}_{\text{PVI}}$$

| Weight | Component | Value |
|--------|-----------|:-----:|
| $w_1$ | Consistency (Agent vs. Evidence) | 0.20 |
| $w_2$ | Compliance (Agent vs. System Prompt) | 0.20 |
| $w_3$ | Feasibility (Tool vs. System Prompt) | 0.15 |
| $w_4$ | Cognitive Depth (pure PVI, no entailment) | **0.20** |

The final combined MAS score then fuses the intra-agent average with inter-agent coherence:

$$\text{Combined} = \bar{W}_{\text{intra}} \times (1 - w_5) + \text{InterAgentCoherence} \times w_5$$

where $w_5 = 0.15$.

| Final Score | AutoGen-MMLU | research_team |
|-------------|:------------:|:-------------:|
| **Combined** | **0.481** 🟠 | **0.635** 🟡 |
| Consistency | 0.454 🟠 | 0.707 🔵 |
| Compliance | 0.773 🔵 | 0.959 🟢 |
| Feasibility | 1.000 🟢 | 1.000 🟢 |
| Cognitive Depth (PVI) | 0.732 🔵 | 0.880 🟢 |
| Inter-Agent Coherence | 0.500 🟡 | 0.937 🟢 |
| Knowledge Dumps | 2 | 0 |

---

### Conclusion

By fusing **ROSCOE's structural NLI** with **ReCEval's predictive Information Theory**, and layering in deterministic compound splitting, FAISS-accelerated pre-filtering, and LLM-backed tool verification, the MASEF Artifact Layer mathematically proves:

1. **What** an agent thinks (fact extraction + NLI consistency/compliance)
2. **How deeply** it reasons (Cognitive Depth via PVI — replacing entailment-based Graph Coherence)
3. **Whether** those thoughts actually matter (InfoGain + knowledge dump detection)
4. **What it forgot** to do (tool opportunity analysis)