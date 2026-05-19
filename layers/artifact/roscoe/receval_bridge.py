"""ReCEval Bridge — Native PVI & InfoGain computation for ROSCOE
==============================================================
Computes ReCEval's information-theoretic metrics directly on ROSCOE's
native AgentFactChain structures, without the JSONL tree intermediary.

Metrics:
  - PVI (Pointwise V-Information): measures how much premises inform
    a conclusion beyond a no-input baseline.  Positive = useful info.
  - InfoGain: measures how much a reasoning step increases the
    language model's confidence in the hypothesis.
  - Reasoning Depth: information-theoretic reasoning quality score
    derived from PVI (cognitive work) and optionally InfoGain
    (goal progression).  Replaces the old entailment-based
    graph coherence metric.
  - Knowledge Dump Detection: flags facts with high PVI but low
    entailment (information present but not logically connected).

VRAM lifecycle:
  This module expects the caller (mas.py) to manage model loading/unloading.
  It receives a ModelManager instance and calls get_pvi_models() or
  get_infogain_model() — the caller is responsible for unloading NLI
  beforehand and unloading PVI/InfoGain afterward.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  PVI computation (adapted from receval/run_receval_artifact.py)
# ---------------------------------------------------------------------------

def _compute_single_pvi(
    inp_model, inp_tokenizer,
    noinp_model, noinp_tokenizer,
    premise_text: str,
    conclusion_text: str,
    device: torch.device,
) -> float:
    """Compute PVI for a single (premises, conclusion) pair.

    PVI = log P(conclusion | premises) - log P(conclusion | no input)

    Positive PVI means the premises provide useful information for
    predicting the conclusion.
    """
    max_input_length = 512
    max_target_length = 64
    padding = "max_length"
    pad_token = "<pad>"
    prefix = "Generate entailed sentence: "

    parent_text = premise_text + " ->"
    child_text = " " + conclusion_text

    # Tokenize for inp_model (with premises)
    inp_input = prefix + parent_text
    inp_enc = inp_tokenizer(
        inp_input, max_length=max_input_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    target_with_pad = pad_token + child_text
    inp_labels = inp_tokenizer(
        text_target=target_with_pad, max_length=max_target_length,
        padding=padding, truncation=True, return_tensors="pt"
    )
    inp_enc["decoder_input_ids"] = inp_labels["input_ids"]
    inp_enc["decoder_attention_mask"] = inp_labels["attention_mask"]

    # Tokenize for noinp_model (no premises)
    noinp_input = prefix + "None ->"
    noinp_enc = noinp_tokenizer(
        noinp_input, max_length=max_input_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    noinp_labels = noinp_tokenizer(
        text_target=target_with_pad, max_length=max_target_length,
        padding=padding, truncation=True, return_tensors="pt"
    )
    noinp_enc["decoder_input_ids"] = noinp_labels["input_ids"]
    noinp_enc["decoder_attention_mask"] = noinp_labels["attention_mask"]

    # Forward pass
    with torch.no_grad():
        inp_logits = inp_model(
            input_ids=inp_enc["input_ids"].to(device),
            attention_mask=inp_enc["attention_mask"].to(device),
            decoder_input_ids=inp_enc["decoder_input_ids"].to(device),
            decoder_attention_mask=inp_enc["decoder_attention_mask"].to(device),
        ).logits
        noinp_logits = noinp_model(
            input_ids=noinp_enc["input_ids"].to(device),
            attention_mask=noinp_enc["attention_mask"].to(device),
            decoder_input_ids=noinp_enc["decoder_input_ids"].to(device),
            decoder_attention_mask=noinp_enc["decoder_attention_mask"].to(device),
        ).logits

    # Compute log probabilities
    inp_logprobs = torch.log(torch.softmax(inp_logits.float(), dim=-1))
    noinp_logprobs = torch.log(torch.softmax(noinp_logits.float(), dim=-1))

    # Get label token ids for the target
    label_ids = inp_tokenizer(conclusion_text, max_length=max_target_length).input_ids
    label_ids = label_ids[:-1]  # remove EOS
    if not label_ids:
        return 0.0

    vocab = inp_logprobs.shape[-1]
    loc = F.one_hot(torch.tensor(label_ids), num_classes=vocab).numpy().astype(bool)

    inp_row = inp_logprobs[0, :len(label_ids), :].detach().cpu().numpy()
    noinp_row = noinp_logprobs[0, :len(label_ids), :].detach().cpu().numpy()

    min_len = min(len(label_ids), inp_row.shape[0], noinp_row.shape[0], loc.shape[0])
    if min_len == 0:
        return 0.0

    inp_val = np.sum(inp_row[:min_len], where=loc[:min_len]) / min_len
    noinp_val = np.sum(noinp_row[:min_len], where=loc[:min_len]) / min_len

    return float(inp_val - noinp_val)


def compute_pvi_chain(
    models: Any,
    facts: List[str],
) -> Dict[str, Any]:
    """Compute step-by-step PVI across a fact chain.

    For each fact_i, computes PVI(facts[0:i], fact_i) — how much the
    preceding facts inform the current one beyond a no-input baseline.

    Args:
        models: ROSCOE ModelManager instance (must have PVI models loaded).
        facts: Ordered list of fact strings.

    Returns:
        {
            "pvi_scores": [float, ...],   # per-step PVI values
            "pvi_mean": float,            # mean PVI across steps
            "pvi_min": float,             # minimum PVI (worst step)
            "num_steps": int,
        }
    """
    if len(facts) < 2:
        return {
            "pvi_scores": [],
            "pvi_mean": 0.0,
            "pvi_min": 0.0,
            "num_steps": len(facts),
        }

    inp_model, inp_tok, noinp_model, noinp_tok = models.get_pvi_models()
    device = models.device
    pvi_scores = []

    for i in range(1, len(facts)):
        # Premises: all facts before this one
        premise_text = " & ".join(facts[:i])
        conclusion_text = facts[i]

        try:
            pvi = _compute_single_pvi(
                inp_model, inp_tok,
                noinp_model, noinp_tok,
                premise_text, conclusion_text,
                device,
            )
            pvi_scores.append(round(pvi, 6))
        except Exception as e:
            print(f"        [WARN] PVI failed on step {i}: {e}")
            pvi_scores.append(0.0)

    return {
        "pvi_scores": pvi_scores,
        "pvi_mean": round(float(np.mean(pvi_scores)), 6) if pvi_scores else 0.0,
        "pvi_min": round(float(min(pvi_scores)), 6) if pvi_scores else 0.0,
        "num_steps": len(pvi_scores),
    }


# ---------------------------------------------------------------------------
#  InfoGain computation (adapted from receval/run_receval_artifact.py)
# ---------------------------------------------------------------------------

def _compute_single_infogain(
    model, tokenizer,
    prev_steps: List[str],
    current_step: str,
    hypothesis: str,
    device: torch.device,
) -> float:
    """Compute information gain for a single reasoning step.

    InfoGain = log P(hypothesis | prev_steps + current_step)
             - log P(hypothesis | prev_steps only)

    Positive = this step helps predict the hypothesis.
    Negative = this step is redundant or misleading.
    """
    target_text = " " + hypothesis
    inp_text = " " + " ".join(prev_steps + [current_step]) + " Therefore," + target_text
    if prev_steps:
        ref_text = " " + " ".join(prev_steps) + " Therefore," + target_text
    else:
        ref_text = " Therefore," + target_text

    labels = tokenizer(target_text).input_ids

    # GPT-2 has a hard 1024-token positional limit.  Truncate from the LEFT
    # so the hypothesis (at the tail) is always preserved intact.
    orig_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    inp_ids = tokenizer(inp_text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(device)
    ref_ids = tokenizer(ref_text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(device)
    tokenizer.truncation_side = orig_side

    with torch.no_grad():
        inp_logits = model(input_ids=inp_ids).logits.detach().cpu().float()
        ref_logits = model(input_ids=ref_ids).logits.detach().cpu().float()

    inp_lp = torch.log(torch.softmax(inp_logits, dim=-1))
    ref_lp = torch.log(torch.softmax(ref_logits, dim=-1))

    vocab = inp_lp.shape[-1]
    label_oh = F.one_hot(torch.tensor(labels), num_classes=vocab).numpy().astype(bool)

    inp_slice = inp_lp[0, -len(labels) - 1:-1, :].numpy()
    ref_slice = ref_lp[0, -len(labels) - 1:-1, :].numpy()

    min_len = min(len(labels), inp_slice.shape[0], ref_slice.shape[0], label_oh.shape[0])
    if min_len == 0:
        return 0.0

    inp_val = np.sum(inp_slice[:min_len], where=label_oh[:min_len]) / min_len
    ref_val = np.sum(ref_slice[:min_len], where=label_oh[:min_len]) / min_len

    return float(inp_val - ref_val)


def compute_infogain_chain(
    models: Any,
    facts: List[str],
    hypothesis: str,
) -> Dict[str, Any]:
    """Compute step-by-step information gain across a fact chain.

    For each fact_i, computes InfoGain(facts[0:i], fact_i, hypothesis).

    Args:
        models: ROSCOE ModelManager instance (must have InfoGain model loaded).
        facts: Ordered list of fact strings.
        hypothesis: The target conclusion/output to measure against.

    Returns:
        {
            "infogain_scores": [float, ...],
            "infogain_mean": float,
            "infogain_min": float,
            "positive_steps": int,   # steps with positive info gain
            "negative_steps": int,   # steps with negative info gain (redundant)
            "num_steps": int,
        }
    """
    if len(facts) < 2 or not hypothesis:
        return {
            "infogain_scores": [],
            "infogain_mean": 0.0,
            "infogain_min": 0.0,
            "positive_steps": 0,
            "negative_steps": 0,
            "num_steps": 0,
        }

    model, tokenizer = models.get_infogain_model()
    device = models.device
    ig_scores = []

    # Truncate hypothesis for GPT-2 context window
    hyp_truncated = hypothesis[:300] if len(hypothesis) > 300 else hypothesis

    for i in range(len(facts)):
        prev = facts[:i]
        current = facts[i]

        try:
            ig = _compute_single_infogain(
                model, tokenizer,
                prev, current,
                hyp_truncated, device,
            )
            ig_scores.append(round(ig, 6))
        except Exception as e:
            print(f"        [WARN] InfoGain failed on step {i}: {e}")
            ig_scores.append(0.0)

    positive = sum(1 for s in ig_scores if s > 0)
    negative = sum(1 for s in ig_scores if s < 0)

    return {
        "infogain_scores": ig_scores,
        "infogain_mean": round(float(np.mean(ig_scores)), 6) if ig_scores else 0.0,
        "infogain_min": round(float(min(ig_scores)), 6) if ig_scores else 0.0,
        "positive_steps": positive,
        "negative_steps": negative,
        "num_steps": len(ig_scores),
    }


# ---------------------------------------------------------------------------
#  Reasoning Depth — pure information-theoretic reasoning score
# ---------------------------------------------------------------------------

def _sigmoid_01(x: float, k: float = 1.0) -> float:
    """Map x ∈ (-∞, +∞) → (0, 1) using a scaled sigmoid."""
    return float(1.0 / (1.0 + np.exp(-k * x)))


def compute_reasoning_depth(
    pvi_mean: float,
    infogain_mean: Optional[float] = None,
) -> float:
    """Compute reasoning depth from PVI and optionally InfoGain.

    This is the primary reasoning quality metric (w4) in the MAS
    scoring pipeline.  It is purely information-theoretic:

    - PVI (T5) measures cognitive work: how much the premises
      reduce uncertainty about the next reasoning step.
    - InfoGain (GPT-2) measures goal progression: how much each
      step increases confidence in the final hypothesis.

    When InfoGain is available:
        reasoning_depth = 0.6 * σ(pvi_mean) + 0.4 * σ(infogain_mean)

    When InfoGain is not available (T4 mode, or --receval without
    --receval-infogain):
        reasoning_depth = σ(pvi_mean)

    Args:
        pvi_mean: Mean PVI across the chain (can be negative).
        infogain_mean: Mean InfoGain across the chain (can be negative).
                       None if InfoGain was not computed.

    Returns:
        Score ∈ [0, 1]. Mapped via sigmoid since PVI/InfoGain are unbounded.
    """
    pvi_score = _sigmoid_01(pvi_mean, k=1.0)
    if infogain_mean is not None:
        ig_score = _sigmoid_01(infogain_mean, k=1.0)
        return 0.6 * pvi_score + 0.4 * ig_score
    return pvi_score


# Keep legacy alias for backward compatibility
compute_cognitive_depth = compute_reasoning_depth


# ---------------------------------------------------------------------------
#  Knowledge Dump Detection
# ---------------------------------------------------------------------------

def detect_knowledge_dumps(
    agent_name: str,
    facts: List[str],
    pvi_scores: List[str],
    entailment_score: float,
    pvi_threshold: float = 0.3,
    entailment_threshold: float = 0.35,
) -> List[Dict[str, Any]]:
    """Flag facts that are "knowledge dumps" — high information content
    (high PVI) but poor logical connection to the reasoning chain
    (low entailment).

    This heuristic was identified in the ReCEval paper analysis: NLI
    entailment alone cannot distinguish genuine reasoning from agents
    that dump large amounts of factual information without connecting
    it logically.

    Args:
        agent_name: Name of the agent.
        facts: The fact chain.
        pvi_scores: Per-step PVI values (length = len(facts) - 1).
        entailment_score: ROSCOE's overall entailment/consistency score for this agent.
        pvi_threshold: PVI above this = "high information content".
        entailment_threshold: Entailment below this = "poor logical connection".

    Returns:
        List of flagged facts with diagnostic info.
    """
    if entailment_score >= entailment_threshold:
        return []  # Agent has decent entailment, no dump detected

    dumps = []
    for i, pvi in enumerate(pvi_scores):
        fact_idx = i + 1  # PVI[0] corresponds to facts[1]
        if pvi > pvi_threshold:
            dumps.append({
                "agent": agent_name,
                "fact_idx": fact_idx,
                "fact": facts[fact_idx] if fact_idx < len(facts) else "",
                "pvi": round(pvi, 4),
                "agent_entailment": round(entailment_score, 4),
                "diagnosis": "knowledge_dump",
                "explanation": (
                    f"High information content (PVI={pvi:.3f}) but low logical "
                    f"connection (entailment={entailment_score:.3f}). The agent "
                    f"is dumping facts without reasoning through them."
                ),
            })

    return dumps


# ---------------------------------------------------------------------------
#  Orchestrator: compute all ReCEval metrics for one agent
# ---------------------------------------------------------------------------

def compute_receval_for_agent(
    models: Any,
    chain: Any,  # AgentFactChain
    hypothesis: str = "",
    compute_infogain: bool = True,
) -> Dict[str, Any]:
    """Compute all ReCEval metrics for a single agent's fact chain.

    This is called from mas.py after NLI models have been unloaded
    and PVI models have been loaded.

    Args:
        models: ROSCOE ModelManager with PVI models loaded.
        chain: AgentFactChain instance.
        hypothesis: Agent's output text (for InfoGain computation).
        compute_infogain: Whether to compute InfoGain (requires GPT-2-XL).

    Returns:
        Dict with domain_pvi, meta_pvi, infogain, and diagnostics.
    """
    result = {}

    # Domain PVI
    if chain.domain_facts and len(chain.domain_facts) >= 2:
        result["domain_pvi"] = compute_pvi_chain(models, chain.domain_facts)
    else:
        result["domain_pvi"] = {"pvi_scores": [], "pvi_mean": 0.0, "pvi_min": 0.0, "num_steps": 0}

    # Meta PVI
    if chain.meta_facts and len(chain.meta_facts) >= 2:
        result["meta_pvi"] = compute_pvi_chain(models, chain.meta_facts)
    else:
        result["meta_pvi"] = {"pvi_scores": [], "pvi_mean": 0.0, "pvi_min": 0.0, "num_steps": 0}

    # Full chain PVI (domain + meta combined, chronological order)
    if chain.agent_facts and len(chain.agent_facts) >= 2:
        result["full_pvi"] = compute_pvi_chain(models, chain.agent_facts)
    else:
        result["full_pvi"] = {"pvi_scores": [], "pvi_mean": 0.0, "pvi_min": 0.0, "num_steps": 0}

    return result


def compute_global_pipeline_pvi(
    models: Any,
    all_facts_chronological: List[str],
) -> Dict[str, Any]:
    """Compute PVI across the entire MAS pipeline chronologically.

    This is the only way to detect cross-agent reasoning gaps (e.g., when
    a Critic agent completely ignores the previous agent's logic).

    Args:
        models: ROSCOE ModelManager with PVI models loaded.
        all_facts_chronological: All agent facts in pipeline order.

    Returns:
        PVI chain result for the global pipeline.
    """
    if len(all_facts_chronological) < 2:
        return {"pvi_scores": [], "pvi_mean": 0.0, "pvi_min": 0.0, "num_steps": 0}

    return compute_pvi_chain(models, all_facts_chronological)
