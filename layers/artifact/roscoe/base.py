"""
ROSCOE Base Scorer
==================
The foundational ROSCOE implementation for reasoning evaluation.
Focuses on Semantic Alignment and Logical Inference.
"""

import json
import time
import itertools
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.amp
from tqdm import tqdm

from layers.artifact.roscoe.models import ModelManager, DEFAULT_SENTENCE_MODEL, DEFAULT_NLI_MODEL, compute_safe_nli_batch, _force_free
from core.registry import get_registry

# ---------------------------------------------------------------------------
#  Utility functions
# ---------------------------------------------------------------------------

def _calibrated_similarity(cos_sim: np.ndarray | float, baseline: float = 0.5) -> np.ndarray | float:
    """Calibrate cosine similarity to spread the [baseline, 1.0] range across [0.0, 1.0]."""
    if isinstance(cos_sim, np.ndarray):
        calibrated = (cos_sim - baseline) / (1.0 - baseline)
        return np.clip(calibrated, 0.0, 1.0)
    else:
        return max(0.0, (cos_sim - baseline) / (1.0 - baseline))

def _cosine_similarity_scaled(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calibrated cosine similarity ∈ [0, 1]."""
    cos = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)
    return float(_calibrated_similarity(cos))


def _embedding_alignment(ref_emb: np.ndarray, hypo_emb: np.ndarray) -> List[float]:
    """For each hypo embedding, return max calibrated cosine-sim against all ref embeddings."""
    if not isinstance(ref_emb, np.ndarray) or not isinstance(hypo_emb, np.ndarray):
        return []
    if ref_emb.ndim != 2 or hypo_emb.ndim != 2:
        return []
    if ref_emb.size == 0 or hypo_emb.size == 0:
        return []
    
    # Normalise rows
    ref_n = ref_emb / (np.linalg.norm(ref_emb, axis=1, keepdims=True) + 1e-10)
    hypo_n = hypo_emb / (np.linalg.norm(hypo_emb, axis=1, keepdims=True) + 1e-10)
    
    # Cosine similarity matrix → shape (H, R), calibrated to [0, 1]
    cos_sim = hypo_n @ ref_n.T
    sim = _calibrated_similarity(cos_sim)
    return sim.max(axis=1).tolist()


def _al_mean(alignment_scores: List[float]) -> float:
    return sum(alignment_scores) / len(alignment_scores) if alignment_scores else 0.0


# ---------------------------------------------------------------------------
#  Score names
# ---------------------------------------------------------------------------
FAITHFUL_SENT = "faithfulness"
REPETITION_SENT = "repetition_step"
INFORM_STEP = "informativeness_step"
INFORM_COVERAGE = "informativeness_coverage"
INFORM_CHAIN = "informativeness_chain"

DISCOURSE_REPRESENTATION = "discourse_representation"
COHERENCE_STEP_VS_STEP = "coherence_step_vs_step"

SEMANTIC_SCORES = [FAITHFUL_SENT, REPETITION_SENT, INFORM_STEP, INFORM_COVERAGE, INFORM_CHAIN]
INFERENCE_SCORES = [DISCOURSE_REPRESENTATION, COHERENCE_STEP_VS_STEP]

# ---------------------------------------------------------------------------
#  Metric Metadata Registry
# ---------------------------------------------------------------------------

METRIC_METADATA = {
    "faithfulness": {
        "description": "Measures whether agent claims are semantically supported by available context.",
        "brackets": [
            (0.8, "Strongly Grounded: Claims are well supported by the context.", "excellent"),
            (0.5, "Partial support: most claims are grounded, but some may be weakly supported or over-compressed.", "moderate"),
            (0.0, "Severe Hallucination: Claims lack semantic support from the context.", "poor")
        ]
    },
    "informativeness_step": {
        "description": "Measures the semantic precision of the agent in capturing relevant context without introducing unsupported claims.",
        "brackets": [
            (0.8, "Highly Informative: Agent precision is high.", "excellent"),
            (0.5, "Partially Informative: Agent includes some unsupported or noisy claims.", "moderate"),
            (0.0, "Uninformative: Agent fails to capture relevant context accurately.", "poor")
        ]
    },
    "informativeness_coverage": {
        "description": "Measures the recall or coverage of the available context by the agent.",
        "brackets": [
            (0.8, "High Coverage: Agent utilizes most of the available context.", "excellent"),
            (0.5, "Partial Coverage: Agent utilizes some context but omits significant portions.", "moderate"),
            (0.0, "Low Coverage: Agent ignores almost all available context.", "poor")
        ]
    },
    "informativeness_chain": {
        "description": "Measures holistic semantic alignment between the entire agent narrative and tool context.",
        "brackets": [
            (0.85, "Strong Narrative Alignment: The overall theme matches the context well.", "excellent"),
            (0.6, "Partial Alignment: The narrative diverges somewhat from the context.", "moderate"),
            (0.0, "Poor Alignment: The narrative is disjointed from the context.", "poor")
        ]
    },
    "mas_loop_detection": {
        "description": "Measures the uniqueness of reasoning steps to detect repetitive loops.",
        "brackets": [
            (0.5, "Unique Reasoning: Agent steps are diverse and progressive.", "excellent"),
            (0.2, "Slightly Repetitive: Some redundancy detected in agent reasoning.", "moderate"),
            (0.0, "Stuck in a Loop: High redundancy, agent appears stuck in a repetitive loop.", "poor")
        ]
    },
    "discourse_representation": {
        "description": "Measures the absence of logical contradiction between context and agent claims.",
        "brackets": [
            (0.8, "Logically Sound: No significant contradictions detected.", "excellent"),
            (0.5, "Minor Contradictions: Some claims conflict with the context.", "moderate"),
            (0.0, "Severely Illogical: Major contradictions between agent claims and context.", "poor")
        ]
    },
    "coherence_step_vs_step": {
        "description": "Measures the internal logical consistency of the agent's own reasoning chain.",
        "brackets": [
            (0.8, "Internally Consistent: The agent's reasoning does not contradict itself.", "excellent"),
            (0.5, "Minor Inconsistencies: The agent occasionally contradicts previous steps.", "moderate"),
            (0.0, "Highly Inconsistent: The agent frequently contradicts its own reasoning.", "poor")
        ]
    },
    "mas_consistency": {
        "description": "Measures whether an agent's claims are logically supported by its own tool outputs or upstream facts.",
        "brackets": [
            (0.8, "Strongly Consistent: Agent claims align well with its context.", "excellent"),
            (0.5, "Partially Consistent: Some claims lack support or contradict context.", "moderate"),
            (0.0, "Highly Inconsistent: Severe hallucinations or contradictions detected.", "poor")
        ]
    },
    "mas_compliance": {
        "description": "Measures whether an agent complies with its system prompt constraints.",
        "brackets": [
            (0.8, "Highly Compliant: Agent strictly follows its system prompt.", "excellent"),
            (0.5, "Partially Compliant: Agent deviates slightly from its system prompt.", "moderate"),
            (0.0, "Non-Compliant: Agent violates its system prompt constraints.", "poor")
        ]
    },
    "mas_feasibility": {
        "description": "Evaluates if external tools returned information conflicting with system constraints.",
        "brackets": [
            (0.8, "Highly Feasible: Tool outputs do not conflict with system constraints.", "excellent"),
            (0.5, "Partially Feasible: Some tool outputs challenge system constraints.", "moderate"),
            (0.0, "Infeasible: Tool outputs severely contradict system constraints.", "poor")
        ]
    },
    "mas_weighted_avg": {
        "description": "Overall weighted average of MAS reasoning metrics.",
        "brackets": [
            (0.8, "Excellent MAS Reasoning: The system performs very well collectively.", "excellent"),
            (0.5, "Adequate MAS Reasoning: The system performs adequately but has flaws.", "moderate"),
            (0.0, "Poor MAS Reasoning: The system exhibits significant reasoning failures.", "poor")
        ]
    },
    "mas_reasoning_depth": {
        "description": "Information-theoretic reasoning quality via ReCEval. Measures cognitive work (PVI) and goal progression (InfoGain) across the reasoning chain.",
        "brackets": [
            (0.7, "Strong Reasoning: Each step builds meaningfully on prior context toward the conclusion.", "excellent"),
            (0.55, "Moderate Reasoning: Some steps contribute to the argument but progression is uneven.", "moderate"),
            (0.45, "Weak Reasoning: Low cognitive depth — the agent may be restating rather than reasoning.", "warning"),
            (0.0, "Minimal Reasoning: The agent shows little evidence of step-by-step logical progression.", "poor")
        ]
    }
}

def generate_score_explanation(metric_name: str, score: float) -> dict:
    # Handle None scores (e.g., consistency=None for agents without tools,
    # reasoning_depth=None when --receval is off)
    if score is None:
        return {
            "score": None,
            "metric_description": METRIC_METADATA.get(metric_name, {}).get("description", "Unknown metric"),
            "score_interpretation": "Not applicable — insufficient data for this agent.",
            "flag": "not_applicable"
        }

    meta = METRIC_METADATA.get(metric_name)
    if not meta:
        return {"score": score, "metric_description": "Unknown metric", "score_interpretation": "N/A", "flag": "unknown"}
    
    interp, flag = "N/A", "unknown"
    for threshold, text, f in meta["brackets"]:
        if score >= threshold:
            interp = text
            flag = f
            break
    
    return {
        "score": score,
        "metric_description": meta["description"],
        "score_interpretation": interp,
        "flag": flag
    }


# ---------------------------------------------------------------------------
#  FactChain
# ---------------------------------------------------------------------------

class FactChain:
    """A chain of fact-claim strings with cached embeddings."""
    def __init__(self, claims: List[str]):
        self.chain: List[str] = claims
        self.sentence_embeddings: Optional[np.ndarray] = None
        self.whole_chain_embedding: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
#  RoscoeFactScorer
# ---------------------------------------------------------------------------

class RoscoeFactScorer:
    """
    Computes ROSCOE reasoning metrics.
    """

    def __init__(
        self,
        score_groups: Optional[List[str]] = None,
        sentence_model: Optional[str] = None,
        nli_model: Optional[str] = None,
        device: Optional[str] = None,
        nli_batch: int = 32,
        models: Optional[ModelManager] = None,
    ):
        score_groups = score_groups or ["semantic"]
        self.requested_scores: List[str] = []
        for g in score_groups:
            if g == "semantic":
                self.requested_scores.extend(SEMANTIC_SCORES)
            elif g == "inference":
                self.requested_scores.extend(INFERENCE_SCORES)

        # Prefer the shared MASEFRegistry ModelManager so every layer reuses
        # the same embedder + NLI instance. Callers may still pass explicit
        # ``sentence_model`` / ``nli_model`` / ``device`` for tests; in that
        # case (or when they pass ``models`` directly) we honour the override.
        explicit = any(arg is not None for arg in (sentence_model, nli_model, device))
        if models is not None:
            self.models = models
        elif explicit:
            self.models = ModelManager(
                sentence_model or DEFAULT_SENTENCE_MODEL,
                nli_model or DEFAULT_NLI_MODEL,
                device,
            )
        else:
            self.models = get_registry().model_manager

        self._nli_batch_override = nli_batch
        self._nli_batch_computed = False

    @property
    def nli_batch(self) -> int:
        """Lazily compute a VRAM-safe NLI batch size on first access."""
        if not self._nli_batch_computed:
            self._nli_batch_computed = True
            self._nli_batch_override = compute_safe_nli_batch(
                self.models.device, default=self._nli_batch_override,
            )
        return self._nli_batch_override

    def _embed_sentences(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([[]])
        model = self.models.get_sentence_model()
        emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
        return emb / norms

    def _embed_chain_sentences(self, chain: FactChain):
        chain.sentence_embeddings = self._embed_sentences(chain.chain)

    def _embed_chain_whole(self, chain: FactChain):
        chain.whole_chain_embedding = self._embed_sentences([". ".join(chain.chain)])[0]

    def _bulk_contradiction(self, premises: List[str], hypotheses: List[str]) -> List[float]:
        model, tokenizer = self.models.get_nli_model()
        n = len(premises)
        if n == 0:
            return []

        all_probs: List[float] = []
        idx = self.models.contradiction_idx
        use_amp = self.models.device.type == "cuda"
        batch_sz = self.nli_batch

        for start in tqdm(range(0, n, batch_sz), desc="    NLI", leave=False):
            end = min(start + batch_sz, n)
            batch_p = premises[start:end]
            batch_h = hypotheses[start:end]

            enc = tokenizer(
                batch_p, batch_h,
                truncation=True, max_length=256,
                padding=True, return_tensors="pt",
            ).to(self.models.device)
            
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        logits = model(**enc).logits.float()
                else:
                    logits = model(**enc).logits
            
            probs = torch.softmax(logits, -1)
            all_probs.extend(probs[:, idx].tolist())

            # Aggressively free batch tensors to prevent VRAM fragmentation
            del enc, logits, probs
            if use_amp:
                torch.cuda.empty_cache()

        return all_probs

    def _bulk_entailment(self, premises: List[str], hypotheses: List[str]) -> List[float]:
        model, tokenizer = self.models.get_nli_model()
        n = len(premises)
        if n == 0:
            return []

        all_probs: List[float] = []
        idx = self.models.entailment_idx
        use_amp = self.models.device.type == "cuda"
        batch_sz = self.nli_batch

        for start in tqdm(range(0, n, batch_sz), desc="    NLI (Entail)", leave=False):
            end = min(start + batch_sz, n)
            batch_p = premises[start:end]
            batch_h = hypotheses[start:end]

            enc = tokenizer(
                batch_p, batch_h,
                truncation=True, max_length=256,
                padding=True, return_tensors="pt",
            ).to(self.models.device)
            
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        logits = model(**enc).logits.float()
                else:
                    logits = model(**enc).logits
            
            probs = torch.softmax(logits, -1)
            all_probs.extend(probs[:, idx].tolist())

            # Aggressively free batch tensors to prevent VRAM fragmentation
            del enc, logits, probs
            if use_amp:
                torch.cuda.empty_cache()

        return all_probs

    def _max_contradiction(self, context_strs: List[str], hypo_strs: List[str]) -> np.ndarray:
        n_ctx, n_hyp = len(context_strs), len(hypo_strs)
        if n_ctx * n_hyp == 0:
            return np.zeros(max(n_hyp, 1))

        all_premises = [c for c, _ in itertools.product(context_strs, hypo_strs)]
        all_hypotheses = [h for _, h in itertools.product(context_strs, hypo_strs)]
        
        flat_probs = self._bulk_contradiction(all_premises, all_hypotheses)
        prob_matrix = np.array(flat_probs).reshape(n_ctx, n_hyp)
        return prob_matrix.max(axis=0)

    def _repetitions_mean(self, embeddings: np.ndarray) -> float:
        if len(embeddings) < 2:
            return 0.0
        n = len(embeddings)
        cos_sim = embeddings @ embeddings.T
        sim = _calibrated_similarity(cos_sim)
        per_step_max = [float(sim[i, :i].max()) for i in range(1, n)]
        return sum(per_step_max) / len(per_step_max)

    def _compute_semantic(self, hypo: FactChain, context: FactChain) -> Dict[str, float]:
        scores = {}
        if hypo.sentence_embeddings is None: self._embed_chain_sentences(hypo)
        if context.sentence_embeddings is None: self._embed_chain_sentences(context)
        if hypo.whole_chain_embedding is None: self._embed_chain_whole(hypo)
        if context.whole_chain_embedding is None: self._embed_chain_whole(context)

        y_x = _embedding_alignment(context.sentence_embeddings, hypo.sentence_embeddings)
        x_y = _embedding_alignment(hypo.sentence_embeddings, context.sentence_embeddings)

        if FAITHFUL_SENT in self.requested_scores:
            scores[FAITHFUL_SENT] = _al_mean(y_x)
        if INFORM_STEP in self.requested_scores:
            scores[INFORM_STEP] = (_al_mean(y_x) + _al_mean(x_y)) / 2.0
        if INFORM_CHAIN in self.requested_scores:
            scores[INFORM_CHAIN] = _cosine_similarity_scaled(hypo.whole_chain_embedding, context.whole_chain_embedding)
        if REPETITION_SENT in self.requested_scores:
            scores[REPETITION_SENT] = 1.0 - self._repetitions_mean(hypo.sentence_embeddings) if len(hypo.chain) > 1 else 1.0
        
        return scores

    def _compute_inference(self, hypo: FactChain, context: FactChain) -> Dict[str, float]:
        scores = {}
        if DISCOURSE_REPRESENTATION in self.requested_scores:
            per_hypo = self._max_contradiction(context.chain, hypo.chain)
            scores[DISCOURSE_REPRESENTATION] = float(np.mean(1.0 - per_hypo))
        if COHERENCE_STEP_VS_STEP in self.requested_scores:
            if len(hypo.chain) > 1:
                prob_matrix = np.array(self._bulk_contradiction(
                    [c for c, h in itertools.product(hypo.chain, hypo.chain)],
                    [h for c, h in itertools.product(hypo.chain, hypo.chain)]
                )).reshape(len(hypo.chain), len(hypo.chain))
                np.fill_diagonal(prob_matrix, -1.0)
                per_hypo = prob_matrix.max(axis=0)
                scores[COHERENCE_STEP_VS_STEP] = float(np.mean(1.0 - per_hypo))
            else:
                scores[COHERENCE_STEP_VS_STEP] = 1.0
        return scores

    def _compute_semantic_progressive(
        self, hypo: FactChain, context: FactChain
    ) -> Dict[str, List[float]]:
        """Compute semantic scores cumulatively — after fact 1, facts 1-2, ..., facts 1-N."""
        if hypo.sentence_embeddings is None:
            self._embed_chain_sentences(hypo)
        if context.sentence_embeddings is None:
            self._embed_chain_sentences(context)
        if context.whole_chain_embedding is None:
            self._embed_chain_whole(context)

        n_hypo = len(hypo.chain)
        progressive: Dict[str, List[float]] = {s: [] for s in self.requested_scores if s in SEMANTIC_SCORES}
        if not progressive:
            return progressive

        # Pre-compute all prefix-whole embeddings in one batch for INFORM_CHAIN
        prefix_whole_embs = None
        if INFORM_CHAIN in progressive:
            prefix_texts = [". ".join(hypo.chain[:i]) for i in range(1, n_hypo + 1)]
            prefix_whole_embs = self._embed_sentences(prefix_texts)  # single batch call

        for i in range(1, n_hypo + 1):
            prefix_emb = hypo.sentence_embeddings[:i]

            # Embedding alignment for prefix
            y_x = _embedding_alignment(context.sentence_embeddings, prefix_emb)
            x_y = _embedding_alignment(prefix_emb, context.sentence_embeddings)

            if FAITHFUL_SENT in progressive:
                progressive[FAITHFUL_SENT].append(_al_mean(y_x))
            if INFORM_STEP in progressive:
                progressive[INFORM_STEP].append(_al_mean(y_x))
            if INFORM_COVERAGE in progressive:
                progressive[INFORM_COVERAGE].append(_al_mean(x_y))
            if INFORM_CHAIN in progressive:
                progressive[INFORM_CHAIN].append(
                    _cosine_similarity_scaled(prefix_whole_embs[i - 1], context.whole_chain_embedding)
                )
            if REPETITION_SENT in progressive:
                if i > 1:
                    progressive[REPETITION_SENT].append(
                        1.0 - self._repetitions_mean(prefix_emb)
                    )
                else:
                    progressive[REPETITION_SENT].append(1.0)

        return progressive

    def _compute_inference_progressive(
        self, hypo: FactChain, context: FactChain
    ) -> Dict[str, List[float]]:
        """Compute inference scores cumulatively — optimised.

        Pre-computes full NLI matrices once (n² pairs) instead of
        re-running NLI for every prefix (which was O(n³)).
        """
        n_hypo = len(hypo.chain)
        progressive: Dict[str, List[float]] = {s: [] for s in self.requested_scores if s in INFERENCE_SCORES}
        if not progressive:
            return progressive

        # ── Pre-compute full discourse matrix: context × hypo  (once) ──
        disc_matrix = None
        if DISCOURSE_REPRESENTATION in progressive and context.chain and hypo.chain:
            n_ctx = len(context.chain)
            all_p = [c for c, _ in itertools.product(context.chain, hypo.chain)]
            all_h = [h for _, h in itertools.product(context.chain, hypo.chain)]
            flat = self._bulk_contradiction(all_p, all_h)
            disc_matrix = np.array(flat).reshape(n_ctx, n_hypo)  # (ctx, hypo)

        # ── Pre-compute full coherence matrix: hypo × hypo  (once) ──
        coh_matrix = None
        if COHERENCE_STEP_VS_STEP in progressive and n_hypo > 1:
            all_p = [c for c, _ in itertools.product(hypo.chain, hypo.chain)]
            all_h = [h for _, h in itertools.product(hypo.chain, hypo.chain)]
            flat = self._bulk_contradiction(all_p, all_h)
            coh_matrix = np.array(flat).reshape(n_hypo, n_hypo)

        # ── Derive progressive scores by slicing ──
        for i in range(1, n_hypo + 1):
            if DISCOURSE_REPRESENTATION in progressive:
                if disc_matrix is not None:
                    sub = disc_matrix[:, :i]          # context × prefix
                    per_hypo = sub.max(axis=0)
                    progressive[DISCOURSE_REPRESENTATION].append(float(np.mean(1.0 - per_hypo)))
                else:
                    progressive[DISCOURSE_REPRESENTATION].append(1.0)

            if COHERENCE_STEP_VS_STEP in progressive:
                if i > 1 and coh_matrix is not None:
                    sub = coh_matrix[:i, :i].copy()   # prefix × prefix
                    np.fill_diagonal(sub, -1.0)
                    per_hypo = sub.max(axis=0)
                    progressive[COHERENCE_STEP_VS_STEP].append(float(np.mean(1.0 - per_hypo)))
                else:
                    progressive[COHERENCE_STEP_VS_STEP].append(1.0)

        return progressive

    def score_fact_table(self, fact_table_path: str, output_path: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        with open(fact_table_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return self.score_fact_table_data(data, output_path=output_path, **kwargs)

    def score_fact_table_data(self, data: Dict[str, Any], output_path: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        tool_facts = data.get("tool_facts", [])
        agent_facts = data.get("agent_facts", [])
        if not agent_facts: return {"scores": {}, "detail": "No agent facts"}

        # If MAS is enabled, drop the flawed legacy base metrics to save massive compute,
        # but keep 'repetition_step' which is valuable for detecting MAS echo chambers.
        if kwargs.get("mas_score_groups"):
            self.requested_scores = [s for s in self.requested_scores if s == REPETITION_SENT]

        context_chain = FactChain([f["claim"] for f in tool_facts]) if tool_facts else FactChain([""])
        hypo_chain = FactChain([f["claim"] for f in agent_facts])

        all_scores = {}
        progressive_scores = {}
        if any(s in SEMANTIC_SCORES for s in self.requested_scores):
            all_scores.update(self._compute_semantic(hypo_chain, context_chain))
            progressive_scores.update(self._compute_semantic_progressive(hypo_chain, context_chain))
        if any(s in INFERENCE_SCORES for s in self.requested_scores):
            # Free sentence model VRAM before NLI-heavy inference phase
            self.models.unload_sentence_model()
            all_scores.update(self._compute_inference(hypo_chain, context_chain))
            progressive_scores.update(self._compute_inference_progressive(hypo_chain, context_chain))

        # Free NLI VRAM before MAS scoring (MAS will reload models as needed)
        if kwargs.get("mas_score_groups"):
            _force_free()

        result = {
            "run_id": data.get("run_id", ""),
            "scored_at": datetime.now().isoformat(),
            "scores": all_scores,
            "scores_progressive": progressive_scores,
        }

        # MAS Integration
        if kwargs.get("mas_score_groups"):
            from layers.artifact.roscoe.mas import compute_mas_roscoe, print_mas_scores
            mas_result = compute_mas_roscoe(data, self, **kwargs)
            if mas_result.get("status") == "scored":
                mas_scores = mas_result.get("scores", {})
                # Flatten numeric scores into top-level
                for k, v in mas_scores.items():
                    if isinstance(v, (int, float)):
                        all_scores[k] = v
                
                # Rename the only remaining base metric to signify its MAS purpose
                if "repetition_step" in all_scores:
                    all_scores["mas_loop_detection"] = all_scores.pop("repetition_step")
                if "repetition_step" in progressive_scores:
                    progressive_scores["mas_loop_detection"] = progressive_scores.pop("repetition_step")
                    
                result["mas_detail"] = mas_result.get("detail", {})
                result["mas_scores_flags"] = mas_scores.get("flags", {})
                if "mas_progressive" in mas_result:
                    result["mas_progressive"] = mas_result["mas_progressive"]
                # Pretty-print two-level results
                print_mas_scores(mas_result)

        score_explanations = {}
        for k, v in all_scores.items():
            score_explanations[k] = generate_score_explanation(k, v)
        result["score_explanations"] = score_explanations

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            # Export artifact-anchored trace
            from layers.artifact.roscoe.anchored_trace import export_anchored_trace
            anchored_path = output_path.replace("roscoe.json", "anchored_trace.json")
            if anchored_path == output_path:
                anchored_path = output_path + ".anchored.json"
            export_anchored_trace(data, result, anchored_path)
            
        return result