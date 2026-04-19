"""
Information Diversity Score (IDS) — Agent Layer Metric
======================================================

Reference
---------
GEMMAS: Graph-based Evaluation Metrics for Multi-Agent Systems
Lee, Chang, Kwon et al. — EMNLP 2025, arXiv:2507.13190

Overview
--------
IDS answers: *do the agents in this system contribute meaningfully different
reasoning, or are they repeating each other?*

It models agent interactions as a DAG and computes structure-weighted pairwise
diversity across connected agent pairs.

Formulas (Eq. 2–4 from the paper)
----------------------------------
::

    IDS = Σ_{i,j} w_ij · (1 − SStotal[i,j])
          ─────────────────────────────────────
                  Σ_{i,j} w_ij

    w_ij       = max(S_ij, S_ji) + max(T_ij, T_ji)
    SStotal    = λ₁ · SSsyn + λ₂ · SSsem           [λ₁ = λ₂ = 0.5]
    SSsyn      = pairwise cosine similarity of TF-IDF vectors
    SSsem      = pairwise cosine similarity of BERT embeddings
                 (model: all-MiniLM-L6-v2)

S = spatial adjacency matrix  (who communicates with whom directly)
T = temporal adjacency matrix (causal / time-ordered dependencies)

Sum over unique pairs i < j only (upper triangle).
Return 0.0 if no connected pairs exist.

Dependencies
------------
- scikit-learn  (``pip install scikit-learn``)
- sentence-transformers  (``pip install sentence-transformers``)
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
except ImportError:
    TfidfVectorizer = None  # type: ignore
    sklearn_cosine = None   # type: ignore

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore


# ── Module-level model cache (loaded once, reused across calls) ──────────

_EMBEDDING_MODEL: SentenceTransformer | None = None
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def _get_embedding_model() -> "SentenceTransformer":
    """Lazily load and cache the sentence-transformer model."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required for IDS. "
                "pip install sentence-transformers"
            )
        _EMBEDDING_MODEL = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


# ── Matrix construction ──────────────────────────────────────────────────

def _build_adjacency_matrices(
    agents: list[str],
    adjacency_list: dict[str, list[str]],
    communication_edges: list[dict],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Build spatial (S) and temporal (T) adjacency matrices.

    Parameters
    ----------
    agents : list[str]
        Ordered list of agent names.
    adjacency_list : dict[str, list[str]]
        Static communication graph: who *can* talk to whom.
    communication_edges : list[dict]
        Edge records with ``source``, ``target``, ``traversed`` fields.

    Returns
    -------
    S : dict[str, dict[str, int]]
        Spatial adjacency — S[i][j] = 1 if i lists j in adjacency_list.
    T : dict[str, dict[str, int]]
        Temporal adjacency — T[i][j] = 1 if the edge i→j was traversed.
    """
    agent_set = set(agents)

    # S — spatial: from static adjacency_list
    S: dict[str, dict[str, int]] = {a: {b: 0 for b in agents} for a in agents}
    for src, targets in adjacency_list.items():
        if src not in agent_set:
            continue
        for tgt in targets:
            if tgt in agent_set:
                S[src][tgt] = 1

    # T — temporal: from traversed communication edges
    T: dict[str, dict[str, int]] = {a: {b: 0 for b in agents} for a in agents}
    for edge in communication_edges:
        src = edge.get("source", "")
        tgt = edge.get("target", "")
        if edge.get("traversed", False) and src in agent_set and tgt in agent_set:
            T[src][tgt] = 1

    return S, T


# ── Text extraction ──────────────────────────────────────────────────────

import re

# Regex patterns matched against agent names (case-insensitive).
# Side-effect agents distort textual diversity and must be excluded.
DEFAULT_ACTION_AGENT_PATTERNS: list[str] = [
    r".*saver.*",
    r".*logger.*",
    r".*notif.*",
    r".*sender.*",
    r".*store.*",
    r".*persist.*",
    r".*writer_to.*",
    r".*db_.*",
    r".*_db.*",
]

def _is_action_agent(name: str, patterns: list[str]) -> bool:
    name_lower = name.lower()
    return any(re.fullmatch(p, name_lower) for p in patterns)

def _extract_agent_texts(session: dict, action_patterns: list[str] | None = None) -> dict[str, str]:
    """Collect output_text for each agent from the session invocations.

    If an agent appears multiple times (e.g. looped writer), all outputs
    are concatenated with a newline separator. Action/side-effect agents
    are completely excluded from the text map as they do not contribute reasoning.

    Parameters
    ----------
    session : dict
        A single session dict from agents_layer_traces.
    action_patterns: list[str], optional
        Regex patterns to exclude system/action agents.

    Returns
    -------
    dict[str, str]
        agent_name → concatenated output text. Agents with no text or matched as action are excluded.
    """
    patterns = action_patterns if action_patterns is not None else DEFAULT_ACTION_AGENT_PATTERNS
    texts: dict[str, list[str]] = {}

    # The traces format uses 'invocations'; metric-compatible format may use
    # 'agent_invocations'.  Handle both.
    invocations = session.get("invocations", session.get("agent_invocations", []))

    for inv in invocations:
        agent_name = inv.get("agent_name", "")
        output = inv.get("output_text", "")
        if agent_name and output and not _is_action_agent(agent_name, patterns):
            texts.setdefault(agent_name, []).append(output)

    return {agent: "\n".join(parts) for agent, parts in texts.items()}


# ── Similarity computation ───────────────────────────────────────────────

def _compute_syntactic_similarity(texts: list[str]) -> np.ndarray:
    """Compute pairwise cosine similarity of TF-IDF vectors.

    Parameters
    ----------
    texts : list[str]
        One text per agent, ordered by agent index.

    Returns
    -------
    np.ndarray
        n×n similarity matrix with values in [0, 1].
    """
    if TfidfVectorizer is None or sklearn_cosine is None:
        raise ImportError("scikit-learn is required for IDS. pip install scikit-learn")

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    sim = sklearn_cosine(tfidf_matrix)
    return np.clip(sim, 0.0, 1.0)


def _compute_semantic_similarity(texts: list[str]) -> np.ndarray:
    """Compute pairwise cosine similarity of BERT embeddings.

    Uses the cached ``all-MiniLM-L6-v2`` model.

    Parameters
    ----------
    texts : list[str]
        One text per agent, ordered by agent index.

    Returns
    -------
    np.ndarray
        n×n similarity matrix with values in [0, 1].
    """
    model = _get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    # Normalise and compute cosine
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    normed = embeddings / norms
    sim = normed @ normed.T
    return np.clip(sim, 0.0, 1.0)


# ── Interpretation thresholds ────────────────────────────────────────────

def _interpret_ids(score: float) -> str:
    """Map IDS score to a human-readable interpretation label.

    Thresholds from GEMMAS paper:
        >= 0.6  → "high"
        >= 0.4  → "moderate"
        >= 0.25 → "low"
        <  0.25 → "very_low"
    """
    if score >= 0.6:
        return "high"
    if score >= 0.4:
        return "moderate"
    if score >= 0.25:
        return "low"
    return "very_low"


# ── Core IDS computation ─────────────────────────────────────────────────

def compute_information_diversity(
    agent_layer_result: dict,
    session_index: int = 0,
    *,
    lambda_syn: float = 0.5,
    lambda_sem: float = 0.5,
    action_agent_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute the Information Diversity Score for a single session.

    Parameters
    ----------
    agent_layer_result : dict
        The full agents-layer traces dict (``agents_layer_traces.json``).
    session_index : int
        Index into the ``sessions`` list.
    lambda_syn : float
        Weight for syntactic (TF-IDF) similarity. Default 0.5.
    lambda_sem : float
        Weight for semantic (BERT) similarity. Default 0.5.

    Returns
    -------
    dict
        ``ids_score``, ``n_agents``, ``n_connected_pairs``,
        ``interpretation``, ``pair_details`` — matching the GEMMAS schema.
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]

    # 1. Extract per-agent texts (excluding action agents)
    agent_texts = _extract_agent_texts(session, action_patterns=action_agent_patterns)
    if len(agent_texts) < 2:
        return {
            "ids_score": 0.0,
            "n_agents": len(agent_texts),
            "n_connected_pairs": 0,
            "interpretation": "very_low",
            "pair_details": [],
            "note": "fewer than 2 agents with output text",
        }

    # Stable ordering of agents
    agents = sorted(agent_texts.keys())
    n = len(agents)
    texts = [agent_texts[a] for a in agents]

    # 2. Build adjacency matrices
    adjacency_list = agent_layer_result.get("adjacency_list", {})
    communication_edges = agent_layer_result.get("communication_edges", [])
    S, T = _build_adjacency_matrices(agents, adjacency_list, communication_edges)

    # 3. Compute weight matrix  w_ij = max(S_ij, S_ji) + max(T_ij, T_ji)
    W = np.zeros((n, n))
    for i, ai in enumerate(agents):
        for j, aj in enumerate(agents):
            W[i, j] = max(S[ai][aj], S[aj][ai]) + max(T[ai][aj], T[aj][ai])

    # 4. Check for connected pairs (upper triangle only)
    connected_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if W[i, j] > 0:
                connected_pairs.append((i, j))

    if not connected_pairs:
        return {
            "ids_score": 0.0,
            "n_agents": n,
            "n_connected_pairs": 0,
            "interpretation": "very_low",
            "pair_details": [],
            "note": "no connected agent pairs",
        }

    # 5. Compute similarity matrices
    SSsyn = _compute_syntactic_similarity(texts)
    SSsem = _compute_semantic_similarity(texts)
    SStotal = lambda_syn * SSsyn + lambda_sem * SSsem

    # 6. Compute IDS (upper triangle, weighted)
    numerator = 0.0
    denominator = 0.0
    pair_details = []

    for i, j in connected_pairs:
        w = float(W[i, j])
        syn_sim = float(SSsyn[i, j])
        sem_sim = float(SSsem[i, j])
        combined = float(SStotal[i, j])
        diversity = 1.0 - combined

        numerator += w * diversity
        denominator += w

        pair_details.append({
            "agent_i": agents[i],
            "agent_j": agents[j],
            "weight": round(w, 4),
            "syntactic_sim": round(syn_sim, 4),
            "semantic_sim": round(sem_sim, 4),
            "combined_sim": round(combined, 4),
            "diversity_contribution": round(diversity, 4),
        })

    ids_score = numerator / denominator if denominator > 0 else 0.0

    return {
        "ids_score": round(ids_score, 4),
        "n_agents": n,
        "n_connected_pairs": len(connected_pairs),
        "interpretation": _interpret_ids(ids_score),
        "pair_details": pair_details,
    }


# ── Session wrapper (matches compute_session_* pattern) ──────────────────

def compute_session_information_diversity(
    agent_layer_result: dict,
    session_index: int = 0,
    *,
    action_agent_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute IDS for a session, attaching the session_id.

    Convenience wrapper around ``compute_information_diversity`` that
    extracts the ``session_id`` from the sessions list and attaches it
    to the result dict.

    Parameters
    ----------
    agent_layer_result : dict
        The full agents-layer traces dict.
    session_index : int
        Index into the ``sessions`` list.
    action_agent_patterns : list[str], optional
        Regex patterns to exclude side-effect agents from diversity calculations.

    Returns
    -------
    dict
        Same as ``compute_information_diversity`` plus ``session_id``.
    """
    metrics = compute_information_diversity(
        agent_layer_result, 
        session_index,
        action_agent_patterns=action_agent_patterns
    )
    sessions = agent_layer_result.get("sessions", [])
    
    result = {}
    if 0 <= session_index < len(sessions):
        result["session_id"] = sessions[session_index].get("session_id")
        
    result.update({k: v for k, v in metrics.items() if k != "pair_details"})
    
    if "pair_details" in metrics:
        result["pair_details"] = metrics["pair_details"]
        
    return result
