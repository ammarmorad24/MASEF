"""
Graph-Based Reasoning Coherence Scorer
=======================================
Measures reasoning structure quality via the algebraic connectivity
(Fiedler value, λ₂) of the fact similarity graph.

    coherence = σ(λ₂(L))

where L = D − A is the graph Laplacian of the thresholded cosine
similarity matrix, and σ maps λ₂ into [0, 1].

- λ₂ = 0  →  graph is disconnected (fragmented reasoning)
- λ₂ ≫ 0  →  graph is well-connected (coherent reasoning chain)
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
#  Sigmoid normalisation
# ---------------------------------------------------------------------------

def _scaled_sigmoid(x: float, k: float = 2.0) -> float:
    """Map x ∈ [0, ∞) → [0, 1) using a scaled sigmoid.

    σ(x) = 2 / (1 + e^{-kx}) − 1

    Properties:
        σ(0)  = 0.0
        σ(∞) → 1.0
        Steepness controlled by k (default=2.0 works well for λ₂ in [0, 3]).
    """
    return float(2.0 / (1.0 + np.exp(-k * x)) - 1.0)


# ---------------------------------------------------------------------------
#  Graph construction
# ---------------------------------------------------------------------------

def build_adjacency_matrix(
    embeddings: np.ndarray,
    tau: float = 0.70,
) -> np.ndarray:
    """Build a weighted adjacency matrix from cosine similarity.

    A_ij = sim(e_i, e_j)  if sim > τ and i ≠ j, else 0.

    Parameters
    ----------
    embeddings : (N, D) array, need not be normalised.
    tau : similarity threshold.

    Returns
    -------
    A : (N, N) symmetric adjacency matrix.
    """
    emb = embeddings.astype(np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
    emb_n = emb / norms
    sim = emb_n @ emb_n.T  # (N, N) cosine similarity

    # Threshold and zero diagonal
    A = np.where(sim > tau, sim, 0.0)
    np.fill_diagonal(A, 0.0)
    return A


def graph_laplacian(A: np.ndarray) -> np.ndarray:
    """Compute the combinatorial graph Laplacian L = D − A."""
    D = np.diag(A.sum(axis=1))
    return D - A


# ---------------------------------------------------------------------------
#  Algebraic connectivity
# ---------------------------------------------------------------------------

def algebraic_connectivity(L: np.ndarray) -> float:
    """Compute λ₂(L) — the Fiedler value (second smallest eigenvalue).

    Uses eigvalsh (for symmetric matrices) which is numerically stable
    and efficient.  Returns 0.0 for trivially small graphs.
    """
    n = L.shape[0]
    if n < 2:
        return 0.0

    eigenvalues = np.linalg.eigvalsh(L)
    # eigenvalues are sorted ascending; λ₁ ≈ 0, λ₂ is the Fiedler value
    # Clamp small negatives (numerical noise) to 0
    fiedler = max(0.0, float(eigenvalues[1]))
    return fiedler


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def graph_coherence_score(
    embeddings: np.ndarray,
    tau: float = 0.70,
    sigmoid_k: float = 2.0,
) -> float:
    """End-to-end graph coherence score ∈ [0, 1].

    Pipeline: embeddings → adjacency → Laplacian → λ₂ → σ(λ₂).
    """
    if embeddings is None or len(embeddings) < 2:
        return 1.0  # Trivially coherent if 0 or 1 fact

    A = build_adjacency_matrix(embeddings, tau=tau)
    L = graph_laplacian(A)
    lambda2 = algebraic_connectivity(L)
    return _scaled_sigmoid(lambda2, k=sigmoid_k)


def graph_coherence_detail(
    embeddings: np.ndarray,
    tau: float = 0.70,
    sigmoid_k: float = 2.0,
) -> dict:
    """Like graph_coherence_score but returns diagnostic detail."""
    if embeddings is None or len(embeddings) < 2:
        return {
            "score": 1.0,
            "lambda2": 0.0,
            "num_nodes": len(embeddings) if embeddings is not None else 0,
            "num_edges": 0,
            "density": 0.0,
        }

    A = build_adjacency_matrix(embeddings, tau=tau)
    L = graph_laplacian(A)
    lambda2 = algebraic_connectivity(L)
    score = _scaled_sigmoid(lambda2, k=sigmoid_k)

    n = A.shape[0]
    num_edges = int((A > 0).sum()) // 2  # undirected
    max_edges = n * (n - 1) // 2

    return {
        "score": score,
        "lambda2": lambda2,
        "num_nodes": n,
        "num_edges": num_edges,
        "density": num_edges / max_edges if max_edges > 0 else 0.0,
    }
