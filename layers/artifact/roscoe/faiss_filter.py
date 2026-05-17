"""
FAISS Pre-filter for NLI Candidate Pair Generation
====================================================
Replaces O(N²) Cartesian NLI with O(N log N) approximate nearest
neighbour search.  Only pairs with cosine similarity > τ are forwarded
to the expensive NLI model.

Uses FAISS IndexFlatIP on L2-normalised embeddings so that inner
product equals cosine similarity.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

DEFAULT_TAU: float = 0.55  # cosine-sim threshold for candidate pairs


# ---------------------------------------------------------------------------
#  Core helpers
# ---------------------------------------------------------------------------

def _try_import_faiss():
    """Import faiss lazily so the rest of the codebase works without it."""
    try:
        import faiss          # type: ignore[import-untyped]
        return faiss
    except ImportError:
        return None


def get_candidate_pairs(
    embeddings: np.ndarray,
    tau: float = DEFAULT_TAU,
) -> List[Tuple[int, int, float]]:
    """Return all unique (i, j, similarity) pairs with cosine sim > τ.

    Parameters
    ----------
    embeddings : np.ndarray, shape (N, D), dtype float32
        Pre-computed sentence embeddings.  Need **not** be normalised —
        this function normalises a copy internally.
    tau : float
        Minimum cosine similarity threshold.

    Returns
    -------
    list of (i, j, similarity) with i < j
    """
    faiss = _try_import_faiss()
    if faiss is None:
        return _fallback_candidate_pairs(embeddings, tau)

    emb = embeddings.astype(np.float32).copy()
    faiss.normalize_L2(emb)  # in-place normalisation

    d = emb.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(emb)

    # range_search returns all pairs with IP ≥ tau
    limits, distances, indices = index.range_search(emb, tau)

    pairs: List[Tuple[int, int, float]] = []
    for i in range(len(emb)):
        start = int(limits[i])
        end = int(limits[i + 1])
        for jj in range(start, end):
            j = int(indices[jj])
            if i < j:  # unique pairs only
                pairs.append((i, j, float(distances[jj])))

    return pairs


def _fallback_candidate_pairs(
    embeddings: np.ndarray,
    tau: float,
) -> List[Tuple[int, int, float]]:
    """Pure-numpy fallback when FAISS is not installed."""
    emb = embeddings.astype(np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
    emb_n = emb / norms
    sim = emb_n @ emb_n.T  # (N, N)

    pairs: List[Tuple[int, int, float]] = []
    n = len(emb)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] > tau:
                pairs.append((i, j, float(sim[i, j])))
    return pairs


# ---------------------------------------------------------------------------
#  Agent-level filters
# ---------------------------------------------------------------------------

def filter_cross_agent_pairs(
    pairs: List[Tuple[int, int, float]],
    agents: List[str],
) -> List[Tuple[int, int, float]]:
    """Keep only pairs where the two facts belong to *different* agents."""
    return [(i, j, s) for i, j, s in pairs if agents[i] != agents[j]]


def filter_intra_agent_pairs(
    pairs: List[Tuple[int, int, float]],
    agents: List[str],
) -> List[Tuple[int, int, float]]:
    """Keep only pairs where the two facts belong to the *same* agent."""
    return [(i, j, s) for i, j, s in pairs if agents[i] == agents[j]]


# ---------------------------------------------------------------------------
#  Pair-to-matrix builder  (used by _max_contradiction_faiss)
# ---------------------------------------------------------------------------

def build_sparse_contradiction_matrix(
    pairs: List[Tuple[int, int, float]],
    contra_probs: List[float],
    n_rows: int,
    n_cols: int,
    row_indices: Optional[List[int]] = None,
    col_indices: Optional[List[int]] = None,
) -> np.ndarray:
    """Build a dense matrix from sparse FAISS candidate pairs + NLI probs.

    For pairs that were *not* checked (below τ), the matrix entry stays 0.0
    (i.e. Pr(contradiction) = 0).

    Parameters
    ----------
    pairs : list of (global_i, global_j, sim)
    contra_probs : NLI contradiction probability for each pair (same order)
    n_rows, n_cols : shape of the output matrix
    row_indices, col_indices : if provided, map global indices to row/col
        positions.  E.g. row_indices = list of context-fact global IDs,
        col_indices = list of hypo-fact global IDs.

    Returns
    -------
    np.ndarray of shape (n_rows, n_cols) with contradiction probabilities.
    """
    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    row_map = {v: k for k, v in enumerate(row_indices)} if row_indices else None
    col_map = {v: k for k, v in enumerate(col_indices)} if col_indices else None

    for (gi, gj, _sim), prob in zip(pairs, contra_probs):
        ri = row_map[gi] if row_map else gi
        ci = col_map[gj] if col_map else gj
        if 0 <= ri < n_rows and 0 <= ci < n_cols:
            mat[ri, ci] = max(mat[ri, ci], prob)
        # Also fill the transpose position if within bounds
        ri2 = row_map.get(gj) if row_map else gj
        ci2 = col_map.get(gi) if col_map else gi
        if ri2 is not None and ci2 is not None and 0 <= ri2 < n_rows and 0 <= ci2 < n_cols:
            mat[ri2, ci2] = max(mat[ri2, ci2], prob)

    return mat
