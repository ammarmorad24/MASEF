import numpy as np
import networkx as nx
from typing import List, Dict, Any
from layers.artifact.processing.faiss_filter import get_candidate_pairs

def build_entailment_matrix(facts: List[str], scorer: Any, threshold: float = 0.5, tau: float = 0.60) -> np.ndarray:
    n = len(facts)
    A = np.zeros((n, n))
    if n < 2: return A
    
    # Use FAISS to pre-filter pairs to avoid O(N^2) NLI inference
    embeddings = scorer._embed_sentences(facts)
    similar_pairs = get_candidate_pairs(embeddings, tau=tau)
    
    p, h, idxs = [], [], []
    for i, j, _sim in similar_pairs:
        # Entailment is directional; check both i->j and j->i
        p.append(facts[i]); h.append(facts[j]); idxs.append((i, j))
        p.append(facts[j]); h.append(facts[i]); idxs.append((j, i))
    
    if not p: return A

    probs = scorer._bulk_entailment(p, h)
    for (i, j), prob in zip(idxs, probs):
        if prob > threshold: A[i, j] = prob
    return A

def reasoning_graph_score(facts: List[str], scorer: Any) -> Dict[str, Any]:
    n = len(facts)
    if n < 2: return {"score": 1.0, "chain_length": 0, "circular_reasoning": False, "lambda2": 1.0, "num_nodes": n, "num_edges": 0}
    
    # 1. Build Directed Entailment Matrix
    E = build_entailment_matrix(facts, scorer)
    G = nx.DiGraph()
    for i in range(n):
        for j in range(n):
            if E[i, j] > 0: G.add_edge(i, j, weight=E[i, j])
            
    # 2. Longest Path & Cycle Detection
    circular = False
    path = []
    if G.number_of_edges() > 0:
        try:
            path = nx.dag_longest_path(G)
        except nx.NetworkXUnfeasible:
            circular = True
            G_acyclic = G.copy()
            while True:
                try:
                    cycle = nx.find_cycle(G_acyclic)
                    G_acyclic.remove_edge(cycle[0][0], cycle[0][1])
                except nx.NetworkXNoCycle: break
            path = nx.dag_longest_path(G_acyclic) if G_acyclic.number_of_edges() > 0 else []

    # 3. Aggregation & Penalties
    raw_score = len(path) / n if n > 0 else 0.0
    circular_penalty = 0.3 if circular else 0.0
    
    return {
        "score": max(0.0, raw_score - circular_penalty),
        "lambda2": raw_score, # Legacy key for dashboard compat
        "chain_length": len(path),
        "circular_reasoning": circular,
        "num_nodes": n,
        "num_edges": G.number_of_edges()
    }
