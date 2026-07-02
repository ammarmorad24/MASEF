"""
Unnecessary Path Ratio (UPR) — Agent Layer Metric.

Implements Algorithm 2 / Equation 3 from the GEMMAS paper (arXiv:2507.13190).

UPR measures the proportion of communication paths in a multi-agent system
that do NOT contribute meaningfully to the final answer.  A high UPR
indicates that many paths are unnecessary — agents along those paths did
not produce outputs aligned with the system's final answer.

Algorithm overview
------------------
1. Build a directed graph G from the **spatial** adjacency list (the
   static communication topology, not the runtime traversal).
2. Enumerate **all subpaths** P_all:
   - Single-node paths [v] for every node v  (length-1 subpaths).
   - All simple paths between every ordered pair (src, tgt) where src ≠ tgt.
3. For each path p ∈ P_all compute a contribution score:
       C(p) = (# agents on p whose output matches the ground-truth α) / |p|
4. Partition P_all into:
   - P_necessary   = { p ∈ P_all | C(p) ≥ threshold }
   - P_unnecessary  = P_all \\ P_necessary
5. UPR = 1 − |P_necessary| / |P_all|     (Equation 3)

ExtractAnswer
-------------
For each agent v, ``ExtractAnswer(output(v))`` is the agent's ``output_text``
taken from its invocation record.  The correct answer α (ground truth) is the
session's ``final_output`` — the system-level final answer.

Matching strategy
-----------------
Agent outputs are compared to the ground-truth anchor using **FastText
sentence-vector cosine similarity** (order-aware, semantic).

In trace mode (no external benchmark) ``final_output`` is used as the
ground-truth anchor.  This shifts the metric's interpretation from
"did this agent reach the correct answer?" to "did this agent contribute
to what the system ultimately said?" — a valid and useful signal in
production settings where labelled ground-truth is unavailable.

Dependencies
------------
- networkx  >= 2.6     (pip install networkx)
- fasttext             (pip install fasttext-wheel)   [optional but recommended]
- numpy                (pip install numpy)            [required with fasttext]
"""

from __future__ import annotations

from typing import Any
import re as _re

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore

try:
    import fasttext as _ft_lib  # type: ignore[import-untyped]
except ImportError:
    _ft_lib = None  # type: ignore[assignment]

try:
    from gensim.models import KeyedVectors as _KeyedVectors  # type: ignore[import-untyped]
except ImportError:
    _KeyedVectors = None  # type: ignore[assignment]

import numpy as np


DEFAULT_THRESHOLD     = 0.5   # path contribution-score cutoff
DEFAULT_SIM_THRESHOLD = 0.6   # cosine-similarity cutoff for a single-agent match

_AUTO_MODEL_NAME = "glove-wiki-gigaword-100"
_AUTO_MODEL_DIR  = None  # resolved lazily


def _auto_download_vectors() -> str:
    """Download a lightweight word-vector model via gensim and return the path."""
    global _AUTO_MODEL_DIR
    if _KeyedVectors is None:
        raise ImportError(
            "gensim is not installed (needed for auto-download of word vectors).\n"
            "Install with:  pip install gensim"
        )
    import gensim.downloader as gensim_api
    cache_dir = __import__("os").path.join(
        __import__("os").path.expanduser("~"), ".cache", "masef", "word_vectors",
    )
    __import__("os").makedirs(cache_dir, exist_ok=True)
    kv_path = __import__("os").path.join(cache_dir, f"{_AUTO_MODEL_NAME}.kv")
    if __import__("os").path.exists(kv_path):
        _AUTO_MODEL_DIR = kv_path
        return kv_path
    print(f"[UPR] No word-vector model provided — auto-downloading {_AUTO_MODEL_NAME} …")
    model = gensim_api.load(_AUTO_MODEL_NAME)
    model.save(kv_path)
    print(f"[UPR] Saved to {kv_path}. Future runs will load instantly.")
    _AUTO_MODEL_DIR = kv_path
    return kv_path


# ------------------------------------------------------------------
# Word-vector model — lazy loader with module-level cache
# Supports both FastText .bin and plain-text .vec (word2vec format)
# ------------------------------------------------------------------

_VEC_MODEL        = None
_VEC_MODEL_PATH   = None


class _VecModel:
    """Thin wrapper that gives both .bin and .vec models a unified API:
    ``get_sentence_vector(text) -> np.ndarray``.
    """

    def __init__(self, inner, kind: str) -> None:
        self._inner = inner
        self._kind  = kind  # "bin" | "vec"

    def get_sentence_vector(self, text: str):
        if self._kind == "bin":
            return self._inner.get_sentence_vector(text)
        # .vec — average word vectors, ignoring OOV tokens
        words = text.lower().strip().split()
        vecs  = [self._inner[w] for w in words if w in self._inner]
        if not vecs:
            return np.zeros(self._inner.vector_size, dtype=np.float32)
        return np.mean(vecs, axis=0)


_VEC_VOCAB_LIMIT = 100_000   # top-N words loaded from .vec; covers 99 %+ of real text


def _load_vector_model(model_path: str) -> _VecModel:
    """Load (or return cached) a word-vector model.

    Accepts:
    - ``*.bin``  — FastText binary model  (requires ``pip install fasttext-wheel``)
    - ``*.vec``  — plain-text word2vec / FastText vectors  (requires ``pip install gensim``)

    For ``.vec`` files the loader:
    1. Checks for a pre-saved gensim binary cache ``<model>.kv`` next to the
       original file and loads that if present (~1 s vs several minutes).
    2. Otherwise reads the top ``_VEC_VOCAB_LIMIT`` words from the text file
       and saves a ``.kv`` cache so every subsequent run is fast.
    """
    global _VEC_MODEL, _VEC_MODEL_PATH

    if _VEC_MODEL is not None and _VEC_MODEL_PATH == model_path:
        return _VEC_MODEL

    ext = model_path.rsplit(".", 1)[-1].lower()

    if ext == "bin":
        if _ft_lib is None:
            raise ImportError(
                "fasttext is not installed.\n"
                "Install with:  pip install fasttext-wheel"
            )
        print("[UPR] Loading FastText .bin model … ", end="", flush=True)
        inner = _ft_lib.load_model(model_path)
        kind  = "bin"
        print("done.")

    elif ext in ("vec", "kv"):
        if _KeyedVectors is None:
            raise ImportError(
                "gensim is not installed.\n"
                "Install with:  pip install gensim"
            )
        # Resolve the cache path alongside the original .vec file
        base      = model_path if ext == "kv" else model_path.rsplit(".", 1)[0]
        cache_path = base + ".kv"

        if ext == "kv" or __import__("os").path.exists(cache_path):
            # Fast path — gensim binary is already on disk
            path_to_load = cache_path if ext != "kv" else model_path
            print(f"[UPR] Loading cached vectors from {path_to_load} … ", end="", flush=True)
            inner = _KeyedVectors.load(path_to_load)
            print("done.")
        else:
            # Slow path — parse the plain-text .vec, then cache it
            print(
                f"[UPR] First-time load of {model_path}\n"
                f"      Reading top {_VEC_VOCAB_LIMIT:,} words … ",
                end="", flush=True,
            )
            inner = _KeyedVectors.load_word2vec_format(
                model_path, binary=False, limit=_VEC_VOCAB_LIMIT
            )
            print("done.")
            print(f"[UPR] Saving binary cache to {cache_path} … ", end="", flush=True)
            inner.save(cache_path)
            print("done.  Future runs will load instantly.")
        kind = "vec"

    else:
        raise ValueError(
            f"Unsupported model format '.{ext}'.  Use a .bin (fasttext) or .vec file."
        )

    _VEC_MODEL      = _VecModel(inner, kind)
    _VEC_MODEL_PATH = model_path
    return _VEC_MODEL



# ------------------------------------------------------------------
# Similarity helpers
# ------------------------------------------------------------------

def _cosine_sim(v1, v2) -> float:
    """Cosine similarity between two numpy vectors."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _fasttext_sim(model: _VecModel, text_a: str, text_b: str) -> float:
    """Cosine similarity between sentence vectors of two texts."""
    va = model.get_sentence_vector(text_a.lower().strip())
    vb = model.get_sentence_vector(text_b.lower().strip())
    return _cosine_sim(va, vb)

# ------------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------------

def build_spatial_graph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    """Build a directed graph from the spatial adjacency list."""
    if nx is None:
        raise ImportError("networkx is required for UPR computation. pip install networkx")

    graph = nx.DiGraph()
    for source, targets in adjacency_list.items():
        graph.add_node(source)
        for target in targets:
            graph.add_edge(source, target)
    return graph


# ------------------------------------------------------------------
# Subpath enumeration  (Paper: P_all includes length-1 paths)
# ------------------------------------------------------------------

def enumerate_all_subpaths(graph: "nx.DiGraph") -> list[list[str]]:
    """Enumerate all simple subpaths in *graph*, including single-node paths.

    Returns a list of paths where each path is a list of agent names.
    Single-node paths ``[v]`` are included for every node v so that
    isolated agents and leaf agents are still evaluated.
    """
    all_paths: list[list[str]] = []
    nodes = list(graph.nodes())

    # Length-1: every node is a subpath by itself
    for node in nodes:
        all_paths.append([node])

    # Length ≥ 2: all simple paths between every ordered pair
    for source in nodes:
        for target in nodes:
            if source != target:
                for path in nx.all_simple_paths(graph, source, target):
                    all_paths.append(list(path))

    return all_paths
# ------------------------------------------------------------------
# Action-agent detection  (name-based)
# ------------------------------------------------------------------

# Regex patterns matched against agent names (case-insensitive).
# Any agent whose name matches at least one pattern is treated as an
# *action agent* — its contribution is a system side-effect, not a
# text output, so semantic similarity to the final answer is not the
# right measure for it.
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
    """Return True if *name* matches any of the action-agent regex *patterns*."""
    name_lower = name.lower()
    return any(_re.search(p, name_lower) for p in patterns)


# ------------------------------------------------------------------
# Contribution score  (Paper: Equation inside Algorithm 2)
# ------------------------------------------------------------------

def contribution_score(
    path: list[str],
    agent_answers: dict[str, str],
    ground_truth: str,
    *,
    ft_model,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    action_agent_patterns: list[str] | None = None,
) -> float:
    """Fraction of *content* agents on *path* whose output matches *ground_truth*.

    Agents whose name matches any pattern in *action_agent_patterns* are
    excluded from the ratio — their contribution is a system side-effect
    (saving, logging, notifying), not a text answer, so cosine similarity
    to the final output is the wrong measure for them.

    - ``score = matching_content_agents / content_agents_on_path``
    - Path with **only** action agents → ``score = 1.0`` (structurally necessary).
    - Empty path → ``0.0``.
    """
    if not path:
        return 0.0

    patterns = action_agent_patterns if action_agent_patterns is not None else DEFAULT_ACTION_AGENT_PATTERNS

    def _is_match(agent_output: str | None) -> bool:
        if not agent_output or not ground_truth:
            return False
        return _fasttext_sim(ft_model, agent_output, ground_truth) >= sim_threshold

    content_agents = [a for a in path if not _is_action_agent(a, patterns)]

    if not content_agents:
        return 1.0  # path contains only action agents — structurally necessary

    correct = sum(1 for a in content_agents if _is_match(agent_answers.get(a)))
    return correct / len(content_agents)


# ------------------------------------------------------------------
# Core UPR computation  (Paper: Algorithm 2 / Equation 3)
# ------------------------------------------------------------------

def compute_upr(
    adjacency_list: dict[str, list[str]],
    agent_answers: dict[str, str],
    ground_truth: str,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    fasttext_model_path: str | None = None,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    action_agent_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute the Unnecessary Path Ratio (Equation 3).

    Parameters
    ----------
    adjacency_list : dict
        Spatial communication topology  (agent → [target_agents]).
    agent_answers : dict
        agent_name → extracted output text  (ExtractAnswer(output(v))).
    ground_truth : str
        The answer anchor α.  In trace mode this is ``session.final_output``.
    threshold : float
        Contribution score cutoff for classifying a path as necessary.
    fasttext_model_path : str
        Path to a word-vector model file (``.bin`` or ``.vec``).
        Required — UPR uses FastText cosine similarity exclusively.
    sim_threshold : float
        Cosine-similarity cutoff below which an agent output is considered
        non-contributing.  Default 0.6.
    action_agent_patterns : list[str], optional
        Regex patterns (full-match, case-insensitive) for agent names that
        perform system side-effects (saving, logging, notifying) rather than
        producing text answers.  Matched agents are excluded from the
        semantic ratio.  Defaults to ``DEFAULT_ACTION_AGENT_PATTERNS``.

    Returns
    -------
    dict with keys:
        ``upr_score``             – the UPR value in [0, 1]
        ``total_paths``           – |P_all|
        ``necessary_paths``       – |P_necessary|
        ``unnecessary_paths``     – |P_unnecessary|
        ``threshold``             – path contribution-score threshold used
        ``sim_threshold``         – per-agent similarity threshold used
        ``match_strategy``        – ``"fasttext_bin"`` or ``"fasttext_vec"``
        ``action_agent_patterns`` – patterns used
        ``path_details``          – list of per-path dicts with
                                    ``path``, ``score``, ``is_necessary``
    """
    if not fasttext_model_path:
        fasttext_model_path = _auto_download_vectors()
    ft_model       = _load_vector_model(fasttext_model_path)
    match_strategy = "fasttext_" + fasttext_model_path.rsplit(".", 1)[-1].lower()
    patterns       = action_agent_patterns if action_agent_patterns is not None else DEFAULT_ACTION_AGENT_PATTERNS

    graph     = build_spatial_graph(adjacency_list)
    all_paths = enumerate_all_subpaths(graph)

    path_details: list[dict[str, Any]] = []
    necessary_count = 0

    for path in all_paths:
        score = contribution_score(
            path,
            agent_answers,
            ground_truth,
            ft_model=ft_model,
            sim_threshold=sim_threshold,
            action_agent_patterns=patterns,
        )
        is_necessary = score >= threshold
        if is_necessary:
            necessary_count += 1
        path_details.append({
            "path":         path,
            "score":        round(score, 4),
            "is_necessary": is_necessary,
        })

    total = len(all_paths)
    upr   = 1.0 - (necessary_count / total) if total > 0 else 0.0

    return {
        "upr_score":             round(upr, 4),
        "total_paths":           total,
        "necessary_paths":       necessary_count,
        "unnecessary_paths":     total - necessary_count,
        "threshold":             threshold,
        "sim_threshold":         sim_threshold,
        "match_strategy":        match_strategy,
        "action_agent_patterns": patterns,
        "path_details":          path_details,
    }


# ------------------------------------------------------------------
# Agent-output extraction  (Paper: ExtractAnswer(output(v)))
# ------------------------------------------------------------------

def _extract_agent_outputs(session: dict) -> dict[str, str]:
    """Build agent_name → output_text map from invocation records.

    If an agent appears in multiple invocations, the *last* output_text
    is used (in case of revisions / loops).
    """
    answers: dict[str, str] = {}
    invocations = session.get("agent_invocations", session.get("invocations", []))
    for inv in invocations:
        name   = inv.get("agent_name")
        output = inv.get("output_text")
        if name and output is not None:
            answers[name] = output  # last-write wins
    return answers


# ------------------------------------------------------------------
# Session-level entry point
# ------------------------------------------------------------------

def compute_session_upr(
    agent_layer_result: dict,
    session_index: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    agent_answers: dict[str, Any] | None = None,
    ground_truth: Any | None = None,
    fasttext_model_path: str | None = None,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    action_agent_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute UPR for one session.

    In *trace mode* (default) the function uses ``final_output`` as the
    ground-truth anchor and extracts agent answers from ``output_text``.
    This measures **contribution to the system's answer** rather than
    correctness against an external label — a valid and useful signal
    when no benchmark ground-truth is available.

    In *benchmark mode* (both ``agent_answers`` and ``ground_truth``
    supplied by the caller) those values are used directly, and the
    metric measures correctness against the labelled answer.

    Parameters
    ----------
    agent_layer_result : dict
        Full agent-layer JSON (from parser or traces file).
    session_index : int
        Which session to evaluate.
    threshold : float
        Contribution-score cutoff (default 0.5).
    agent_answers : dict, optional
        Override agent answers (benchmark mode).
    ground_truth : str, optional
        Override ground truth (benchmark mode).
    fasttext_model_path : str, optional
        Path to a FastText .bin model file (e.g. ``cc.en.300.bin``).
        If omitted, SequenceMatcher is used as a fallback.
    sim_threshold : float
        Per-agent cosine similarity cutoff (default 0.6).

    Returns
    -------
    dict  — ``compute_upr`` output enriched with session metadata.
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session        = sessions[session_index]
    benchmark_mode = agent_answers is not None or ground_truth is not None

    # Always use spatial adjacency (the static topology)
    adj = agent_layer_result.get("adjacency_list", {})

    if agent_answers is None:
        agent_answers = _extract_agent_outputs(session)
    if ground_truth is None:
        ground_truth  = session.get("final_output", "")

    result = compute_upr(
        adj,
        agent_answers,
        ground_truth,
        threshold,
        fasttext_model_path=fasttext_model_path,
        sim_threshold=sim_threshold,
        action_agent_patterns=action_agent_patterns,
    )
    result["session_id"]    = session.get("session_id")
    result["input_query"]   = session.get("input_query")
    result["mode"]          = "benchmark" if benchmark_mode else "trace"
    result["ground_truth_preview"] = (
        ground_truth[:200] + "…"
        if isinstance(ground_truth, str) and len(ground_truth) > 200
        else ground_truth
    )
    result["agent_answers_preview"] = {
        k: (v[:120] + "…" if isinstance(v, str) and len(v) > 120 else v)
        for k, v in (agent_answers or {}).items()
    }
    return result