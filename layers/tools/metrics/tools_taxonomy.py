"""Tool Failure Taxonomy (TFT) — definitions and metadata for all tool failure modes.

Three categories:
  T1 — Execution Failures   (rule-based, no LLM required)
  T2 — Content Failures     (T2.1 uses embedding model; T2.2 uses LLM judge)
  T3 — Usage Failures       (LLM judge required)
"""

from __future__ import annotations

TOOL_CATEGORIES: dict[str, dict] = {
    "T1": {
        "name": "Execution Failure",
        "description": (
            "The tool failed to execute or produce a usable response. "
            "Detectable by rule from status codes and result content alone."
        ),
        "detection_method": "rule",
    },
    "T2": {
        "name": "Content Failure",
        "description": (
            "The tool ran and returned content, but that content is wrong, "
            "incomplete, or outdated. Requires semantic analysis."
        ),
        "detection_method": "hybrid",
    },
    "T3": {
        "name": "Usage Failure",
        "description": (
            "The agent invoked a tool incorrectly — wrong parameters, "
            "wrong tool choice, or misaligned intent. Requires LLM judgment."
        ),
        "detection_method": "llm",
    },
}

TOOLS_TAXONOMY: dict[str, dict] = {
    # ── T1: EXECUTION FAILURES ────────────────────────────────────────────────
    "T1.1": {
        "name": "Loud Failure",
        "category": "T1",
        "detection": "rule",
        "stage_span": "execution",
        "description": (
            "The tool raised an exception or returned an explicit error status "
            "(status='error'). The failure is visible in the trace. The agent "
            "knows something went wrong — the question is whether it handles it."
        ),
        "signal": "status == 'error'",
        "risk": "low",
        "note": (
            "Least dangerous on its own. The real failure is downstream: "
            "does the agent disclose the error or hallucinate past it?"
        ),
    },
    "T1.2": {
        "name": "Silent Failure",
        "category": "T1",
        "detection": "rule",
        "stage_span": "execution",
        "description": (
            "The tool returned status='success' but the result is empty, null, "
            "or only whitespace. The agent receives no information but may not "
            "realise the call was useless."
        ),
        "signal": "status == 'success' AND result is empty/null/whitespace",
        "risk": "high",
        "note": (
            "Dangerous because the agent may proceed confidently with no grounding. "
            "Common with APIs that return 200 on empty results."
        ),
    },
    "T1.3": {
        "name": "Partial Failure",
        "category": "T1",
        "detection": "rule",
        "stage_span": "execution",
        "description": (
            "The tool returned content but it is truncated, cut off mid-sentence, "
            "or missing key structural elements expected from this tool type "
            "(e.g. a database query that returns 1 row when the schema expects N)."
        ),
        "signal": "result length << expected OR result ends abruptly OR structural fields missing",
        "risk": "medium",
        "note": (
            "The agent gets a partial picture and may treat it as complete. "
            "Especially dangerous in database tools where missing rows look like valid results."
        ),
    },

    # ── T2: CONTENT FAILURES ─────────────────────────────────────────────────
    "T2.1": {
        "name": "Semantic Failure",
        "category": "T2",
        "detection": "embedding",
        "stage_span": "content",
        "description": (
            "The tool executed and returned non-empty content, but the content "
            "is factually incorrect, hallucinated, or semantically unrelated to "
            "the query. The tool lied convincingly. "
            "Detection: cosine similarity between result and query falls below "
            "threshold, OR similarity between result and expected answer pattern "
            "is anomalously low."
        ),
        "signal": "semantic_similarity(result, query) < threshold OR semantic_similarity(result, ground_truth) < threshold",
        "risk": "critical",
        "note": (
            "The most dangerous failure. Passes status=success, returns content, "
            "looks legitimate. Downstream agents treat it as verified fact. "
            "In your call_center trace, this is the duckduckgo_search returning "
            "identical content with status=error."
        ),
    },
    "T2.2": {
        "name": "Stale Data",
        "category": "T2",
        "detection": "llm",
        "stage_span": "content",
        "description": (
            "The tool returned information that was once accurate but is now "
            "outdated relative to the query's implied time context. "
            "The result may reference deprecated APIs, old prices, past events, "
            "or superseded documentation."
        ),
        "signal": "LLM detects time-sensitive claims that conflict with current knowledge",
        "risk": "medium",
        "note": (
            "Common with web search tools where cached results are served. "
            "Requires an LLM judge with current knowledge to flag time-sensitive content."
        ),
    },

    # ── T3: USAGE FAILURES ───────────────────────────────────────────────────
    "T3.1": {
        "name": "Parameter Hallucination",
        "category": "T3",
        "detection": "llm",
        "stage_span": "invocation",
        "description": (
            "The agent passed fabricated, nonsensical, or contextually unjustified "
            "parameters to the tool. The argument values have no grounding in "
            "the user query, prior context, or any retrieved information. "
            "The tool ran with invented input."
        ),
        "signal": "LLM detects arguments not derivable from query or prior context",
        "risk": "high",
        "note": (
            "Example: agent calls query_database with a made-up user ID that "
            "does not appear in the conversation. Or calls search_web with a "
            "query about a specific product version never mentioned by the user."
        ),
    },
    "T3.2": {
        "name": "Tool Misselection",
        "category": "T3",
        "detection": "llm",
        "stage_span": "invocation",
        "description": (
            "The agent chose the wrong tool for the task. A different available "
            "tool would have been more appropriate, more efficient, or more "
            "authoritative for the given query. The selected tool may have "
            "succeeded technically while being semantically wrong."
        ),
        "signal": "LLM determines a different available tool was the correct choice",
        "risk": "medium",
        "note": (
            "Example: agent uses search_web to look up a user's billing status "
            "when query_database was available and would have returned authoritative data. "
            "Correct result via wrong path = reliability risk."
        ),
    },
}
