"""Known result filenames and label/grouping helpers (pure, no I/O)."""

from __future__ import annotations

CORE_RESULTS = (
    "manifest.json",
    "trace_info.json",
    "artifact_scores.json",
    "artifact_per_agent_scoring.json",
    "artifact_mas_scoring.json",
    "artifact_code_eval.json",
    "hallucination.json",
    "fact_table.json",
    "format_compliance.json",
    "tool_opportunity.json",
    "code_blocks.json",
)

LAYER_TRACE_RESULTS = (
    "agents_layer_traces.json",
    "tools_layer_traces.json",
    "artifact_layer_traces.json",
    "performance_layer_traces.json",
)

AGENTS_RESULTS = (
    "agents_loop_detection.json",
    "agents_upr.json",
    "agents_network_influence.json",
    "agents_plan_adherence.json",
    "agents_coalition_detection.json",
    "agents_message_manipulation.json",
    "agents_information_diversity.json",
    "agents_step_efficiency.json",
    "agents_td_credit.json",
)

TOOLS_RESULTS = (
    "tools_tft.json",
    "tools_knowledge_fidelity.json",
)

PERFORMANCE_RESULTS = (
    "performance_latency.json",
    "performance_throughput.json",
    "performance_resource_utilization.json",
    "performance_cost_analysis.json",
    "performance_scalability.json",
)

ARTIFACT_RESULTS = ()

KNOWN_RESULTS = (
    CORE_RESULTS
    + LAYER_TRACE_RESULTS
    + AGENTS_RESULTS
    + TOOLS_RESULTS
    + PERFORMANCE_RESULTS
    + ARTIFACT_RESULTS
)

_LAYER_PREFIXES = ("agents", "performance", "tools", "artifact")

_LAYER_LABELS = {
    "agents": "Agents",
    "performance": "Performance",
    "tools": "Tools",
    "artifact": "Artifact",
}

_CORE_LABELS = {
    "manifest": "Manifest",
    "trace_info": "Trace info",
    "artifact_scores": "Artifact Scores",
    "artifact_per_agent_scoring": "Per-Agent Scoring",
    "artifact_mas_scoring": "MAS Scoring",
    "artifact_code_eval": "Code Evaluation",
    "hallucination": "Hallucination",
    "fact_table": "Fact table",
    "format_compliance": "Format compliance",
    "code_blocks": "Code blocks",
}

_UPPER_TOKENS = {"upr": "UPR", "td": "TD", "upx": "UPX"}


def _stem(filename: str) -> str:
    name = filename
    if name.endswith(".json"):
        name = name[: -len(".json")]
    return name


def _titleize(tokens: list[str]) -> str:
    if not tokens:
        return ""
    rendered = []
    for index, token in enumerate(tokens):
        lowered = token.lower()
        if lowered in _UPPER_TOKENS:
            rendered.append(_UPPER_TOKENS[lowered])
        elif index == 0:
            rendered.append(token[:1].upper() + token[1:].lower())
        else:
            rendered.append(token.lower())
    return " ".join(rendered)


def result_layer(filename: str) -> str | None:
    stem = _stem(filename)
    for prefix in _LAYER_PREFIXES:
        if stem == prefix or stem.startswith(prefix + "_"):
            return prefix
    return None


def result_label(filename: str) -> str:
    stem = _stem(filename)
    layer = result_layer(filename)
    if layer is not None:
        remainder = stem[len(layer):]
        if remainder.startswith("_"):
            remainder = remainder[1:]
        rest_tokens = [token for token in remainder.split("_") if token]
        rest = _titleize(rest_tokens)
        if rest:
            return f"{_LAYER_LABELS[layer]} · {rest}"
        return _LAYER_LABELS[layer]
    if stem in _CORE_LABELS:
        return _CORE_LABELS[stem]
    return _titleize([token for token in stem.split("_") if token])
