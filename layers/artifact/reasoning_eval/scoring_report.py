"""Scoring report builder — reshapes mas_result + trace_metrics into two annotated JSONs.

Consumes the existing computation results (no metric recomputation) and annotates
every metric with {score, summary, flag} using per-metric calibrated bands.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
#  Per-metric calibrated flag bands (Plan §3.1)
# ---------------------------------------------------------------------------
# Profile → (excellent, good, moderate, warning) thresholds; below warning → critical.

_BANDS = {
    # A — strict non-contradiction
    "compliance":              (0.98, 0.92, 0.80, 0.60),
    "feasibility":             (0.98, 0.92, 0.80, 0.60),
    "inter_agent_coherence":   (0.98, 0.92, 0.80, 0.60),
    "overall_compliance_rate": (0.98, 0.92, 0.80, 0.60),
    "format_compliance":       (0.98, 0.92, 0.80, 0.60),
    # B — composite / alignment
    "consistency":             (0.55, 0.40, 0.25, 0.12),
    "conclusion_groundedness": (0.55, 0.40, 0.25, 0.12),
    "agent_reasoning_score":   (0.55, 0.40, 0.25, 0.12),
    "mas_combined_score":      (0.55, 0.40, 0.25, 0.12),
    "intra_agent_quality":     (0.55, 0.40, 0.25, 0.12),
    "inter_agent_quality":     (0.55, 0.40, 0.25, 0.12),
    # C — entailment graph
    "reasoning_graph":         (0.50, 0.35, 0.22, 0.12),
    "global_reasoning":        (0.50, 0.35, 0.22, 0.12),
    "entailment_graph_score":  (0.50, 0.35, 0.22, 0.12),
    "entailment_global_score": (0.50, 0.35, 0.22, 0.12),
    # D — diversity / flow / depth
    "claim_diversity":         (0.60, 0.45, 0.30, 0.18),
    "information_flow":        (0.60, 0.45, 0.30, 0.18),
    "cognitive_depth":         (0.60, 0.45, 0.30, 0.18),
    "tool_opportunity":        (0.60, 0.45, 0.30, 0.18),
    # E — reasoning quality score (RQS)
    "reasoning_quality_score": (0.65, 0.50, 0.35, 0.20),
    # D' — echo chamber (higher = less copying)
    "echo_chamber_score":      (0.85, 0.70, 0.55, 0.40),
    # Op — operational
    "tool_success_rate":       (0.95, 0.85, 0.70, 0.50),
}


def _flag(metric: str, score: float) -> str:
    bands = _BANDS.get(metric)
    if bands is None:
        return _flag_pvi(score)
    exc, good, mod, warn = bands
    if score >= exc:
        return "excellent"
    if score >= good:
        return "good"
    if score >= mod:
        return "moderate"
    if score >= warn:
        return "warning"
    return "critical"


def _flag_pvi(score: float) -> str:
    if score >= 0.5:
        return "excellent"
    if score >= 0.1:
        return "good"
    if score >= -0.1:
        return "moderate"
    if score >= -0.5:
        return "warning"
    return "critical"


def _flag_count(count: int) -> str:
    if count == 0:
        return "excellent"
    if count <= 1:
        return "good"
    if count <= 2:
        return "moderate"
    if count <= 3:
        return "warning"
    return "critical"


# ---------------------------------------------------------------------------
#  One-sentence summaries (honest wording per Plan §3.3)
# ---------------------------------------------------------------------------

METRIC_SUMMARIES: dict[str, str] = {
    "consistency": "Agent claims are grounded in context facts and not contradicted by them (alignment × non-contradiction).",
    "compliance": "Agent claims do not contradict its system-prompt directives (non-violation, not active adherence).",
    "feasibility": "Tool outputs do not contradict system constraints (non-violation, not active adherence).",
    "conclusion_groundedness": "Agent's final answer is semantically supported by its own prior reasoning (alignment × non-contradiction); reference-free.",
    "reasoning_graph": "Entailment-DAG longest-path score (NLI-based) through the agent's reasoning steps.",
    "entailment_graph_score": "Entailment-DAG longest-path score (NLI-based) through the agent's reasoning steps.",
    "cognitive_depth": "Overall reasoning depth mapped from PVI via sigmoid.",
    "full_pvi": "Pointwise V-Information across the full agent fact chain (how much prior facts inform subsequent ones).",
    "infogain_mean": "Mean information gain per reasoning step (how much each step increases model confidence).",
    "knowledge_dumps": "Count of facts with high information content but poor logical connection to reasoning.",
    "claim_diversity": "Semantic diversity of claims within the agent (1 − mean pairwise cosine similarity).",
    "tool_opportunity": "Absence of missed tool call opportunities in thinking steps.",
    "tool_success_rate": "Fraction of tool calls that succeeded without errors.",
    "format_compliance": "Fraction of constrained outputs that comply with format directives.",
    "agent_reasoning_score": "Composite headline: mean of calibrated per-agent metrics.",
    # MAS-level
    "mas_combined_score": "Overall multi-agent reasoning quality (weighted intra + inter blend).",
    "intra_agent_quality": "Mean per-agent weighted reasoning score.",
    "inter_agent_quality": "Collective signal: weighted blend of inter-agent coherence, information flow, echo chamber, and global reasoning.",
    "inter_agent_coherence": "Cross-agent contradiction rate via FAISS+NLI.",
    "global_reasoning": "Entailment-DAG longest-path score (NLI-based) across all agents' facts concatenated.",
    "entailment_global_score": "Entailment-DAG longest-path score (NLI-based) across all agents' facts concatenated.",
    "global_pvi": "Pipeline-wide PVI across all agent facts in pipeline order.",
    "echo_chamber_score": "Absence of cross-agent output copying (1 − mean pairwise cosine).",
    "information_flow": "How much each agent builds on prior agents' work.",
    "overall_compliance_rate": "Fraction of constrained outputs that comply with format directives across the MAS.",
    "graph_coherence": "Mean per-agent entailment-DAG longest-path score (NLI-based).",
    "pvi_mean": "Mean per-agent full-chain PVI.",
    "reasoning_quality_score": "Weighted composite of PVI, InfoGain, conclusion groundedness, and consistency (empirical defaults; configurable via --rqs-weights).",
}

_SCOPE = "reference-free reasoning quality; not factual correctness"


def _entry(metric: str, score: float | None) -> dict[str, Any]:
    if score is None:
        return {"score": None, "summary": METRIC_SUMMARIES.get(metric, ""), "flag": "n/a"}
    return {
        "score": round(score, 4),
        "summary": METRIC_SUMMARIES.get(metric, ""),
        "flag": _flag(metric, score),
    }


def _entry_pvi(metric: str, score: float | None) -> dict[str, Any]:
    if score is None:
        return {"score": None, "summary": METRIC_SUMMARIES.get(metric, ""), "flag": "n/a"}
    return {
        "score": round(score, 4),
        "summary": METRIC_SUMMARIES.get(metric, ""),
        "flag": _flag_pvi(score),
    }


def _entry_count(metric: str, count: int) -> dict[str, Any]:
    return {
        "score": count,
        "summary": METRIC_SUMMARIES.get(metric, ""),
        "flag": _flag_count(count),
    }


def _safe_avg(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _avg_or_none(values: list[float | None]) -> float | None:
    """Mean of the non-None values, or None when there are none — so a metric
    that is N/A for every agent reads N/A rather than a misleading 0.0."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------------------
#  Per-agent composite (Plan §3.4)
# ---------------------------------------------------------------------------

def _agent_reasoning_score(agent_data: dict, has_tools: bool) -> float:
    keys = [
        "consistency",
        "compliance",
        "conclusion_groundedness",
        "graph_coherence",
        "cognitive_depth",
    ]
    if has_tools:
        keys.append("feasibility")
    # _safe_avg drops None, so an N/A metric (e.g. conclusion_groundedness for a
    # single-fact agent) is excluded rather than counted as a 0.
    return _safe_avg([agent_data.get(k) for k in keys])


# ---------------------------------------------------------------------------
#  Build per-agent report
# ---------------------------------------------------------------------------

def build_per_agent_report(
    run_id: str,
    mas_result: dict[str, Any],
    trace_metrics: dict[str, Any] | None = None,
    format_compliance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    detail = mas_result.get("mas_detail") or mas_result.get("detail", {})
    per_agent = detail.get("per_agent_weighted", {})
    agent_groups = detail.get("agent_groups", {})
    tool_agents = set(agent_groups.get("with_tools", []))
    cognitive = detail.get("cognitive", {})
    cognitive_per_agent = cognitive.get("per_agent", {})

    trace_metrics = trace_metrics or {}
    format_compliance = format_compliance or {}

    # Per-agent trace metrics lookups
    claim_div_per = trace_metrics.get("claim_diversity", {}).get("per_agent", {})
    tool_opp = trace_metrics.get("tool_opportunity", {})
    tsr = trace_metrics.get("tool_success_rate", {})
    tsr_per_tool = tsr.get("per_tool", {})
    fc_per_agent = format_compliance.get("per_agent_compliance", {})
    # No constrained outputs in the trace → format compliance is N/A, not a
    # failure. Penalising agents for a directive that does not exist is wrong.
    fc_constrained = format_compliance.get("total_constrained_outputs", 0) or 0

    agents_out: dict[str, Any] = {}
    for agent_name, adata in per_agent.items():
        has_tools = agent_name in tool_agents
        cog = cognitive_per_agent.get(agent_name, {})

        agent_metrics: dict[str, Any] = {
            "consistency": _entry("consistency", adata.get("consistency")),
            "compliance": _entry("compliance", adata.get("compliance")),
        }

        if has_tools:
            agent_metrics["feasibility"] = _entry("feasibility", adata.get("feasibility"))

        agent_metrics["conclusion_groundedness"] = _entry(
            "conclusion_groundedness", adata.get("conclusion_groundedness"),
        )
        agent_metrics["reasoning_graph"] = _entry("reasoning_graph", adata.get("graph_coherence"))
        agent_metrics["entailment_graph_score"] = _entry("entailment_graph_score", adata.get("graph_coherence"))
        agent_metrics["cognitive_depth"] = _entry("cognitive_depth", adata.get("cognitive_depth"))
        agent_metrics["full_pvi"] = _entry_pvi("full_pvi", cog.get("full_pvi", {}).get("pvi_mean"))
        agent_metrics["infogain_mean"] = _entry_pvi(
            "infogain_mean", cog.get("infogain", {}).get("infogain_mean"),
        )

        dumps = cog.get("knowledge_dumps", [])
        agent_metrics["knowledge_dumps"] = _entry_count("knowledge_dumps", len(dumps))
        agent_metrics["claim_diversity"] = _entry("claim_diversity", claim_div_per.get(agent_name))
        agent_metrics["tool_opportunity"] = _entry("tool_opportunity", tool_opp.get("score"))
        agent_metrics["tool_success_rate"] = _entry("tool_success_rate", tsr.get("score"))

        if fc_constrained <= 0:
            fc_score = None  # nothing was constrained → N/A
        elif agent_name in fc_per_agent:
            fc_score = fc_per_agent[agent_name]
        else:
            fc_score = format_compliance.get("overall_compliance_rate")
        agent_metrics["format_compliance"] = _entry("format_compliance", fc_score)

        # Reasoning Quality Score (RQS) — scalar + breakdown
        rqs = adata.get("reasoning_quality_score")
        agent_metrics["reasoning_quality_score"] = _entry("reasoning_quality_score", rqs)

        # Composite headline — mean of the agent's calibrated metrics
        # (N/A components are dropped, not counted as 0).
        headline = _agent_reasoning_score(adata, has_tools)

        agents_out[agent_name] = {
            "agent_reasoning_score": _entry("agent_reasoning_score", headline),
            "metrics": agent_metrics,
            "components": {
                "alignment": round(adata.get("alignment", 0.0), 4),
                "non_contradiction": round(adata.get("non_contradiction", 0.0), 4),
            },
            "detail": {
                "thinking_output_ratio": trace_metrics.get("thinking_output_ratio", {}).get("score"),
                "meta_pvi": cog.get("meta_pvi", {}).get("pvi_mean"),
                "domain_pvi": cog.get("domain_pvi", {}).get("pvi_mean"),
                "knowledge_dumps_list": dumps,
                "reasoning_quality_components": adata.get("reasoning_quality_components"),
                "reasoning_quality_weights": adata.get("reasoning_quality_weights"),
            },
        }

    return {
        "run_id": run_id,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "level": "per_agent",
        "scope": _SCOPE,
        "agents": agents_out,
    }


# ---------------------------------------------------------------------------
#  Build MAS report
# ---------------------------------------------------------------------------

def build_mas_report(
    run_id: str,
    mas_result: dict[str, Any],
    trace_metrics: dict[str, Any] | None = None,
    format_compliance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scores = mas_result.get("scores", {})
    detail = mas_result.get("mas_detail") or mas_result.get("detail", {})
    per_agent = detail.get("per_agent_weighted", {})
    agent_groups = detail.get("agent_groups", {})
    tool_agents = agent_groups.get("with_tools", [])
    cognitive = detail.get("cognitive", {})
    cognitive_per_agent = cognitive.get("per_agent", {})

    trace_metrics = trace_metrics or {}
    format_compliance = format_compliance or {}

    # --- Headline composites (Plan §3.4) ---
    intra = scores.get("mas_weighted_avg", 0.0)

    inter_coherence = scores.get("mas_inter_agent_coherence", 0.0)
    info_flow = scores.get("mas_information_flow", 0.0)
    echo = trace_metrics.get("cross_agent_similarity", {}).get("echo_chamber_score", 1.0)
    global_reas = scores.get("mas_global_reasoning", 0.0)
    inter = (
        0.35 * inter_coherence
        + 0.25 * info_flow
        + 0.20 * echo
        + 0.20 * global_reas
    )

    headline = {
        "mas_combined_score": _entry("mas_combined_score", scores.get("mas_combined_score")),
        "reasoning_quality_score": _entry("reasoning_quality_score", scores.get("mas_reasoning_quality_score")),
        "intra_agent_quality": _entry("intra_agent_quality", intra),
        "inter_agent_quality": _entry("inter_agent_quality", inter),
    }

    # --- Cross-agent metrics ---
    fc_constrained = format_compliance.get("total_constrained_outputs", 0) or 0
    metrics = {
        "inter_agent_coherence": _entry("inter_agent_coherence", inter_coherence),
        "entailment_global_score": _entry("entailment_global_score", global_reas),
        # DEPRECATED: use entailment_global_score
        "global_reasoning": _entry("global_reasoning", global_reas),
        "global_pvi": _entry_pvi("global_pvi", scores.get("mas_global_pvi")),
        "echo_chamber_score": _entry("echo_chamber_score", echo),
        "information_flow": _entry("information_flow", info_flow),
        "overall_compliance_rate": _entry(
            "overall_compliance_rate",
            format_compliance.get("overall_compliance_rate") if fc_constrained > 0 else None,
        ),
    }

    # --- Aggregates (mean-of-per-agent) ---
    all_consistency = [v.get("consistency") for v in per_agent.values()]
    all_compliance = [v.get("compliance") for v in per_agent.values()]
    all_conclusion = [v.get("conclusion_groundedness") for v in per_agent.values()]
    all_gc = [v.get("graph_coherence") for v in per_agent.values()]
    all_cd = [v.get("cognitive_depth") for v in per_agent.values()]

    # Feasibility averaged over TOOL agents only (Plan §3.3); N/A if none.
    tool_feasibility = [per_agent[a].get("feasibility") for a in tool_agents if a in per_agent]

    all_pvi = [cognitive_per_agent.get(a, {}).get("full_pvi", {}).get("pvi_mean", 0.0) for a in per_agent]
    all_ig = [cognitive_per_agent.get(a, {}).get("infogain", {}).get("infogain_mean", 0.0) for a in per_agent]

    claim_div_per = trace_metrics.get("claim_diversity", {}).get("per_agent", {})
    all_claim_div = [claim_div_per.get(a, 0.0) for a in per_agent]

    aggregates = {
        "consistency": _entry("consistency", _safe_avg(all_consistency)),
        "compliance": _entry("compliance", _safe_avg(all_compliance)),
        "feasibility": _entry("feasibility", _avg_or_none(tool_feasibility)),
        "conclusion_groundedness": _entry("conclusion_groundedness", _avg_or_none(all_conclusion)),
        "entailment_graph_score": _entry("entailment_graph_score", _safe_avg(all_gc)),
        # DEPRECATED: use entailment_graph_score
        "graph_coherence": _entry("reasoning_graph", _safe_avg(all_gc)),
        "cognitive_depth": _entry("cognitive_depth", _safe_avg(all_cd)),
        "pvi_mean": _entry_pvi("pvi_mean", _safe_avg(all_pvi)),
        "infogain_mean": _entry_pvi("infogain_mean", _safe_avg(all_ig)),
        "claim_diversity": _entry("claim_diversity", _safe_avg(all_claim_div)),
        "reasoning_quality_score": _entry(
            "reasoning_quality_score", scores.get("mas_reasoning_quality_score"),
        ),
        "reasoning_quality_components": scores.get("mas_reasoning_quality_components"),
    }

    return {
        "run_id": run_id,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "level": "mas",
        "scope": _SCOPE,
        "headline": headline,
        "metrics": metrics,
        "aggregates": aggregates,
    }
