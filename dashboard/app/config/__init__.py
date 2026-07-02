"""Declarative registry of layers and metrics (open/closed extension point)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    requires: str | None = None
    description: str = ""
    always_on: bool = False


@dataclass(frozen=True)
class Layer:
    key: str
    label: str
    description: str = ""
    metrics_flag: str | None = None
    metrics: tuple[Metric, ...] = field(default_factory=tuple)
    default_on: bool = True


AGENT_METRICS = (
    Metric("loop_detection", "Loop detection",
           description="Detect circular agent invocation patterns."),
    Metric("upr", "UPR",
           description="Unnecessary Path Ratio — wasted execution steps."),
    Metric("network_influence", "Network influence",
           requires="communication_analysis",
           description="Betweenness, closeness, and degree centrality."),
    Metric("plan_adherence", "Plan adherence",
           description="Runtime graph vs declared communication graph."),
    Metric("coalition_detection", "Coalition detection",
           requires="communication_analysis",
           description="Identify coordinating agent groups and info asymmetry."),
    Metric("message_manipulation", "Message manipulation",
           description="Per-agent manipulation scores and knowledge fidelity."),
    Metric("information_diversity", "Information diversity",
           description="IDS score, pairwise similarity, diversity contribution."),
)

PERFORMANCE_METRICS = (
    Metric("latency", "Latency",
           requires="timeline_latency",
           description="End-to-end, per-agent, and critical path latency."),
    Metric("throughput", "Throughput",
           requires="timeline_latency",
           description="Requests/sec, tokens/sec, concurrent capacity."),
    Metric("resource_utilization", "Resource utilization",
           description="Per-agent resource consumption table."),
    Metric("cost_analysis", "Cost analysis",
           requires="cost_analysis",
           description="Token consumption and per-agent cost breakdown."),
    Metric("scalability", "Scalability",
           requires="timeline_latency",
           description="Scaling characteristics under load."),
)

ARTIFACT_STAGES = (
    Metric("parse", "Parse trace",
           description="Extract sessions and spans from trace.",
           always_on=True),
    Metric("facts", "Extract facts",
           description="Build fact table from agent outputs."),
    Metric("format_compliance", "Format compliance",
           description="Check output format adherence per agent."),
    Metric("scores", "Reasoning scores",
           requires="reasoning_eval",
           description="ROSCOE, faithfulness, cognitive depth, PVI, InfoGain."),
    Metric("tool_opp", "Tool opportunity",
           requires="tool_evaluation",
           description="Identify missed tool invocation opportunities."),
    Metric("code_eval", "Code evaluation",
           description="Evaluate code blocks for correctness and quality."),
)

LAYERS = (
    Layer("agents", "Agents",
          description="Agent interaction analysis: loops, coalitions, influence.",
          metrics_flag="--agent-metrics", metrics=AGENT_METRICS),
    Layer("tools", "Tools",
          description="Tool invocation profiling and timeline analysis."),
    Layer("artifact", "Artifact",
          description="Reasoning quality, fact extraction, and compliance scoring.",
          metrics=ARTIFACT_STAGES),
    Layer("performance", "Performance",
          description="Latency, throughput, cost, and resource metrics.",
          metrics_flag="--performance-metrics", metrics=PERFORMANCE_METRICS),
)

LAYERS_BY_KEY = {layer.key: layer for layer in LAYERS}
