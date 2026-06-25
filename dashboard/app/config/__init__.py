"""Declarative registry of layers and metrics (open/closed extension point)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    requires: str | None = None


@dataclass(frozen=True)
class Layer:
    key: str
    label: str
    metrics_flag: str | None = None
    metrics: tuple[Metric, ...] = field(default_factory=tuple)
    default_on: bool = True


AGENT_METRICS = (
    Metric("loop_detection", "Loop detection"),
    Metric("upr", "UPR"),
    Metric("network_influence", "Network influence", requires="communication_analysis"),
    Metric("plan_adherence", "Plan adherence"),
    Metric("coalition_detection", "Coalition detection", requires="communication_analysis"),
    Metric("message_manipulation", "Message manipulation"),
    Metric("information_diversity", "Information diversity"),
)

PERFORMANCE_METRICS = (
    Metric("latency", "Latency", requires="timeline_latency"),
    Metric("throughput", "Throughput", requires="timeline_latency"),
    Metric("resource_utilization", "Resource utilization"),
    Metric("cost_analysis", "Cost analysis", requires="cost_analysis"),
    Metric("scalability", "Scalability", requires="timeline_latency"),
)

LAYERS = (
    Layer("agents", "Agents", metrics_flag="--agent-metrics", metrics=AGENT_METRICS),
    Layer("tools", "Tools"),
    Layer("artifact", "Artifact"),
    Layer("performance", "Performance", metrics_flag="--performance-metrics", metrics=PERFORMANCE_METRICS),
)

LAYERS_BY_KEY = {layer.key: layer for layer in LAYERS}
