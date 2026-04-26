"""Performance Layer metrics registry and re-exports."""

from layers.performance.metrics.latency import compute_latency_analysis
from layers.performance.metrics.throughput import compute_throughput
from layers.performance.metrics.resource_utilization import compute_resource_utilization
from layers.performance.metrics.cost_analysis import compute_cost_analysis
from layers.performance.metrics.scalability import compute_scalability_analysis

AVAILABLE_METRICS = (
    "latency",
    "throughput",
    "resource_utilization",
    "cost_analysis",
    "scalability",
)

DEFAULT_METRICS = (
    "latency",
    "throughput",
    "resource_utilization",
    "cost_analysis",
    "scalability",
)

__all__ = [
    "compute_latency_analysis",
    "compute_throughput",
    "compute_resource_utilization",
    "compute_cost_analysis",
    "compute_scalability_analysis",
    "AVAILABLE_METRICS",
    "DEFAULT_METRICS",
]
