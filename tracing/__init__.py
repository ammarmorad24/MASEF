"""
Tracing Module
==============
OpenTelemetry + OpenInference tracing infrastructure for MAS evaluation.

This module is designed to be customizable - modify schemas, exporters,
and configuration to capture exactly the telemetry data you need.
"""

from tracing.config import (
    setup_tracing,
    get_tracer,
    shutdown_tracing,
    get_exporter_by_index,
    trace_context,
)
from tracing.exporters import (
    FileSpanExporter,
    get_exporter,
)
from tracing.schemas import (
    SpanRecord,
    TraceSession,
    serialize_span,
)

__all__ = [
    # Config
    "setup_tracing",
    "get_tracer",
    "shutdown_tracing",
    "get_exporter_by_index",
    "trace_context",
    # Exporters
    "FileSpanExporter",
    "get_exporter",
    # Schemas
    "SpanRecord",
    "TraceSession",
    "serialize_span",
]
