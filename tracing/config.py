"""
Tracing Configuration
=====================
Central configuration for OpenTelemetry + OpenInference instrumentation.

This module handles:
- TracerProvider setup
- Span processor configuration  
- LangChain auto-instrumentation

Modify this file to change tracing behavior globally.
"""

import os
from typing import Optional, List
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider, SpanLimits
from opentelemetry.sdk.trace.export import (
    SpanExporter,
    SimpleSpanProcessor,
    BatchSpanProcessor,
)
from opentelemetry.sdk.resources import Resource

from tracing.exporters import FileSpanExporter, get_exporter

# Global state
_tracer_provider: Optional[TracerProvider] = None
_exporters: List[SpanExporter] = []
_is_initialized: bool = False


class TracingConfig:
    """
    Configuration class for tracing setup.
    
    Modify these defaults or pass custom values to setup_tracing().
    """
    # Service identification
    service_name: str = "mas-eval-framework"
    service_version: str = "1.0.0"
    
    # Export settings
    default_export_path: str = "traces/latest_trace.json"
    use_batch_processor: bool = False  # Use SimpleSpanProcessor by default for immediate export
    batch_max_queue_size: int = 2048
    batch_max_export_batch_size: int = 512
    # Allow very large LLM inputs/outputs to be stored without truncation.
    max_attribute_length: int = 4_000_000
    
    # Instrumentation settings
    instrument_langchain: bool = True
    capture_content: bool = True  # Capture full input/output content


def setup_tracing(
    service_name: Optional[str] = None,
    export_path: Optional[str] = None,
    exporters: Optional[List[SpanExporter]] = None,
    use_batch_processor: bool = False,
    instrument_langchain: bool = True,
) -> TracerProvider:
    """
    Initialize OpenTelemetry tracing with sensible defaults for MAS evaluation.
    
    Args:
        service_name: Name to identify this service in traces
        export_path: Path for JSON trace output (if using default FileSpanExporter)
        exporters: Custom list of exporters (overrides export_path)
        use_batch_processor: Use BatchSpanProcessor instead of Simple (async)
        instrument_langchain: Auto-instrument LangChain with OpenInference
        
    Returns:
        Configured TracerProvider
        
    Example:
        # Basic setup
        setup_tracing(service_name="my-agent")
        
        # Custom exporters
        setup_tracing(
            service_name="my-agent",
            exporters=[
                FileSpanExporter("traces/run1.json"),
                ConsoleSpanExporter(),
            ]
        )
    """
    global _tracer_provider, _exporters, _is_initialized
    
    if _is_initialized:
        print("[Tracing] Already initialized. Call shutdown_tracing() first to reinitialize.")
        return _tracer_provider
    
    # Create resource with service metadata
    resource = Resource.create({
        "service.name": service_name or TracingConfig.service_name,
        "service.version": TracingConfig.service_version,
    })
    
    # Create provider
    span_limits = SpanLimits(
        max_attribute_length=TracingConfig.max_attribute_length,
        max_span_attribute_length=TracingConfig.max_attribute_length,
    )
    _tracer_provider = TracerProvider(
        resource=resource,
        span_limits=span_limits,
    )
    
    # Setup exporters
    if exporters:
        _exporters = exporters
    else:
        # Default: single FileSpanExporter
        path = export_path or TracingConfig.default_export_path
        _exporters = [
            FileSpanExporter(
                file_path=path,
                group_by_session=True,
                pretty_print=True,
            )
        ]
    
    # Add span processors
    for exporter in _exporters:
        if use_batch_processor:
            processor = BatchSpanProcessor(
                exporter,
                max_queue_size=TracingConfig.batch_max_queue_size,
                max_export_batch_size=TracingConfig.batch_max_export_batch_size,
            )
        else:
            processor = SimpleSpanProcessor(exporter)
        
        _tracer_provider.add_span_processor(processor)
    
    # Set as global provider
    trace.set_tracer_provider(_tracer_provider)
    
    # Instrument LangChain if requested
    if instrument_langchain:
        try:
            from openinference.instrumentation.langchain import LangChainInstrumentor
            LangChainInstrumentor().instrument(tracer_provider=_tracer_provider)
            print("[Tracing] LangChain instrumentation enabled")
        except ImportError:
            print("[Tracing] Warning: openinference-instrumentation-langchain not installed")

        try:
            from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
            GoogleGenAIInstrumentor().instrument(tracer_provider=_tracer_provider)
            print("[Tracing] Google GenAI instrumentation enabled")
        except ImportError:
            # Silence if not using Google
            pass
    
    _is_initialized = True
    print(f"[Tracing] Initialized with {len(_exporters)} exporter(s)")
    
    return _tracer_provider


def get_tracer(name: str = __name__) -> trace.Tracer:
    """
    Get a tracer instance for manual span creation.
    
    Args:
        name: Tracer name (usually __name__ of calling module)
        
    Returns:
        OpenTelemetry Tracer
        
    Example:
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("my-operation") as span:
            span.set_attribute("custom.key", "value")
            # ... do work
    """
    global _is_initialized
    
    if not _is_initialized:
        # Auto-initialize with defaults
        setup_tracing()
    
    return trace.get_tracer(name)


def shutdown_tracing():
    """
    Shutdown tracing and flush all pending spans.
    
    Call this at the end of your program to ensure all traces are exported.
    """
    global _tracer_provider, _exporters, _is_initialized
    
    if not _is_initialized:
        return
    
    # Shutdown provider (flushes all processors)
    if _tracer_provider:
        _tracer_provider.shutdown()
    
    # Shutdown individual exporters
    for exporter in _exporters:
        exporter.shutdown()
    
    _tracer_provider = None
    _exporters = []
    _is_initialized = False
    
    print("[Tracing] Shutdown complete")


def get_exporter_by_index(index: int = 0) -> Optional[SpanExporter]:
    """
    Get a registered exporter by index.
    
    Useful for accessing the FileSpanExporter to get collected spans.
    
    Args:
        index: Exporter index (0 for first/default)
        
    Returns:
        SpanExporter or None if not found
    """
    if index < len(_exporters):
        return _exporters[index]
    return None


@contextmanager
def trace_context(name: str, **attributes):
    """
    Context manager for easy span creation with attributes.
    
    Args:
        name: Span name
        **attributes: Key-value attributes to set on the span
        
    Example:
        with trace_context("process-query", query=user_input) as span:
            result = do_work()
            span.set_attribute("result.length", len(result))
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield span
