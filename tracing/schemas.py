"""
Trace Data Schemas
==================
Pydantic models for structured trace data.
Modify these schemas to change what information gets captured and exported.

Key Design Decisions:
- Using dataclasses for simplicity (swap to Pydantic for validation)
- Timestamps are ISO strings for JSON compatibility
- All fields have sensible defaults for partial data
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Any
from datetime import datetime
from enum import Enum


class SpanKind(str, Enum):
    """OpenTelemetry span kinds relevant for MAS tracing."""
    INTERNAL = "INTERNAL"
    CLIENT = "CLIENT"      # Outgoing calls (LLM, tools)
    SERVER = "SERVER"      # Incoming requests
    PRODUCER = "PRODUCER"  # Async message send
    CONSUMER = "CONSUMER"  # Async message receive


class SpanStatus(str, Enum):
    """Span completion status."""
    UNSET = "UNSET"
    OK = "OK"
    ERROR = "ERROR"


@dataclass
class OpenInferenceAttributes:
    """
    OpenInference semantic conventions for LLM observability.
    
    These are the standard attributes injected by OpenInference instrumentation.
    Add or remove fields based on what you need for evaluation.
    
    Reference: https://github.com/Arize-ai/openinference
    """
    # Input/Output
    input_value: Optional[str] = None
    input_mime_type: Optional[str] = None
    output_value: Optional[str] = None
    output_mime_type: Optional[str] = None
    
    # LLM-specific
    llm_model_name: Optional[str] = None
    llm_invocation_parameters: Optional[Dict[str, Any]] = None
    llm_token_count_prompt: Optional[int] = None
    llm_token_count_completion: Optional[int] = None
    llm_token_count_total: Optional[int] = None
    
    # Tool-specific
    tool_name: Optional[str] = None
    tool_description: Optional[str] = None
    tool_parameters: Optional[Dict[str, Any]] = None
    
    # Agent-specific  
    agent_name: Optional[str] = None
    agent_type: Optional[str] = None
    
    # Retrieval-specific (for RAG)
    retrieval_documents: Optional[List[Dict[str, Any]]] = None
    
    # Embedding-specific
    embedding_model_name: Optional[str] = None
    embedding_embeddings: Optional[List[List[float]]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict, excluding None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass  
class SpanRecord:
    """
    A single span record with all relevant trace information.
    
    This is the core data structure you'll work with for evaluation.
    Extend this class to add custom fields for your specific needs.
    """
    # Identity
    name: str
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    
    # Timing
    start_time: Optional[str] = None  # ISO format
    end_time: Optional[str] = None    # ISO format
    duration_ms: Optional[float] = None
    
    # Status
    status: SpanStatus = SpanStatus.UNSET
    status_message: Optional[str] = None
    
    # Classification
    kind: SpanKind = SpanKind.INTERNAL
    service_name: Optional[str] = None
    
    # OpenInference attributes (parsed from raw attributes)
    openinference: OpenInferenceAttributes = field(
        default_factory=OpenInferenceAttributes
    )
    
    # Raw attributes (everything else)
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    # Events (logs within the span)
    events: List[Dict[str, Any]] = field(default_factory=list)
    
    # Custom evaluation metadata (add your own fields here)
    eval_metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        result = asdict(self)
        result["openinference"] = self.openinference.to_dict()
        result["status"] = self.status.value
        result["kind"] = self.kind.value
        return result


@dataclass
class TraceSession:
    """
    A complete trace session containing multiple spans.
    
    Use this to group all spans from a single query/interaction.
    """
    session_id: str
    trace_id: str
    
    # Timing
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: Optional[float] = None
    
    # Input/Output summary
    input_query: Optional[str] = None
    final_output: Optional[str] = None
    
    # Routing information
    route_taken: Optional[str] = None
    
    # All spans in this session
    spans: List[SpanRecord] = field(default_factory=list)
    
    # Session-level metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        result = asdict(self)
        result["spans"] = [s.to_dict() for s in self.spans]
        return result
    
    def get_span_tree(self) -> Dict[str, List[SpanRecord]]:
        """
        Organize spans into a parent-child tree structure.
        Returns dict mapping parent_span_id -> list of child spans.
        """
        tree: Dict[str, List[SpanRecord]] = {"root": []}
        for span in self.spans:
            parent = span.parent_span_id or "root"
            if parent not in tree:
                tree[parent] = []
            tree[parent].append(span)
        return tree


def serialize_span(otel_span) -> SpanRecord:
    """
    Convert an OpenTelemetry ReadableSpan to our SpanRecord schema.
    
    This is the main integration point - modify this function to 
    extract different/additional data from raw OTel spans.
    
    Args:
        otel_span: An OpenTelemetry ReadableSpan object
        
    Returns:
        SpanRecord with extracted data
    """
    # Extract basic identity
    trace_id = format(otel_span.context.trace_id, '032x')
    span_id = format(otel_span.context.span_id, '016x')
    parent_span_id = None
    if otel_span.parent:
        parent_span_id = format(otel_span.parent.span_id, '016x')
    
    # Extract timing
    start_time = None
    end_time = None
    duration_ms = None
    
    if otel_span.start_time:
        start_time = datetime.fromtimestamp(
            otel_span.start_time / 1e9
        ).isoformat()
    
    if otel_span.end_time:
        end_time = datetime.fromtimestamp(
            otel_span.end_time / 1e9
        ).isoformat()
    
    if otel_span.start_time and otel_span.end_time:
        duration_ms = (otel_span.end_time - otel_span.start_time) / 1e6
    
    # Extract status
    status = SpanStatus.UNSET
    status_message = None
    if otel_span.status:
        status_code = str(otel_span.status.status_code)
        if "OK" in status_code:
            status = SpanStatus.OK
        elif "ERROR" in status_code:
            status = SpanStatus.ERROR
        status_message = otel_span.status.description
    
    # Parse attributes
    raw_attrs = dict(otel_span.attributes) if otel_span.attributes else {}
    
    # Extract OpenInference attributes
    oi_attrs = OpenInferenceAttributes(
        input_value=raw_attrs.pop("input.value", None),
        input_mime_type=raw_attrs.pop("input.mime_type", None),
        output_value=raw_attrs.pop("output.value", None),
        output_mime_type=raw_attrs.pop("output.mime_type", None),
        llm_model_name=raw_attrs.pop("llm.model_name", None),
        llm_token_count_prompt=raw_attrs.pop("llm.token_count.prompt", None),
        llm_token_count_completion=raw_attrs.pop("llm.token_count.completion", None),
        llm_token_count_total=raw_attrs.pop("llm.token_count.total", None),
        tool_name=raw_attrs.pop("tool.name", None),
        tool_description=raw_attrs.pop("tool.description", None),
    )
    
    # Extract events
    events = []
    for event in otel_span.events:
        events.append({
            "name": event.name,
            "timestamp": datetime.fromtimestamp(
                event.timestamp / 1e9
            ).isoformat() if event.timestamp else None,
            "attributes": dict(event.attributes) if event.attributes else {}
        })
    
    # Get service name from resource
    service_name = None
    if otel_span.resource and otel_span.resource.attributes:
        service_name = otel_span.resource.attributes.get("service.name")
    
    return SpanRecord(
        name=otel_span.name,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        start_time=start_time,
        end_time=end_time,
        duration_ms=duration_ms,
        status=status,
        status_message=status_message,
        service_name=service_name,
        openinference=oi_attrs,
        attributes=raw_attrs,
        events=events,
    )
