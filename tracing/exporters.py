"""
Trace Exporters
===============
Custom span exporters for different output formats.

Currently supports:
- FileSpanExporter: Exports to JSON file (default for evaluation)

To add new exporters (e.g., for databases, APIs):
1. Subclass SpanExporter
2. Implement export() and shutdown()
3. Register in get_exporter()
"""

import json
from pathlib import Path
from typing import Optional, List, Callable
from datetime import datetime

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from tracing.schemas import SpanRecord, TraceSession, serialize_span


class FileSpanExporter(SpanExporter):
    """
    Exports spans to a JSON file for offline evaluation.
    
    Features:
    - Writes structured SpanRecord data (not raw OTel format)
    - Supports custom transform functions for preprocessing
    - Can group spans by trace_id into sessions
    
    Usage:
        exporter = FileSpanExporter(
            file_path="traces/latest.json",
            group_by_session=True,
            transform_fn=my_custom_transform
        )
    """
    
    def __init__(
        self,
        file_path: str = "latest_trace.json",
        group_by_session: bool = False,
        transform_fn: Optional[Callable[[SpanRecord], SpanRecord]] = None,
        pretty_print: bool = True,
    ):
        """
        Initialize the file exporter.
        
        Args:
            file_path: Output JSON file path
            group_by_session: If True, group spans by trace_id 
            transform_fn: Optional function to transform each span before export
            pretty_print: If True, format JSON with indentation
        """
        self.file_path = Path(file_path)
        self.group_by_session = group_by_session
        self.transform_fn = transform_fn
        self.pretty_print = pretty_print
        
        # Internal storage
        self._spans: List[SpanRecord] = []
        self._sessions: dict = {}  # trace_id -> TraceSession
        self._metadata: dict = {}  # Custom metadata (e.g. registries)
        
        # Ensure parent directory exists
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
    
    def export(self, spans) -> SpanExportResult:
        """
        Export a batch of spans.
        
        Args:
            spans: Sequence of ReadableSpan from OpenTelemetry
            
        Returns:
            SpanExportResult.SUCCESS or FAILURE
        """
        try:
            for otel_span in spans:
                # Convert to our schema
                span_record = serialize_span(otel_span)
                
                # Apply custom transform if provided
                if self.transform_fn:
                    span_record = self.transform_fn(span_record)
                
                self._spans.append(span_record)
                
                # Group by session if enabled
                if self.group_by_session:
                    trace_id = span_record.trace_id
                    if trace_id not in self._sessions:
                        self._sessions[trace_id] = TraceSession(
                            session_id=trace_id[:16],  # Short ID
                            trace_id=trace_id,
                            start_time=span_record.start_time,
                        )
                    self._sessions[trace_id].spans.append(span_record)
                    
                    # Update session timing from spans
                    session = self._sessions[trace_id]
                    if span_record.end_time:
                        if not session.end_time or span_record.end_time > session.end_time:
                            session.end_time = span_record.end_time
                    if span_record.start_time:
                        if not session.start_time or span_record.start_time < session.start_time:
                            session.start_time = span_record.start_time
                    if session.start_time and session.end_time:
                        try:
                            from datetime import datetime
                            start_dt = datetime.fromisoformat(session.start_time)
                            end_dt = datetime.fromisoformat(session.end_time)
                            session.duration_ms = (end_dt - start_dt).total_seconds() * 1000
                        except (ValueError, TypeError):
                            pass
            
            # Write to file
            self._write_to_file()
            
            return SpanExportResult.SUCCESS
            
        except Exception as e:
            print(f"[FileSpanExporter] Export error: {e}")
            return SpanExportResult.FAILURE
    
    def set_metadata(self, **metadata):
        """
        Attach metadata dicts to be included in the trace export.
        
        Use this to inject static information like agent/tool registries
        that provide context for evaluation alongside the dynamic spans.
        
        Args:
            **metadata: Key-value pairs to include at the top level of the JSON.
                        e.g. set_metadata(agents_registry={...}, tools_registry={...})
        """
        self._metadata.update(metadata)
    
    def _write_to_file(self):
        """Write current data to the JSON file."""
        if self.group_by_session:
            # Export as sessions
            data = {
                "export_time": datetime.now().isoformat(),
            }
            # Inject metadata (registries) right after export_time
            data.update(self._metadata)
            data.update({
                "session_count": len(self._sessions),
                "span_count": len(self._spans),
                "sessions": [s.to_dict() for s in self._sessions.values()]
            })
        else:
            # Export as flat list of spans
            data = {
                "export_time": datetime.now().isoformat(),
            }
            data.update(self._metadata)
            data.update({
                "span_count": len(self._spans),
                "spans": [s.to_dict() for s in self._spans]
            })
        
        indent = 2 if self.pretty_print else None
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False, default=str)

        # Also write final output(s) to markdown for quick inspection.
        self._write_final_outputs_markdown()

    def _extract_session_final_output(self, session: TraceSession) -> Optional[str]:
        """Extract the best available final output text from a session."""
        # Prefer root span output (top-level query span usually has final answer).
        for span in session.spans:
            if span.parent_span_id is None:
                output_value = span.openinference.output_value
                if output_value:
                    return str(output_value)

        # Fallback: use the latest span that has output.
        for span in reversed(session.spans):
            output_value = span.openinference.output_value
            if output_value:
                return str(output_value)

        return None

    def _write_final_outputs_markdown(self):
        """Write extracted final outputs into traces/final_outputs/<trace_name>.md."""
        out_dir = Path("traces") / "final_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = out_dir / f"{self.file_path.stem}.md"

        lines = [f"# Final Outputs for {self.file_path.name}", ""]

        if self._sessions:
            sessions = list(self._sessions.values())
            for session in sessions:
                lines.append(f"## Session {session.session_id}")
                lines.append("")
                final_output = self._extract_session_final_output(session)
                if final_output:
                    lines.append(final_output)
                else:
                    lines.append("(No final output captured for this session.)")
                lines.append("")
                lines.append("---")
                lines.append("")
        else:
            lines.append("(No session data available yet.)")
            lines.append("")

        with open(out_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines).rstrip() + "\n")
    
    def shutdown(self):
        """Cleanup on shutdown."""
        # Final write
        self._write_to_file()
    
    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Force flush pending spans."""
        self._write_to_file()
        return True
    
    def clear(self):
        """Clear all stored spans (useful between test runs)."""
        self._spans.clear()
        self._sessions.clear()
        self._metadata.clear()
    
    def get_spans(self) -> List[SpanRecord]:
        """Get all collected spans."""
        return self._spans.copy()
    
    def get_sessions(self) -> List[TraceSession]:
        """Get all collected sessions."""
        return list(self._sessions.values())


# Registry of available exporters
_EXPORTER_REGISTRY = {
    "file": FileSpanExporter,
    # Add more exporters here:
    # "console": ConsoleSpanExporter,
    # "postgres": PostgresSpanExporter,
    # "elasticsearch": ElasticsearchSpanExporter,
}


def get_exporter(
    exporter_type: str = "file",
    **kwargs
) -> SpanExporter:
    """
    Factory function to get an exporter by type.
    
    Args:
        exporter_type: One of "file", "console", etc.
        **kwargs: Arguments passed to the exporter constructor
        
    Returns:
        Configured SpanExporter instance
        
    Example:
        exporter = get_exporter(
            "file",
            file_path="output/traces.json",
            group_by_session=True
        )
    """
    if exporter_type not in _EXPORTER_REGISTRY:
        available = ", ".join(_EXPORTER_REGISTRY.keys())
        raise ValueError(
            f"Unknown exporter type: {exporter_type}. "
            f"Available: {available}"
        )
    
    exporter_class = _EXPORTER_REGISTRY[exporter_type]
    return exporter_class(**kwargs)
