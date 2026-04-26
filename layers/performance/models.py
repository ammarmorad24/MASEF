"""Data models for the Performance & Resource Evaluation Layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SpanTiming:
    """Per-span performance record extracted from trace data."""

    span_id: str
    span_name: str
    span_kind: str  # LLM, TOOL, CHAIN
    start_time: str | None = None
    end_time: str | None = None
    duration_ms: float | None = None
    agent_name: str | None = None
    tool_name: str | None = None
    model_name: str | None = None
    token_prompt: int | None = None
    token_completion: int | None = None
    token_total: int | None = None
    token_reasoning: int | None = None
    status: str = "OK"
    parent_span_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in {
            "span_id": self.span_id,
            "span_name": self.span_name,
            "span_kind": self.span_kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "agent_name": self.agent_name,
            "tool_name": self.tool_name,
            "model_name": self.model_name,
            "token_prompt": self.token_prompt,
            "token_completion": self.token_completion,
            "token_total": self.token_total,
            "token_reasoning": self.token_reasoning,
            "status": self.status,
            "parent_span_id": self.parent_span_id,
        }.items() if v is not None}


@dataclass
class AgentPerformance:
    """Per-agent aggregated performance metrics."""

    agent_name: str
    invocations: int = 0
    total_duration_ms: float = 0.0
    avg_duration_ms: float | None = None
    min_duration_ms: float | None = None
    max_duration_ms: float | None = None
    p50_duration_ms: float | None = None
    p95_duration_ms: float | None = None
    total_tokens_prompt: int = 0
    total_tokens_completion: int = 0
    total_tokens_total: int = 0
    total_tokens_reasoning: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    models_used: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in {
            "agent_name": self.agent_name,
            "invocations": self.invocations,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "avg_duration_ms": round(self.avg_duration_ms, 3) if self.avg_duration_ms is not None else None,
            "min_duration_ms": round(self.min_duration_ms, 3) if self.min_duration_ms is not None else None,
            "max_duration_ms": round(self.max_duration_ms, 3) if self.max_duration_ms is not None else None,
            "p50_duration_ms": round(self.p50_duration_ms, 3) if self.p50_duration_ms is not None else None,
            "p95_duration_ms": round(self.p95_duration_ms, 3) if self.p95_duration_ms is not None else None,
            "total_tokens_prompt": self.total_tokens_prompt,
            "total_tokens_completion": self.total_tokens_completion,
            "total_tokens_total": self.total_tokens_total,
            "total_tokens_reasoning": self.total_tokens_reasoning,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "models_used": self.models_used,
        }.items() if v is not None or k in ("agent_name", "invocations")}


@dataclass
class ToolPerformance:
    """Per-tool aggregated performance metrics."""

    tool_name: str
    invocations: int = 0
    total_duration_ms: float = 0.0
    avg_duration_ms: float | None = None
    min_duration_ms: float | None = None
    max_duration_ms: float | None = None
    success_count: int = 0
    failure_count: int = 0
    calling_agents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in {
            "tool_name": self.tool_name,
            "invocations": self.invocations,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "avg_duration_ms": round(self.avg_duration_ms, 3) if self.avg_duration_ms is not None else None,
            "min_duration_ms": round(self.min_duration_ms, 3) if self.min_duration_ms is not None else None,
            "max_duration_ms": round(self.max_duration_ms, 3) if self.max_duration_ms is not None else None,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "calling_agents": self.calling_agents,
        }.items() if v is not None or k in ("tool_name", "invocations")}


@dataclass
class SessionPerformance:
    """Per-session aggregated performance metrics."""

    session_id: str
    total_duration_ms: float = 0.0
    agent_performances: dict[str, AgentPerformance] = field(default_factory=dict)
    tool_performances: dict[str, ToolPerformance] = field(default_factory=dict)
    span_timings: list[SpanTiming] = field(default_factory=list)
    total_tokens_prompt: int = 0
    total_tokens_completion: int = 0
    total_tokens_total: int = 0
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    start_time: str | None = None
    end_time: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "total_tokens_prompt": self.total_tokens_prompt,
            "total_tokens_completion": self.total_tokens_completion,
            "total_tokens_total": self.total_tokens_total,
            "total_llm_calls": self.total_llm_calls,
            "total_tool_calls": self.total_tool_calls,
            "agent_performances": {
                name: perf.to_dict() for name, perf in self.agent_performances.items()
            },
            "tool_performances": {
                name: perf.to_dict() for name, perf in self.tool_performances.items()
            },
            "span_timings": [st.to_dict() for st in self.span_timings],
        }


@dataclass
class PerformanceLayerResult:
    """Top-level container for the performance layer extraction."""

    framework_name: str = ""
    sessions: list[SessionPerformance] = field(default_factory=list)
    total_duration_ms: float = 0.0
    runtime_monitoring: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "layer": "performance",
            "framework_name": self.framework_name,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "total_sessions": len(self.sessions),
            "sessions": [s.to_dict() for s in self.sessions],
        }
        if self.runtime_monitoring is not None:
            result["runtime_monitoring"] = self.runtime_monitoring
        return result
