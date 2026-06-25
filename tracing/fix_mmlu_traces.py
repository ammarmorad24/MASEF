"""Fix annotated MMLU traces to be schema-valid and artifact-layer ready.

Reads traces/annotated_mmlu_traces/mmlu_trace_*.json and writes a normalized
copy under traces/annotated_mmlu_traces_fixed/ of the same name.

Transforms applied per file:
  1. tools_registry.tools[].name -> tool_name (schema requirement).
  2. Merge each pair of TOOL spans (python_execution + python_output) into
     one TOOL span carrying tool.input AND tool.output (+ tool.exit_code).
  3. Promote message spans to CHAIN spans with openinference fields.
  4. Synthesize one session root with session_id, input_query, final_output,
     and wrap spans inside sessions[] so the file satisfies the JSON-Schema.
  5. Add schema_version "1.0".

Run:
    python tracing/fix_mmlu_traces.py
        [--in traces/annotated_mmlu_traces]
        [--out traces/annotated_mmlu_traces_fixed]
        [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SRC_DIR_DEFAULT = "traces/annotated_mmlu_traces"
DST_DIR_DEFAULT = "traces/annotated_mmlu_traces_fixed"
SCHEMA_VERSION = "1.0"


def _fix_tools_registry(reg):
    """Rename each tool name key to tool_name (schema requirement)."""
    out = dict(reg)
    tools = []
    for t in reg.get("tools", []):
        nt = dict(t)
        if "tool_name" not in nt and "name" in nt:
            nt["tool_name"] = nt.pop("name")
        tools.append(nt)
    out["tools"] = tools
    return out


def _fix_agents_registry(reg):
    """Coerce null system_prompt to a string so the L0 schema validates."""
    out = dict(reg)
    agents = []
    for a in reg.get("agents", []):
        na = dict(a)
        if na.get("system_prompt") is None:
            na["system_prompt"] = na.get("description") or ""
        agents.append(na)
    out["agents"] = agents
    return out


def _merge_tool_spans(spans):
    """Merge split tool spans (execution + output) into one.

    The execution span has tool.input but no tool.output.
    The output span has tool.output but no tool.input.
    They share the same tool.name and appear in sequence but may have
    DIFFERENT parent_span_ids, so we match by tool.name adjacency:
    for each execution span, find the next output span with the same
    tool.name and fold its data in.
    """
    # Collect indices of output-only TOOL spans keyed by tool.name
    # (ordered list so we can pop the first match for each exec span)
    output_indices_by_name = {}
    for i, s in enumerate(spans):
        attrs = s.get("attributes", {})
        if (s.get("span_kind") == "TOOL"
                and "tool.output" in attrs
                and "tool.input" not in attrs):
            tname = attrs.get("tool.name", "")
            output_indices_by_name.setdefault(tname, []).append(i)

    merged = []
    drop_indices = set()
    for i, s in enumerate(spans):
        attrs = s.get("attributes", {})
        is_exec = (
            s.get("span_kind") == "TOOL"
            and "tool.input" in attrs
            and "tool.output" not in attrs
        )
        if is_exec:
            tname = attrs.get("tool.name", "")
            candidates = output_indices_by_name.get(tname, [])
            # Find the first output span that comes after this exec span
            out_idx = None
            for ci, idx in enumerate(candidates):
                if idx > i:
                    out_idx = idx
                    candidates.pop(ci)
                    break
            ns = dict(s)
            ns["attributes"] = dict(attrs)
            if out_idx is not None:
                o_attrs = spans[out_idx].get("attributes", {})
                ns["attributes"]["tool.output"] = o_attrs.get("tool.output", "")
                if "tool.exit_code" in o_attrs:
                    ns["attributes"]["tool.exit_code"] = o_attrs["tool.exit_code"]
                drop_indices.add(out_idx)
            merged.append(ns)
        else:
            merged.append(s)

    return [s for i, s in enumerate(merged) if i not in drop_indices]


def _to_otel_span(s, fallback_time="", root_span_id=None):
    """Convert one flat MAS span into an OTel/OpenInference span.

    Ensures every span has start_time, end_time, parent_span_id so the
    L1 capability check (has_span_tree) passes.
    """
    ns = dict(s)
    attrs = dict(s.get("attributes", {}))
    oi = dict(s.get("openinference", {}))
    kind = s.get("span_kind")

    if kind == "TOOL":
        tool_name = attrs.get("tool.name") or s.get("name", "unknown_tool")
        attrs["openinference.span.kind"] = "TOOL"
        attrs["tool_name"] = tool_name
        ns["kind"] = "INTERNAL"
        oi["tool_name"] = tool_name
        oi["input_value"] = attrs.get("tool.input", "")
        oi["output_value"] = attrs.get("tool.output", "")
    elif kind == "message":
        sender = attrs.get("mas.message.sender", "unknown_agent")
        content = attrs.get("mas.message.content", "")
        attrs["openinference.span.kind"] = "CHAIN"
        oi["agent_name"] = sender
        oi["output_value"] = content
        ns["name"] = sender
    elif kind == "CHAIN":
        attrs["openinference.span.kind"] = "CHAIN"

    # Guarantee L1 fields: start_time, end_time, parent_span_id
    if not ns.get("start_time"):
        ns["start_time"] = fallback_time
    if not ns.get("end_time"):
        ns["end_time"] = ns["start_time"]
    if "parent_span_id" not in ns:
        ns["parent_span_id"] = root_span_id

    ns["attributes"] = attrs
    ns["openinference"] = oi
    return ns


def _final_output(spans):
    """Extract final answer from Final_Decision span or last verifier message."""
    for s in spans:
        if s.get("name") == "Final_Decision":
            ov = s.get("attributes", {}).get("output_value")
            if ov:
                return str(ov)
    for s in reversed(spans):
        if s.get("span_kind") == "message":
            content = s.get("attributes", {}).get("mas.message.content", "")
            if content:
                return str(content)
    return ""


def fix_trace(raw):
    """Return a new dict that is schema-conformant and artifact-ready."""
    spans = raw.get("spans", [])

    input_query = raw.get("task", {}).get("description", "") or None
    final_out = _final_output(spans) or None

    merged = _merge_tool_spans(spans)

    # Compute fallback timestamp from the last span that has one
    fallback_time = raw.get("export_time", "")
    for s in merged:
        t = s.get("end_time") or s.get("start_time")
        if t:
            fallback_time = t

    # Find the first root CHAIN span to use as default parent
    root_span_id = None
    for s in merged:
        if s.get("parent_span_id") is None and s.get("span_kind") == "CHAIN":
            root_span_id = s.get("span_id")
            break

    otel_spans = [_to_otel_span(s, fallback_time, root_span_id) for s in merged]

    trace_id = ""
    if spans:
        trace_id = str(spans[0].get("trace_id", ""))
    session_id = raw.get("run_id") or ("mmlu-session-" + trace_id)

    fixed = dict(raw)
    fixed["schema_version"] = SCHEMA_VERSION
    fixed["agents_registry"] = _fix_agents_registry(raw.get("agents_registry", {}))
    if "tools_registry" in raw:
        fixed["tools_registry"] = _fix_tools_registry(raw["tools_registry"])

    fixed["sessions"] = [
        {
            "session_id": str(session_id),
            "trace_id": trace_id,
            "input_query": input_query,
            "final_output": final_out,
            "spans": otel_spans,
        }
    ]
    fixed["session_count"] = 1
    fixed["span_count"] = len(otel_spans)
    # Drop the flat spans list so _detect_format picks the OTel path
    fixed.pop("spans", None)
    return fixed


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fix MMLU traces for MASEF artifact layer")
    ap.add_argument("--in", dest="src", default=SRC_DIR_DEFAULT,
                     help="Input directory (default: %(default)s)")
    ap.add_argument("--out", dest="dst", default=DST_DIR_DEFAULT,
                     help="Output directory (default: %(default)s)")
    ap.add_argument("--limit", type=int, default=0,
                     help="Process at most N files (0 = all)")
    args = ap.parse_args(argv)

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)

    if not src_dir.is_dir():
        print(f"[ERROR] Source directory not found: {src_dir}")
        return 1

    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("mmlu_trace_*.json"))
    if args.limit > 0:
        files = files[: args.limit]

    ok = 0
    errors = 0
    for fpath in files:
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            fixed = fix_trace(raw)
            out_path = dst_dir / fpath.name
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(fixed, fh, indent=2, ensure_ascii=False)
            ok += 1
        except Exception as exc:
            print(f"[ERROR] {fpath.name}: {exc}")
            errors += 1

    print(f"[DONE] {ok} traces fixed -> {dst_dir}/  ({errors} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
