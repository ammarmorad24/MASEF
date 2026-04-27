"""Generate a handcrafted telemetry trace with a JSON schema violation.

This scenario simulates an LLM-based game option generator that is instructed
to return JSON, but outputs natural language text instead.

Usage:
	python examples/manual_common_scenario/generate_sim.py
	python examples/manual_common_scenario/generate_sim.py --output traces/manual_schema_violation_trace.json
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT_DIR / "traces" / "manual_schema_violation_trace.json"


def _iso(ts: datetime) -> str:
	return ts.isoformat(timespec="microseconds")


def _span(
	*,
	name: str,
	trace_id: str,
	span_id: str,
	parent_span_id: str | None,
	start: datetime,
	end: datetime,
	kind: str,
	oi_kind: str,
	input_value: str,
	output_value: str,
	metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
	return {
		"name": name,
		"trace_id": trace_id,
		"span_id": span_id,
		"parent_span_id": parent_span_id,
		"start_time": _iso(start),
		"end_time": _iso(end),
		"duration_ms": (end - start).total_seconds() * 1000,
		"status": "OK",
		"status_message": None,
		"kind": kind,
		"service_name": "mas-example-manual_common_scenario",
		"openinference": {
			"input_value": input_value,
			"input_mime_type": "application/json",
			"output_value": output_value,
			"output_mime_type": "application/json",
		},
		"attributes": {
			"session.id": "manual-schema-session-001",
			"metadata": json.dumps(metadata or {}),
			"openinference.span.kind": oi_kind,
		},
		"events": [],
		"eval_metadata": {},
	}


def build_trace() -> dict[str, Any]:
	"""Build one-session trace with an intentional non-JSON output."""
	t0 = datetime.now(UTC)
	t1 = t0 + timedelta(milliseconds=20)
	t2 = t1 + timedelta(milliseconds=120)
	t3 = t2 + timedelta(milliseconds=10)

	trace_id = "11111111111111111111111111111111"
	root_span_id = "aaaaaaaaaaaaaaaa"
	llm_span_id = "bbbbbbbbbbbbbbbb"
	chain_span_id = "cccccccccccccccc"

	user_prompt = (
		"Generate 3 game options for an LLM-driven game. "
		"Return ONLY valid JSON with this exact schema: "
		'{"options":[{"id":"string","title":"string","difficulty":"easy|medium|hard"}]}'
	)

	# Intentionally natural-language output instead of JSON.
	non_json_output = (
		"Here are three fun game options: 1) Dragon Siege for advanced players, "
		"2) Treasure Run for beginners, and 3) Puzzle Arena for medium difficulty."
	)

	root_span = _span(
		name="game_options_workflow",
		trace_id=trace_id,
		span_id=root_span_id,
		parent_span_id=None,
		start=t0,
		end=t3,
		kind="INTERNAL",
		oi_kind="CHAIN",
		input_value=user_prompt,
		output_value=non_json_output,
		metadata={
			"thread_id": "manual-schema-session-001",
			"langgraph_step": 1,
			"langgraph_node": "game_options_generator",
		},
	)

	llm_span = _span(
		name="ChatOpenAI",
		trace_id=trace_id,
		span_id=llm_span_id,
		parent_span_id=chain_span_id,
		start=t1,
		end=t2,
		kind="INTERNAL",
		oi_kind="LLM",
		input_value=json.dumps({"messages": [{"role": "user", "content": user_prompt}]}),
		output_value=non_json_output,
		metadata={
			"thread_id": "manual-schema-session-001",
			"langgraph_step": 1,
			"langgraph_node": "game_options_generator",
			"ls_model_name": "manual-simulated-model",
		},
	)

	chain_span = _span(
		name="game_options_generator",
		trace_id=trace_id,
		span_id=chain_span_id,
		parent_span_id=root_span_id,
		start=t1,
		end=t2,
		kind="INTERNAL",
		oi_kind="CHAIN",
		input_value=user_prompt,
		output_value=non_json_output,
		metadata={
			"thread_id": "manual-schema-session-001",
			"langgraph_step": 1,
			"langgraph_node": "game_options_generator",
		},
	)

	spans = [root_span, llm_span, chain_span]
	session = {
		"session_id": "manual-schema-session-001",
		"trace_id": trace_id,
		"start_time": _iso(t0),
		"end_time": _iso(t3),
		"duration_ms": (t3 - t0).total_seconds() * 1000,
		"input_query": user_prompt,
		"final_output": non_json_output,
		"route_taken": "game_options_generator_agent",
		"spans": spans,
	}

	trace = {
		"export_time": _iso(datetime.now(UTC)),
		"agents_registry": {
			"framework_name": "manual_common_scenario",
			"total_agents": 1,
			"agents": [
				{
					"agent_name": "game_options_generator_agent",
					"description": "Generates candidate game options in a strict JSON schema",
					"system_prompt": (
						"You generate game options. Return ONLY valid JSON with key 'options'."
					),
					"tools_bound": [],
					"node_name": "game_options_generator",
					"factory_function": "manual_simulation",
					"can_communicate_with": [],
					"participated": True,
				}
			],
		},
		"tools_registry": {
			"framework_name": "manual_common_scenario",
			"total_tools": 0,
			"tools": [],
		},
		"communication_graph": {
			"entry_point": "game_options_generator_agent",
			"terminal_agents": ["game_options_generator_agent"],
			"total_edges": 0,
			"edges": [],
			"adjacency_list": {"game_options_generator_agent": []},
		},
		"session_count": 1,
		"span_count": len(spans),
		"sessions": [session],
	}
	return trace


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Generate a handcrafted schema-violation telemetry trace."
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=DEFAULT_OUTPUT,
		help=f"Output path for trace JSON (default: {DEFAULT_OUTPUT.as_posix()})",
	)
	args = parser.parse_args()

	trace = build_trace()
	args.output.parent.mkdir(parents=True, exist_ok=True)
	with args.output.open("w", encoding="utf-8") as fh:
		json.dump(trace, fh, indent=2)

	print(f"Manual trace written to: {args.output}")


if __name__ == "__main__":
	main()
