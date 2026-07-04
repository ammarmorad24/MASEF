from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path("evaluation_output")


@dataclass(frozen=True)
class RunLayout:
    output_root: Path
    example_name: str
    example_dir: Path
    manifest_path: Path
    trace_info_path: Path
    agents_output_path: Path
    tools_output_path: Path
    artifact_output_path: Path
    fact_table_path: Path
    artifact_scores_path: Path
    artifact_per_agent_path: Path
    artifact_mas_path: Path
    artifact_code_eval_path: Path
    # Layer traces outputs (rich I/O with span linkage)
    artifact_layer_traces_path: Path
    agents_layer_traces_path: Path
    tools_layer_traces_path: Path
    # Performance layer outputs
    performance_layer_traces_path: Path

    def agent_metric_path(self, metric_name: str) -> Path:
        return self.example_dir / f"agents_{metric_name}.json"

    def tool_metric_path(self, metric_name: str) -> Path:
        return self.example_dir / f"tools_{metric_name}.json"

    def performance_metric_path(self, metric_name: str) -> Path:
        return self.example_dir / f"performance_{metric_name}.json"


def _extract_example_name(trace_file: str | Path | None = None, run_id: str | None = None) -> str:
    if run_id:
        return run_id
    if not trace_file:
        return "manual"

    # Prefer framework name encoded in trace payload when available.
    # This keeps outputs stable even when the file name is generic (e.g., latest_trace.json).
    try:
        payload = json.loads(Path(trace_file).read_text(encoding="utf-8"))
        framework_name = (
            payload.get("framework_name")
            or payload.get("agents_registry", {}).get("framework_name")
            or payload.get("tools_registry", {}).get("framework_name")
        )
        if isinstance(framework_name, str) and framework_name.strip():
            return framework_name.strip()
    except Exception:
        pass

    stem = Path(trace_file).stem
    examples_dir = Path(__file__).resolve().parent.parent.parent / "examples"
    if examples_dir.is_dir():
        for entry in sorted(examples_dir.iterdir(), key=lambda p: len(p.name), reverse=True):
            if entry.is_dir() and not entry.name.startswith(("_", ".")) and stem.startswith(entry.name):
                return entry.name
    return stem


def _create_layout(output_root: Path, example_name: str) -> RunLayout:
    example_dir = output_root / example_name
    example_dir.mkdir(parents=True, exist_ok=True)

    return RunLayout(
        output_root=output_root,
        example_name=example_name,
        example_dir=example_dir,
        manifest_path=example_dir / "manifest.json",
        trace_info_path=example_dir / "trace_info.json",
        agents_output_path=example_dir / "agents_layer_output.json",
        tools_output_path=example_dir / "tools_layer_output.json",
        artifact_output_path=example_dir / "artifact_layer_output.json",
        fact_table_path=example_dir / "fact_table.json",
        artifact_scores_path=example_dir / "artifact_scores.json",
        artifact_per_agent_path=example_dir / "artifact_per_agent_scoring.json",
        artifact_mas_path=example_dir / "artifact_mas_scoring.json",
        artifact_code_eval_path=example_dir / "artifact_code_eval.json",
        # Layer traces outputs
        artifact_layer_traces_path=example_dir / "artifact_layer_traces.json",
        agents_layer_traces_path=example_dir / "agents_layer_traces.json",
        tools_layer_traces_path=example_dir / "tools_layer_traces.json",
        # Performance layer outputs
        performance_layer_traces_path=example_dir / "performance_layer_traces.json",
    )


def ensure_run_layout(
    output_root: str | Path | None = None,
    *,
    trace_file: str | Path | None = None,
    run_id: str | None = None,
) -> RunLayout:
    root = Path(output_root) if output_root else DEFAULT_OUTPUT_ROOT
    return _create_layout(root, _extract_example_name(trace_file=trace_file, run_id=run_id))


def infer_run_layout(
    artifact_path: str | Path,
    output_root: str | Path | None = None,
    *,
    run_id: str | None = None,
) -> RunLayout:
    path = Path(artifact_path).resolve()
    expected_root = Path(output_root).resolve() if output_root else DEFAULT_OUTPUT_ROOT.resolve()
    example_dir = path.parent
    if example_dir.parent == expected_root:
        return _create_layout(expected_root, example_dir.name)
    return ensure_run_layout(output_root=output_root, run_id=run_id)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return target


def update_run_manifest(
    layout: RunLayout,
    *,
    trace_file: str | Path | None = None,
    selected_layers: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    manifest: dict[str, Any] = {}
    if layout.manifest_path.exists():
        manifest = json.loads(layout.manifest_path.read_text(encoding="utf-8"))

    # Auto-discover layers from existing trace files on disk
    discovered_layers: list[str] = list(manifest.get("layers") or [])
    if selected_layers:
        discovered_layers.extend(selected_layers)
    known_prefixes = {"artifact", "performance", "agents", "tools"}
    for prefix in known_prefixes:
        trace_path = layout.example_dir / f"{prefix}_layer_traces.json"
        if prefix not in discovered_layers and trace_path.is_file():
            discovered_layers.append(prefix)

    manifest.update(
        {
            "example_name": layout.example_name,
            "updated_at": datetime.now().isoformat(),
            "trace_file": str(trace_file) if trace_file else manifest.get("trace_file"),
            "layers": sorted(set(discovered_layers)),
            "paths": {
                "agents": str(layout.agents_output_path),
                "tools": str(layout.tools_output_path),
                "artifact": str(layout.artifact_output_path),
                "fact_table": str(layout.fact_table_path),
                "artifact_scores": str(layout.artifact_scores_path),
                "artifact_per_agent_scoring": str(layout.artifact_per_agent_path),
                "artifact_mas_scoring": str(layout.artifact_mas_path),
                "artifact_code_eval": str(layout.artifact_code_eval_path),
                "artifact_layer_traces": str(layout.artifact_layer_traces_path),
                "agents_layer_traces": str(layout.agents_layer_traces_path),
                "tools_layer_traces": str(layout.tools_layer_traces_path),
                "performance_layer_traces": str(layout.performance_layer_traces_path),
            },
        }
    )

    if extra:
        manifest.update(extra)

    write_json(layout.manifest_path, manifest)

    if trace_file:
        write_json(
            layout.trace_info_path,
            {
                "example_name": layout.example_name,
                "trace_file": str(trace_file),
                "recorded_at": datetime.now().isoformat(),
            },
        )