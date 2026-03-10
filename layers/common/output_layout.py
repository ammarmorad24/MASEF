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
    runs_root: Path
    run_id: str
    run_dir: Path
    manifest_path: Path
    trace_info_path: Path
    agents_dir: Path
    agents_output_path: Path
    agents_metrics_dir: Path
    tools_dir: Path
    tools_output_path: Path
    tools_metrics_dir: Path
    artifact_dir: Path
    artifact_facts_dir: Path
    fact_table_path: Path
    artifact_metrics_dir: Path
    hallucination_path: Path
    roscoe_path: Path


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_run_id(trace_file: str | Path | None = None, run_id: str | None = None) -> str:
    if run_id:
        return run_id
    trace_stem = Path(trace_file).stem if trace_file else "manual"
    return f"{trace_stem}_{_timestamp()}"


def _create_layout(output_root: Path, run_id: str) -> RunLayout:
    runs_root = output_root / "runs"
    run_dir = runs_root / run_id
    agents_dir = run_dir / "agents"
    tools_dir = run_dir / "tools"
    artifact_dir = run_dir / "artifact"
    artifact_facts_dir = artifact_dir / "facts"
    artifact_metrics_dir = artifact_dir / "metrics"

    for directory in (
        runs_root,
        run_dir,
        agents_dir,
        agents_dir / "metrics",
        tools_dir,
        tools_dir / "metrics",
        artifact_dir,
        artifact_facts_dir,
        artifact_metrics_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    return RunLayout(
        output_root=output_root,
        runs_root=runs_root,
        run_id=run_id,
        run_dir=run_dir,
        manifest_path=run_dir / "manifest.json",
        trace_info_path=run_dir / "trace_info.json",
        agents_dir=agents_dir,
        agents_output_path=agents_dir / "layer_output.json",
        agents_metrics_dir=agents_dir / "metrics",
        tools_dir=tools_dir,
        tools_output_path=tools_dir / "layer_output.json",
        tools_metrics_dir=tools_dir / "metrics",
        artifact_dir=artifact_dir,
        artifact_facts_dir=artifact_facts_dir,
        fact_table_path=artifact_facts_dir / "fact_table.json",
        artifact_metrics_dir=artifact_metrics_dir,
        hallucination_path=artifact_metrics_dir / "hallucination.json",
        roscoe_path=artifact_metrics_dir / "roscoe.json",
    )


def ensure_run_layout(
    output_root: str | Path | None = None,
    *,
    trace_file: str | Path | None = None,
    run_id: str | None = None,
) -> RunLayout:
    root = Path(output_root) if output_root else DEFAULT_OUTPUT_ROOT
    return _create_layout(root, build_run_id(trace_file=trace_file, run_id=run_id))


def infer_run_layout(
    artifact_path: str | Path,
    output_root: str | Path | None = None,
    *,
    run_id: str | None = None,
) -> RunLayout:
    path = Path(artifact_path).resolve()
    for parent in path.parents:
        if parent.parent.name == "runs":
            return _create_layout(parent.parent.parent, parent.name)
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

    manifest.update(
        {
            "run_id": layout.run_id,
            "updated_at": datetime.now().isoformat(),
            "trace_file": str(trace_file) if trace_file else manifest.get("trace_file"),
            "layers": sorted(set((manifest.get("layers") or []) + (selected_layers or []))),
            "paths": {
                "agents": str(layout.agents_output_path),
                "tools": str(layout.tools_output_path),
                "fact_table": str(layout.fact_table_path),
                "hallucination": str(layout.hallucination_path),
                "roscoe": str(layout.roscoe_path),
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
                "run_id": layout.run_id,
                "trace_file": str(trace_file),
                "recorded_at": datetime.now().isoformat(),
            },
        )