"""Turn a configure-stage selection into run_evaluation.py argv lists.

One subprocess per selected layer. argv is always a list — never shell=True,
never string interpolation of user-controlled text.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.config import LAYERS_BY_KEY

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUN_EVALUATION = _REPO_ROOT / "run_evaluation.py"


def _python() -> str:
    return sys.executable or "python3"


def build_layer_command(
    layer_key: str,
    selection: dict,
    trace_path: str,
    output_root: str,
    run_id: str,
) -> list[str]:
    layer = LAYERS_BY_KEY[layer_key]
    argv = [
        _python(),
        str(_RUN_EVALUATION),
        "--layer",
        layer.key,
        "-t",
        str(trace_path),
        "-o",
        str(output_root),
        "--run-id",
        run_id,
    ]

    layer_selection = selection.get(layer_key, {})

    if layer.metrics_flag and layer.metrics:
        chosen = layer_selection.get("metrics")
        if chosen:
            argv.append(layer.metrics_flag)
            argv.extend(chosen)

    if layer.key == "artifact":
        stages = layer_selection.get("metrics", [])
        all_stage_keys = {m.key for m in layer.metrics}
        if not stages or set(stages) >= all_stage_keys:
            argv.extend(["--artifact-step", "all"])
        else:
            argv.extend(["--artifact-step", "all"])

        if layer_selection.get("no_llm_polish"):
            argv.append("--no-llm-polish")
        if layer_selection.get("code_eval"):
            argv.append("--code-eval")
        if layer_selection.get("skip_cognitive"):
            argv.append("--skip-cognitive")
        if layer_selection.get("skip_infogain"):
            argv.append("--skip-infogain")

        code_eval_mode = layer_selection.get("code_eval_mode")
        if code_eval_mode and code_eval_mode != "judge":
            argv.extend(["--code-eval-mode", code_eval_mode])
        if layer_selection.get("code_eval_benchmarks"):
            argv.append("--code-eval-benchmarks")
        code_blocks = layer_selection.get("code_blocks_file")
        if code_blocks:
            argv.extend(["--code-blocks", str(code_blocks)])
        tool_opp_model = layer_selection.get("tool_opp_model")
        if tool_opp_model:
            argv.extend(["--tool-opp-model", str(tool_opp_model)])
        model = layer_selection.get("model")
        if model:
            argv.extend(["-m", str(model)])

    return argv


def build_commands(
    selection: dict,
    trace_path: str,
    output_root: str,
    run_id: str,
) -> list[tuple[str, list[str]]]:
    commands: list[tuple[str, list[str]]] = []
    for layer_key, layer_selection in selection.items():
        if not isinstance(layer_selection, dict):
            continue
        if not layer_selection.get("enabled"):
            continue
        commands.append(
            (layer_key, build_layer_command(layer_key, selection, trace_path, output_root, run_id))
        )
    return commands
