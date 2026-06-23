#!/usr/bin/env python
"""Top-level MASEF runner for one layer or all layers."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.config import add_config_args, config_from_args
from core.logging import add_logging_args, configure_from_args, get_logger
from core.registry import init_registry
from layers import config
from layers.agents.main import AVAILABLE_METRICS, DEFAULT_METRICS, run_agent_layer
from layers.artifact.main import ARTIFACT_STEPS, CODE_EVAL_MODES, run_artifact_layer
from layers.performance.main import run_performance_layer
from layers.performance.metrics import AVAILABLE_METRICS as PERF_AVAILABLE_METRICS
from layers.performance.metrics import DEFAULT_METRICS as PERF_DEFAULT_METRICS
from layers.tools.main import (
    AVAILABLE_METRICS as TOOL_AVAILABLE_METRICS,
    DEFAULT_METRICS as TOOL_DEFAULT_METRICS,
    run_tool_layer,
)

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one MASEF layer or the full evaluation stack."
    )
    # Shared logging + config flags (--quiet, --log-level, --config,
    # --judge-provider, --judge-model, --embedder-model, …)
    add_logging_args(parser)
    add_config_args(parser)
    parser.add_argument(
        "--layer",
        choices=["agents", "tools", "artifact", "performance", "all"],
        default="all",
        help="Which layer to run.",
    )
    parser.add_argument(
        "--artifact-step",
        choices=ARTIFACT_STEPS,
        default="all",
        help="Artifact sub-step when --layer artifact is selected.",
    )
    parser.add_argument("-t", "--trace-file", help="Trace JSON path.")
    parser.add_argument("-f", "--fact-table", help="Existing fact table JSON path.")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=config.DEFAULT_OUTPUT_DIR,
        help=f"Output root directory (default: {config.DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument(
        "--roscoe-groups",
        nargs="+",
        default=["semantic", "inference"],
        choices=["semantic", "inference"],
        help="ROSCOE score groups.",
    )
    parser.add_argument(
        "--mas-roscoe",
        action="store_true",
        default=False,
        help="Enable MAS ROSCOE multi-agent collective thought scoring.",
    )
    parser.add_argument(
        "--receval",
        action="store_true",
        default=False,
        help="Enable ReCEval cognitive reasoning metrics (PVI & InfoGain). Warning: Requires heavy GPU VRAM.",
    )
    parser.add_argument(
        "--receval-no-infogain",
        action="store_true",
        default=False,
        help="Disable the GPT-2-XL InfoGain calculation to save VRAM when running ReCEval.",
    )
    parser.add_argument(
        "--agent-metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        choices=list(AVAILABLE_METRICS),
        help="Agent metrics to compute when running the agent layer.",
    )
    parser.add_argument(
        "--tool-metrics",
        nargs="+",
        default=list(TOOL_DEFAULT_METRICS),
        choices=list(TOOL_AVAILABLE_METRICS),
        help="Tool metrics to compute when running the tool layer.",
    )
    parser.add_argument("-m", "--model", default=None, help="LLM model for fact polish.")
    parser.add_argument(
        "--tool-opp-model",
        default=None,
        help="LLM model for tool opportunity analysis (default: z-ai/glm4.7).",
    )
    parser.add_argument(
        "--fasttext-model",
        default=None,
        metavar="PATH",
        help="Path to a FastText .bin model file required by the UPR metric (e.g. cc.en.300.bin).",
    )
    parser.add_argument(
        "--code-eval-mode",
        choices=CODE_EVAL_MODES,
        default="judge",
        help="Code evaluation mode: judge, tests, or full (default: judge).",
    )
    parser.add_argument(
        "--code-blocks",
        dest="code_blocks_file",
        default=None,
        help="Pre-extracted code blocks JSON file (skip extraction from trace).",
    )
    parser.add_argument(
        "--code-eval-benchmarks",
        action="store_true",
        default=False,
        help="Include benchmark metrics (complexity, security) in code eval.",
    )
    parser.add_argument(
        "--no-llm-polish",
        action="store_true",
        default=False,
        help="Disable light LLM polish in trace-direct ROSCOE (fully deterministic).",
    )
    parser.add_argument(
        "--performance-metrics",
        nargs="+",
        default=list(PERF_DEFAULT_METRICS),
        choices=list(PERF_AVAILABLE_METRICS),
        help="Performance metrics to compute when running the performance layer.",
    )
    args = parser.parse_args()

    # Apply logging + initialise the shared MASEF registry. Doing this once
    # at the top of the entry point means every layer downstream sees the
    # same judge LLM, NLI and embedder.
    configure_from_args(args)
    init_registry(config_from_args(args), force=True)

    if args.layer in {"agents", "tools", "performance", "all"}:
        if not args.trace_file:
            parser.error("--trace-file is required for agents, tools, performance, or all layers.")
        if not os.path.exists(args.trace_file):
            parser.error(f"Trace file not found: {args.trace_file}")

    if args.layer == "artifact":
        if args.artifact_step in {"facts", "all"} and not args.trace_file:
            parser.error("Artifact facts/all requires --trace-file.")
        if args.artifact_step in {"roscoe"} and not args.fact_table:
            parser.error("Artifact roscoe requires --fact-table (run --artifact-step facts first).")
        if args.artifact_step in {"polish", "tool_opp"} and not args.fact_table:
            parser.error(f"Artifact {args.artifact_step} requires --fact-table.")
        if args.artifact_step == "code_eval" and not args.trace_file and not args.code_blocks_file:
            parser.error("Artifact code_eval requires --trace-file or --code-blocks.")
        if args.trace_file and not os.path.exists(args.trace_file):
            parser.error(f"Trace file not found: {args.trace_file}")
        if args.fact_table and not os.path.exists(args.fact_table):
            parser.error(f"Fact table not found: {args.fact_table}")

    results: dict[str, dict] = {}

    if args.layer in {"agents", "all"}:
        results["agents"] = run_agent_layer(
            args.trace_file,
            output_dir=args.output_dir,
            run_id=args.run_id,
            metrics=args.agent_metrics,
            fasttext_model_path=args.fasttext_model,
        )
        args.run_id = results["agents"]["run_id"]

    if args.layer in {"tools", "all"}:
        results["tools"] = run_tool_layer(
            args.trace_file,
            output_dir=args.output_dir,
            run_id=args.run_id,
            metrics=args.tool_metrics,
        )
        args.run_id = results["tools"]["run_id"]

    # MAS ROSCOE groups (all groups when flag is enabled)
    mas_groups = ["mas_weighted"] if args.mas_roscoe else None

    if args.layer == "artifact":
        results["artifact"] = run_artifact_layer(
            step=args.artifact_step,
            trace_file=args.trace_file,
            fact_table_path=args.fact_table,
            output_dir=args.output_dir,
            run_id=args.run_id,
            model=args.model,
            tool_opp_model=args.tool_opp_model,
            roscoe_groups=args.roscoe_groups,
            mas_roscoe_groups=mas_groups,
            receval_enabled=args.receval,
            receval_no_infogain=args.receval_no_infogain,
            code_eval_mode=args.code_eval_mode,
            code_blocks_file=args.code_blocks_file,
            code_eval_benchmarks=args.code_eval_benchmarks,
            no_llm_polish=args.no_llm_polish,
        )
    elif args.layer == "all":
        results["artifact"] = run_artifact_layer(
            step="all",
            trace_file=args.trace_file,
            fact_table_path=args.fact_table,
            output_dir=args.output_dir,
            run_id=args.run_id,
            model=args.model,
            tool_opp_model=args.tool_opp_model,
            roscoe_groups=args.roscoe_groups,
            mas_roscoe_groups=mas_groups,
            receval_enabled=args.receval,
            receval_no_infogain=args.receval_no_infogain,
            code_eval_mode=args.code_eval_mode,
            code_blocks_file=args.code_blocks_file,
            code_eval_benchmarks=args.code_eval_benchmarks,
            no_llm_polish=args.no_llm_polish,
        )

    if args.layer in {"performance", "all"}:
        results["performance"] = run_performance_layer(
            args.trace_file,
            output_dir=args.output_dir,
            run_id=args.run_id,
            metrics=args.performance_metrics,
        )
        args.run_id = results["performance"]["run_id"]

    if results:
        print("\n" + "=" * 60)
        print("  RUN COMPLETE")
        print("=" * 60)
        for layer_name, layer_result in results.items():
            print(f"  {layer_name:<8} -> run_id={layer_result.get('run_id', 'n/a')}")
        print("=" * 60)


if __name__ == "__main__":
    main()