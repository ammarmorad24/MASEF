"""Artifact Layer runner with independently runnable steps."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers import config
from layers.artifact.processing import ArtifactLayerParser, print_summary
from layers.artifact.processing.trace_claims import extract_claims_from_traces
from layers.artifact.processing.extractor import CodeBlock, extract_code_blocks, write_code_blocks_json
from layers.artifact.code_eval import CodeEvaluator
from layers.artifact.reasoning_eval import FactScorer
from layers.artifact.reasoning_eval.format_compliance import FormatComplianceMetric
from layers.artifact.reasoning_eval.scoring_report import build_per_agent_report, build_mas_report
from layers.common import ensure_run_layout, infer_run_layout, update_run_manifest, write_json


ARTIFACT_STEPS = ("parse", "facts", "polish", "tool_opp", "format_compliance", "scores", "code_eval", "reasoning", "all")
CODE_EVAL_MODES = ("judge", "tests", "full")


def parse_artifact_trace(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    print_json: bool = False,
) -> dict:
    """Parse raw trace and produce the unified artifact_layer_traces.json.

    Combines structured analysis + full I/O + span linkage in one file.
    """
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    # Parse with capture_all=True to get ALL interactions without length filtering
    parser = ArtifactLayerParser(capture_all=True)
    result = parser.parse_file(trace_path)

    # Build unified traces output with cross_link_index
    cross_link_index = {}
    sessions_data = []

    for session in result.sessions:
        session_interactions = []
        for interaction in session.interactions:
            interaction_dict = {
                "step": interaction.step,
                "interaction_type": interaction.interaction_type,
                "source": interaction.source,
                "input_text": interaction.input_text,
                "output_text": interaction.output_text,
            }
            if interaction.thinking_text:
                interaction_dict["thinking_text"] = interaction.thinking_text
            if interaction.context_tools:
                interaction_dict["context_tools"] = interaction.context_tools
            if interaction.span_id:
                interaction_dict["span_id"] = interaction.span_id
                cross_link_index[interaction.span_id] = {
                    "type": interaction.interaction_type,
                    "source": interaction.source,
                    "step": interaction.step,
                }
            if interaction.parent_span_id:
                interaction_dict["parent_span_id"] = interaction.parent_span_id
            session_interactions.append(interaction_dict)

        sessions_data.append({
            "session_id": session.session_id,
            "trace_id": session.trace_id,
            "input_query": session.input_query,
            "final_output": session.final_output,
            "interactions": session_interactions,
            "total_interactions": len(session_interactions),
            "tool_interactions": sum(1 for i in session_interactions if i["interaction_type"] == "tool_call"),
            "agent_interactions": sum(1 for i in session_interactions if i["interaction_type"] == "agent_response"),
        })

    traces_data = {
        "layer": "artifact",
        "framework_name": result.framework_name,
        "export_time": result.export_time,
        "trace_format": result.trace_format,
        "task_description": result.task_description,
        "system_prompts": result.system_prompts,
        "total_sessions": len(sessions_data),
        "total_interactions": sum(s["total_interactions"] for s in sessions_data),
        "total_tool_interactions": sum(s["tool_interactions"] for s in sessions_data),
        "total_agent_interactions": sum(s["agent_interactions"] for s in sessions_data),
        "cross_link_index": cross_link_index,
        "sessions": sessions_data,
    }

    write_json(layout.artifact_layer_traces_path, traces_data)
    print(f"[OK] Artifact layer traces written to {layout.artifact_layer_traces_path}")

    update_run_manifest(layout, trace_file=trace_path, selected_layers=["artifact"])

    if print_json:
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result)

    return {
        "run_id": layout.example_name,
        "layout": layout,
        "output_path": str(layout.artifact_layer_traces_path),
        "result": traces_data,
    }


def generate_fact_table(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
    no_llm_polish: bool = False,
    scorer=None,
) -> dict:
    """Extract facts from artifact_layer_traces.json using trace-direct extraction.

    Replaces the old LLM-based FactTableGenerator with deterministic sentence
    splitting + optional light LLM polish (code->pseudocode, compound->atomic).
    """
    trace_path = Path(trace_file)

    if (
        trace_path.name == "artifact_layer_traces.json"
        and output_dir is None
        and run_id is None
        and trace_path.parent.parent.exists()
    ):
        layout = ensure_run_layout(
            output_root=trace_path.parent.parent,
            run_id=trace_path.parent.name,
        )
    else:
        layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    print("=" * 60)
    print("  FACT TABLE GENERATION (Trace-Direct)")
    print("=" * 60)
    print(f"  Trace  : {trace_path}")
    print(f"  Output : {layout.fact_table_path}")

    if not layout.artifact_layer_traces_path.exists():
        print("  Generating artifact_layer_traces.json first...")
        parse_artifact_trace(trace_path, output_dir=output_dir, run_id=run_id)

    with open(layout.artifact_layer_traces_path, 'r', encoding='utf-8') as f:
        traces_data = json.load(f)

    llm = None
    if not no_llm_polish:
        try:
            from core.llm import get_llm, LLMConfig, DEFAULT_MODEL
            kwargs = {"model": model} if model else {}
            llm = get_llm(LLMConfig.artifact(**kwargs))
            print(f"  LLM polish : enabled (artifact LLM — {model or DEFAULT_MODEL})")
        except Exception as e:
            print(f"  LLM polish : disabled ({e})")
    else:
        print("  LLM polish : disabled (--no-llm-polish)")

    fact_table = extract_claims_from_traces(
        traces_data, scorer=scorer, llm=llm,
    )

    write_json(layout.fact_table_path, fact_table)
    update_run_manifest(layout, trace_file=trace_path, selected_layers=["artifact"])

    summary = fact_table.get("summary", {})
    print(f"\n  [OK] Fact table generated -> {layout.fact_table_path}")
    print(f"     Total facts         : {summary.get('total_facts', 0)}")
    print(f"     Agent facts         : {summary.get('agent_facts_count', 0)}")
    print(f"     Tool facts (GT)     : {summary.get('tool_facts_count', 0)}")
    print(f"     System facts        : {summary.get('system_facts_count', 0)}")
    print(f"     Extraction mode     : {fact_table.get('extraction_mode', 'unknown')}")
    print("=" * 60)

    return {
        "run_id": layout.example_name,
        "layout": layout,
        "fact_table": fact_table,
        "fact_table_path": str(layout.fact_table_path),
    }


def run_polish_step(
    fact_table_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
) -> dict:
    """Re-run LLM polish on an existing fact_table.json (retry without re-extracting)."""
    ft_path = Path(fact_table_path)
    layout = infer_run_layout(ft_path, output_root=output_dir, run_id=run_id)

    print("=" * 60)
    print("  LLM POLISH (on existing fact_table)")
    print("=" * 60)
    print(f"  Input  : {ft_path}")

    with open(ft_path, 'r', encoding='utf-8') as f:
        fact_table = json.load(f)

    agent_claims: dict[str, list[str]] = {}
    agent_steps_orig: dict[str, list[int]] = {}
    for fact in fact_table.get("agent_facts", []):
        agent = fact.get("agent", "unknown")
        if agent not in agent_claims:
            agent_claims[agent] = []
            agent_steps_orig[agent] = []
        agent_claims[agent].append(fact["claim"])
        agent_steps_orig[agent].append(fact.get("step", 0))

    total_before = sum(len(c) for c in agent_claims.values())
    print(f"  Agents : {len(agent_claims)}")
    print(f"  Claims : {total_before}")

    from core.llm import get_llm, LLMConfig, DEFAULT_MODEL
    kwargs = {"model": model} if model else {}
    llm = get_llm(LLMConfig.artifact(**kwargs))
    print(f"  LLM    : artifact LLM ({model or DEFAULT_MODEL})")

    from layers.artifact.processing.trace_claims import _polish_claims_with_llm
    polished = _polish_claims_with_llm(agent_claims, llm)

    total_after = sum(len(c) for c in polished.values())

    fact_id = 0
    agent_order = list(polished.keys())
    new_agent_facts = []
    for agent in agent_order:
        claims_groups = polished.get(agent, [])
        orig_steps = agent_steps_orig.get(agent, [])
        for i, claim_group in enumerate(claims_groups):
            step = orig_steps[i] if i < len(orig_steps) else (orig_steps[-1] if orig_steps else 0)
            if not isinstance(claim_group, list):
                claim_group = [claim_group]
            for claim in claim_group:
                new_agent_facts.append({
                    "claim": claim,
                    "source": agent,
                    "source_type": f"agent:{agent}",
                    "confidence": "direct",
                    "topic": "",
                    "step": step,
                    "agent": agent,
                    "span_id": "",
                    "group_idx": f"{agent}_{i}"
                })

    # Combine and sort to maintain global chronology
    # System facts (step=-1) → Agent/Tool facts interleaved by step
    agent_facts_sorted = sorted(new_agent_facts, key=lambda x: x["step"])
    
    tool_facts = fact_table.get("tool_facts", [])
    tool_facts.sort(key=lambda x: x.get("step", 0))
    
    system_facts = fact_table.get("system_facts", [])
    
    chronological = sorted(agent_facts_sorted + tool_facts, key=lambda x: x.get("step", 0))
    ordered_all = system_facts + chronological

    # Re-assign fact IDs
    fact_id = 0
    last_group = None
    for fact in ordered_all:
        current_group = fact.get("group_idx", id(fact))
        if current_group != last_group:
            fact_id += 1
            last_group = current_group
        fact["fact_id"] = fact_id
        fact.pop("group_idx", None)

    fact_table["agent_facts"] = agent_facts_sorted
    fact_table["tool_facts"] = tool_facts
    fact_table["system_facts"] = system_facts
    fact_table["all_facts"] = ordered_all
    fact_table["extraction_model"] = "deterministic+llm_polish"
    fact_table["summary"]["agent_facts_count"] = len(new_agent_facts)
    fact_table["summary"]["total_facts"] = len(fact_table["all_facts"])

    write_json(ft_path, fact_table)

    print(f"\n  [OK] Polish complete: {total_before} → {total_after} claims")
    print(f"  Saved -> {ft_path}")
    print("=" * 60)

    return {
        "run_id": layout.example_name,
        "fact_table_path": str(ft_path),
        "before": total_before,
        "after": total_after,
    }


def run_artifact_metrics(
    fact_table_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    score_groups: list[str] | None = None,
    mas_groups: list[str] | None = None,
    cognitive_enabled: bool = True,
    cognitive_no_infogain: bool = False,
    scorer=None,
) -> dict:
    layout = infer_run_layout(fact_table_path, output_root=output_dir, run_id=run_id)
    score_groups = score_groups or ["semantic", "inference"]

    print("=" * 60)
    print("  ARTIFACT-LAYER EVALUATION")
    print("=" * 60)
    print(f"  Fact table : {fact_table_path}")
    print(f"  Output     : {layout.example_dir}")
    print(f"  SCORES     : {', '.join(score_groups)}")
    if mas_groups:
        print(f"  MAS        : {', '.join(mas_groups)}")
    if cognitive_enabled:
        print(f"  Cognitive  : Enabled (InfoGain={not cognitive_no_infogain})")

    results = {
        "run_id": layout.example_name,
        "fact_table_path": str(fact_table_path),
        "artifact_scores": None,
        "artifact_scores_path": str(layout.artifact_scores_path),
    }

    # Locate agent/tool layer results from the run directory
    agent_layer_path = None
    tool_layer_path = None
    if layout.example_dir.exists():
        candidate_agent = layout.example_dir / "agents_layer_traces.json"
        candidate_tool = layout.example_dir / "tools_layer_traces.json"
        if candidate_agent.exists():
            agent_layer_path = str(candidate_agent)
            print(f"  Agent layer: {agent_layer_path}")
        if candidate_tool.exists():
            tool_layer_path = str(candidate_tool)
            print(f"  Tool layer : {tool_layer_path}")

    print("\n" + "-" * 50)
    print("  Reasoning Scores")
    print("-" * 50)
    try:
        scorer = scorer or FactScorer(score_groups=score_groups)

        # Auto-discover artifact_layer_traces.json for Tier 1 metrics
        trace_metrics = None
        if layout.artifact_layer_traces_path.exists():
            try:
                from layers.artifact.reasoning_eval.trace_metrics import compute_trace_metrics

                with open(layout.artifact_layer_traces_path, 'r', encoding='utf-8') as f:
                    traces_data = json.load(f)

                with open(fact_table_path, 'r', encoding='utf-8') as f:
                    ft_data = json.load(f)
                agent_claims = {}
                for fact in ft_data.get("agent_facts", []):
                    agent = fact.get("agent", "")
                    if agent not in agent_claims:
                        agent_claims[agent] = []
                    agent_claims[agent].append(fact["claim"])

                print("\n  ── Tier 1: Trace-Direct Metrics ──")
                trace_metrics = compute_trace_metrics(
                    traces_data, scorer=scorer, agent_claims=agent_claims,
                )
            except Exception as e:
                print(f"  [WARN] Tier 1 trace metrics failed: {e}")

        scores_result = scorer.score_fact_table(
            str(fact_table_path),
            str(layout.artifact_scores_path),
            agent_layer_path=agent_layer_path,
            tool_layer_path=tool_layer_path,
            mas_score_groups=mas_groups,
            trace_metrics=trace_metrics,
            cognitive_enabled=cognitive_enabled,
            cognitive_infogain=not cognitive_no_infogain,
        )

        if trace_metrics:
            scores_result["trace_metrics"] = trace_metrics

        results["artifact_scores"] = scores_result

        # ── Log scores as arrays ──
        prog = scores_result.get("scores_progressive", {})
        if prog:
            print("\n  ── Progressive Scores ──")
            for name, vals in prog.items():
                print(f"  {name} {[round(v, 4) for v in vals]}")

        scores = scores_result.get("scores", {})
        if scores:
            print("\n  ── Final Scores ──")
            for k, v in scores.items():
                print(f"  {k} {round(v, 4)}")

        mas_prog = scores_result.get("mas_progressive", {})
        if mas_prog:
            print("\n  ── MAS Progressive ──")
            for agent, data in mas_prog.items():
                print(f"  Agent: {agent}")
                for name, vals in data.items():
                    print(f"    {name} {[round(v, 4) for v in vals]}")

        # ── Build and write the two scoring reports ──
        fc_data = {}
        fc_path = layout.example_dir / "format_compliance.json"
        if fc_path.exists():
            with open(fc_path, "r", encoding="utf-8") as f:
                fc_data = json.load(f)

        per_agent_report = build_per_agent_report(
            layout.example_name, scores_result,
            trace_metrics=trace_metrics, format_compliance=fc_data,
        )
        mas_report = build_mas_report(
            layout.example_name, scores_result,
            trace_metrics=trace_metrics, format_compliance=fc_data,
        )
        write_json(layout.artifact_per_agent_path, per_agent_report)
        write_json(layout.artifact_mas_path, mas_report)
        print(f"\n  [OK] Per-agent scoring -> {layout.artifact_per_agent_path}")
        print(f"  [OK] MAS scoring       -> {layout.artifact_mas_path}")

    except ImportError as error:
        print("\n[WARN] Missing dependency: pip install sentence-transformers transformers torch")
        print(f"  ({error})")
    except Exception as error:
        print(f"\n[ERROR] Scoring failed: {error}")

    update_run_manifest(layout, selected_layers=["artifact"])
    return results


def _find_matching_fact_id(code: str, facts: list[dict]) -> int:
    """Find the fact_id whose claim best matches the given code block.

    Checks whether a meaningful snippet of the code appears inside a fact claim.
    Returns 0 when no fact references the code.
    """
    if not facts:
        return 0

    # Try progressively smaller code snippets for matching
    code_lines = [l.strip() for l in code.split('\n') if l.strip() and not l.strip().startswith('#')]
    if not code_lines:
        return 0

    # Build candidate snippets to search for in fact claims
    snippets = []
    # First line (usually def/import)
    if code_lines:
        snippets.append(code_lines[0])
    # First 2 lines
    if len(code_lines) >= 2:
        snippets.append(' '.join(code_lines[:2]))
    # First 3 lines
    if len(code_lines) >= 3:
        snippets.append(' '.join(code_lines[:3]))

    for snippet in snippets:
        for fact in facts:
            claim = fact.get('claim', '')
            if snippet in claim:
                return fact.get('fact_id', 0)

    return 0


def run_code_eval(
    trace_file: str | Path | None = None,
    *,
    code_blocks_file: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    mode: str = "judge",
    model: str | None = None,
    include_benchmarks: bool = False,
) -> dict:
    """Run code evaluation on code blocks extracted from traces or loaded from a file.

    Args:
        trace_file: Trace JSON to extract code blocks from.
        code_blocks_file: Pre-extracted code blocks JSON (skips extraction).
        output_dir: Output root directory.
        run_id: Run directory name.
        mode: 'judge', 'tests', or 'full'.
        model: LLM model override for judge/test generation.
        include_benchmarks: Also compute benchmark metrics (complexity, security).
    """
    if not trace_file and not code_blocks_file:
        raise ValueError("code_eval requires either --trace or --code-blocks.")

    # Determine output layout
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_file, run_id=run_id)
    output_dir_str = str(layout.example_dir)

    # Load or extract code blocks
    if code_blocks_file:
        from layers.artifact.processing.extractor import load_code_blocks_json
        code_blocks = load_code_blocks_json(code_blocks_file)
        print(f"  Loaded {len(code_blocks)} code blocks from {code_blocks_file}")
    else:
        # Ensure artifact_layer_traces.json exists
        if not layout.artifact_layer_traces_path.exists():
            print("  Generating artifact_layer_traces.json first...")
            parse_artifact_trace(trace_file, output_dir=output_dir, run_id=run_id)

        with open(layout.artifact_layer_traces_path, 'r', encoding='utf-8') as f:
            traces = json.load(f)

        # Load fact table for fact_id linking if it exists
        all_facts = []
        if layout.fact_table_path.exists():
            with open(layout.fact_table_path, 'r', encoding='utf-8') as f:
                fact_data = json.load(f)
            all_facts = fact_data.get('tool_facts', []) + fact_data.get('agent_facts', [])
            print(f"  Fact table loaded ({len(all_facts)} facts) for code-to-fact linking")

        seen = set()
        code_blocks = []
        code_id = 0
        for session in traces.get('sessions', []):
            for interaction in session.get('interactions', []):
                text = interaction.get('output_text', '')
                if not text:
                    continue
                blocks = extract_code_blocks(text)
                for b in blocks:
                    code = b['code'].strip()
                    if code not in seen and len(code) > 20:
                        seen.add(code)
                        code_id += 1
                        # Find matching fact_id by checking if code snippets appear in fact claims
                        matched_fact_id = _find_matching_fact_id(code, all_facts)
                        code_blocks.append(CodeBlock(
                            code_id=code_id,
                            fact_id=matched_fact_id,
                            source=interaction.get('source', 'unknown'),
                            source_type=interaction.get('interaction_type', 'unknown'),
                            description='Code block extracted from trace',
                            language=b.get('language', 'unknown'),
                            code=code,
                            context=interaction.get('source', ''),
                        ))

        # Save extracted code blocks for reference
        write_code_blocks_json(code_blocks, layout.example_dir / 'code_blocks.json')
        linked = sum(1 for cb in code_blocks if cb.fact_id > 0)
        print(f"  Extracted {len(code_blocks)} unique code blocks ({linked} linked to facts)")

    # Filter to supported languages
    from layers import config
    supported = config.CODE_EVAL_SUPPORTED_LANGUAGES
    python_blocks = [cb for cb in code_blocks if cb.language in supported or cb.language == 'unknown']
    print(f"  Evaluating {len(python_blocks)} code block(s) in mode '{mode}'")

    evaluator = CodeEvaluator(mode=mode, judge_model=model, include_benchmarks=include_benchmarks)
    summary = evaluator.evaluate(
        python_blocks,
        run_id=layout.example_name,
        output_dir=output_dir_str,
    )

    update_run_layout = layout
    update_run_manifest(layout, trace_file=trace_file, selected_layers=["artifact"])

    return {
        "run_id": layout.example_name,
        "layout": layout,
        "mode": mode,
        "total_code_blocks": summary.total_code_blocks,
        "overall_judge_score": summary.overall_judge_score,
        "overall_test_score": summary.overall_test_score,
        "summary": summary.to_dict(),
    }


def run_tool_opp_step(
    fact_table_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
) -> dict:
    """Run LLM-based tool opportunity analysis on an existing fact_table / scores output."""
    ft_path = Path(fact_table_path)
    layout = infer_run_layout(ft_path, output_root=output_dir, run_id=run_id)

    print("=" * 60)
    print("  TOOL OPPORTUNITY ANALYSIS (LLM)")
    print("=" * 60)

    if not layout.artifact_layer_traces_path.exists():
        raise FileNotFoundError(
            f"artifact_layer_traces.json not found at {layout.artifact_layer_traces_path}. "
            "Run --artifact-step parse first."
        )

    with open(layout.artifact_layer_traces_path, "r", encoding="utf-8") as f:
        traces_data = json.load(f)

    from core.llm import get_llm, LLMConfig, DEFAULT_MODEL
    kwargs = {"model": model} if model else {}
    llm = get_llm(LLMConfig.artifact_tool_opp(**kwargs))
    print(f"  LLM : artifact_tool_opp ({model or DEFAULT_MODEL})")

    from layers.artifact.reasoning_eval.trace_metrics import (
        compute_trace_metrics, tool_opportunity_llm_analysis,
    )

    # Compute embedding-based result first, then refine with LLM
    sessions = traces_data.get("sessions", [])
    all_interactions = [ix for s in sessions for ix in s.get("interactions", [])]

    from layers.artifact.reasoning_eval.trace_metrics import tool_opportunity_score
    _cached_mm = None

    def embed_fn(texts):
        nonlocal _cached_mm
        if _cached_mm is None:
            from layers.artifact.processing.models import ModelManager
            _cached_mm = ModelManager()
        return _cached_mm.get_sentence_model().encode(texts, convert_to_numpy=True, show_progress_bar=False)

    emb_result = tool_opportunity_score(all_interactions, embed_fn)
    print(f"  Embedding candidates : {len(emb_result.get('missed_opportunities', []))}")

    llm_result = tool_opportunity_llm_analysis(emb_result, llm)
    confirmed = llm_result.get("llm_confirmed_opportunities", [])
    print(f"  LLM confirmed missed : {len(confirmed)}")
    print(f"  Score                : {llm_result['score']}")

    # Merge into per-agent scoring report if it exists, otherwise into legacy artifact_scores.json
    if layout.artifact_per_agent_path.exists():
        with open(layout.artifact_per_agent_path, 'r', encoding='utf-8') as f:
            pa_data = json.load(f)
        for agent_data in pa_data.get("agents", {}).values():
            if "metrics" in agent_data:
                from layers.artifact.reasoning_eval.scoring_report import _entry
                agent_data["metrics"]["tool_opportunity"] = _entry(
                    "tool_opportunity", llm_result["score"],
                )
        write_json(layout.artifact_per_agent_path, pa_data)
        print(f"  Merged results into {layout.artifact_per_agent_path}")
    elif layout.artifact_scores_path.exists():
        with open(layout.artifact_scores_path, 'r', encoding='utf-8') as f:
            scores_data = json.load(f)
        if "trace_metrics" not in scores_data:
            scores_data["trace_metrics"] = {}
        scores_data["trace_metrics"]["tool_opportunity"] = llm_result
        if "scores" in scores_data:
            scores_data["scores"]["mas_tool_opportunity"] = llm_result["score"]
        write_json(layout.artifact_scores_path, scores_data)
        print(f"  Merged results into {layout.artifact_scores_path}")

    output_path = layout.example_dir / "tool_opportunity.json"
    write_json(output_path, llm_result)
    print(f"\n  [OK] Tool opportunity analysis -> {output_path}")
    print("=" * 60)

    return {
        "run_id": layout.example_name,
        "tool_opportunity_path": str(output_path),
        "score": llm_result["score"],
        "confirmed_missed": len(confirmed),
    }


def run_format_compliance(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
) -> dict:
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    if not layout.artifact_layer_traces_path.exists():
        print("  Generating artifact_layer_traces.json first...")
        parse_artifact_trace(trace_path, output_dir=output_dir, run_id=run_id)

    print("=" * 60)
    print("  FORMAT COMPLIANCE EVALUATION")
    print("=" * 60)
    print(f"  Trace  : {layout.artifact_layer_traces_path}")
    
    output_path = layout.example_dir / "format_compliance.json"
    
    metric = FormatComplianceMetric()
    analysis = metric.analyze(str(layout.artifact_layer_traces_path), str(output_path))
    metric.print_report(analysis)
    
    update_run_manifest(layout, trace_file=trace_path, selected_layers=["artifact"])
    
    return {
        "run_id": layout.example_name,
        "format_compliance_path": str(output_path),
        "result": analysis,
    }


def run_artifact_layer(
    *,
    step: str,
    trace_file: str | Path | None = None,
    fact_table_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
    tool_opp_model: str | None = None,
    score_groups: list[str] | None = None,
    mas_groups: list[str] | None = None,
    cognitive_enabled: bool = True,
    cognitive_no_infogain: bool = False,
    code_eval_mode: str = "judge",
    code_eval_enabled: bool = False,
    code_blocks_file: str | Path | None = None,
    code_eval_benchmarks: bool = False,
    no_llm_polish: bool = False,
    print_json: bool = False,
    scorer=None,
) -> dict:
    if step not in ARTIFACT_STEPS:
        raise ValueError(f"Unsupported artifact step: {step}")

    # MAS always on by default
    if mas_groups is None:
        mas_groups = ["mas_weighted"]

    if step == "parse":
        if not trace_file:
            raise ValueError("Artifact parse requires a trace file.")
        return parse_artifact_trace(
            trace_file, output_dir=output_dir, run_id=run_id, print_json=print_json,
        )

    if step == "code_eval":
        return run_code_eval(
            trace_file=trace_file,
            code_blocks_file=code_blocks_file,
            output_dir=output_dir,
            run_id=run_id,
            mode=code_eval_mode,
            model=model,
            include_benchmarks=code_eval_benchmarks,
        )

    if step == "format_compliance":
        if not trace_file:
            raise ValueError("Artifact format_compliance requires a trace file.")
        return run_format_compliance(trace_file, output_dir=output_dir, run_id=run_id)

    if step == "polish":
        if not fact_table_path:
            raise ValueError("Artifact polish requires --fact-table.")
        return run_polish_step(fact_table_path, output_dir=output_dir, run_id=run_id, model=model)

    if step == "tool_opp":
        if not fact_table_path:
            raise ValueError("Artifact tool_opp requires --fact-table.")
        return run_tool_opp_step(fact_table_path, output_dir=output_dir, run_id=run_id, model=tool_opp_model)

    if step in {"facts", "all", "reasoning"}:
        if not trace_file:
            raise ValueError("Artifact facts/all/reasoning requires a trace file.")
        fact_result = generate_fact_table(
            trace_file, output_dir=output_dir, run_id=run_id,
            model=model, no_llm_polish=no_llm_polish, scorer=scorer,
        )
        if step == "facts":
            return fact_result
        fact_table_path = fact_result["fact_table_path"]
        run_id = fact_result["run_id"]

    if step == "all":
        # Run code evaluation only when enabled
        if code_eval_enabled:
            print("\n" + "=" * 60)
            print("  ARTIFACT STEP : Code Evaluation")
            print("=" * 60)
            run_code_eval(
                trace_file=trace_file,
                output_dir=output_dir,
                run_id=run_id,
                mode=code_eval_mode,
                model=model,
                include_benchmarks=code_eval_benchmarks,
            )

        # Run format compliance as part of 'all'
        print("\n" + "=" * 60)
        print("  ARTIFACT STEP : Format Compliance")
        print("=" * 60)
        run_format_compliance(
            trace_file=trace_file,
            output_dir=output_dir,
            run_id=run_id,
        )

        # Run tool opportunity analysis as part of 'all'
        if fact_table_path:
            print("\n" + "=" * 60)
            print("  ARTIFACT STEP : Tool Opportunity (LLM)")
            print("=" * 60)
            run_tool_opp_step(
                fact_table_path,
                output_dir=output_dir,
                run_id=run_id,
                model=tool_opp_model,
            )

    if not fact_table_path:
        raise ValueError("Artifact scores requires --fact-table (run --artifact-step facts first).")

    if step == "scores":
        return run_artifact_metrics(
            fact_table_path,
            output_dir=output_dir,
            run_id=run_id,
            score_groups=score_groups,
            mas_groups=mas_groups,
            cognitive_enabled=cognitive_enabled,
            cognitive_no_infogain=cognitive_no_infogain,
            scorer=scorer,
        )

    # "all" / "reasoning" steps continue to reasoning metrics
    print("\n" + "=" * 60)
    print("  ARTIFACT STEP : Reasoning Metrics")
    print("=" * 60)
    return run_artifact_metrics(
        fact_table_path,
        output_dir=output_dir,
        run_id=run_id,
        score_groups=score_groups,
        mas_groups=mas_groups,
        cognitive_enabled=cognitive_enabled,
        cognitive_no_infogain=cognitive_no_infogain,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Artifact Layer steps.")
    parser.add_argument("step", nargs="?", default="all", choices=ARTIFACT_STEPS)
    parser.add_argument("-t", "--trace", dest="trace_file", help="Trace JSON path.")
    parser.add_argument("-f", "--fact-table", help="Existing fact table JSON path.")
    parser.add_argument("-o", "--output-dir", default=config.DEFAULT_OUTPUT_DIR, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument("-m", "--model", default=None, help="LLM model for fact extraction.")
    parser.add_argument(
        "--tool-opp-model",
        default=None,
        help="LLM model for tool opportunity analysis.",
    )
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    parser.add_argument(
        "--code-eval",
        action="store_true",
        default=False,
        help="Enable code evaluation (writes artifact_code_eval.json).",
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
        help="Disable light LLM polish in trace-direct mode (fully deterministic).",
    )
    args = parser.parse_args(argv)

    if args.step in {"parse", "facts", "all", "reasoning"} and not args.trace_file:
        parser.error("parse/facts/all/reasoning requires --trace")
    if args.step in {"scores"} and not args.fact_table:
        parser.error("scores requires --fact-table (run --artifact-step facts first)")
    if args.step == "polish" and not args.fact_table:
        parser.error("polish requires --fact-table")
    if args.step == "code_eval" and not args.trace_file and not args.code_blocks_file:
        parser.error("code_eval requires --trace or --code-blocks")
    if args.trace_file and not os.path.exists(args.trace_file):
        parser.error(f"Trace file not found: {args.trace_file}")
    if args.fact_table and not os.path.exists(args.fact_table):
        parser.error(f"Fact table not found: {args.fact_table}")
    if args.code_blocks_file and not os.path.exists(args.code_blocks_file):
        parser.error(f"Code blocks file not found: {args.code_blocks_file}")

    run_artifact_layer(
        step=args.step,
        trace_file=args.trace_file,
        fact_table_path=args.fact_table,
        output_dir=args.output_dir,
        run_id=args.run_id,
        model=args.model,
        tool_opp_model=args.tool_opp_model,
        code_eval_enabled=args.code_eval,
        code_eval_mode=args.code_eval_mode,
        code_blocks_file=args.code_blocks_file,
        code_eval_benchmarks=args.code_eval_benchmarks,
        no_llm_polish=args.no_llm_polish,
        print_json=args.json,
    )


if __name__ == "__main__":
    main()