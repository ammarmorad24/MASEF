"""
ReCEval Artifact Adapter
=========================
Converts MASEF fact_table.json + artifact_layer_traces.json into
ReCEval's perturbed_trees JSONL format for reasoning evaluation.

Integrated into MASEF's artifact layer — reads directly from the
evaluation_output/<run_id>/ directory produced by the MASEF pipeline.

Usage:
    python -m layers.artifact.receval.receval_artifact_adapter --run-id research_team
    python -m layers.artifact.receval.receval_artifact_adapter --run-id my_custom_run
"""

import json
import argparse
import os
import re
from collections import defaultdict
from pathlib import Path


# =====================================================================
#  Path resolution from run_id
# =====================================================================

_ROOT = Path(__file__).resolve().parent.parent.parent.parent  # MASEF root
DEFAULT_EVAL_ROOT = _ROOT / "evaluation_output"


def resolve_run_paths(run_id):
    """Resolve fact_table, traces, and output paths from a run_id.

    Given run_id='research_team', returns paths under:
        evaluation_output/research_team/fact_table.json
        evaluation_output/research_team/artifact_layer_traces.json
        evaluation_output/research_team/receval_trees/artifact_facts.jsonl
    """
    run_dir = DEFAULT_EVAL_ROOT / run_id
    return {
        "run_dir": run_dir,
        "fact_table": run_dir / "fact_table.json",
        "traces": run_dir / "artifact_layer_traces.json",
        "output": run_dir / "receval_trees" / "artifact_facts.jsonl",
    }


# =====================================================================
#  Loading helpers
# =====================================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =====================================================================
#  Fact classification
# =====================================================================

META_PATTERNS = [
    r"^The (?:agent|orchestrator|researcher|writer|critic) (?:planned|considered|reasoned|decided|evaluated|understood|recalled|acknowledged|identified|recognized)",
    r"^The (?:agent|orchestrator|researcher|writer|critic) (?:planned to|decided to|considered using)",
]
META_REGEXES = [re.compile(p, re.IGNORECASE) for p in META_PATTERNS]


def is_meta_fact(claim):
    """True if the fact is about what the agent thought/planned (meta-reasoning)
    rather than a domain assertion."""
    for regex in META_REGEXES:
        if regex.search(claim):
            return True
    return False


def classify_facts(facts):
    """Split facts into domain assertions and meta-reasoning."""
    domain = [f for f in facts if not is_meta_fact(f["claim"])]
    meta = [f for f in facts if is_meta_fact(f["claim"])]
    return domain, meta


# =====================================================================
#  Fact grouping
# =====================================================================

def group_facts_by_agent(fact_table):
    """Group agent_facts by agent name, sorted by (step, fact_id)."""
    agent_map = defaultdict(list)
    for fact in fact_table.get("agent_facts", []):
        agent = fact.get("agent", fact.get("source", "unknown"))
        agent_map[agent].append(fact)
    for agent in agent_map:
        agent_map[agent].sort(key=lambda f: (f["step"], f["fact_id"]))
    return dict(agent_map)


def get_system_facts_by_agent(fact_table):
    """Extract system_facts (role, instructions) grouped by agent.

    These represent the system prompts and are used as root nodes
    in each agent's reasoning tree so ReCEval can evaluate whether
    the agent's reasoning follows from its assigned instructions.
    """
    sys_map = defaultdict(list)
    global_task = None
    for fact in fact_table.get("system_facts", []):
        agent = fact.get("agent", fact.get("source", "unknown"))
        if agent == "global":
            global_task = fact
        else:
            sys_map[agent].append(fact)
    for agent in sys_map:
        sys_map[agent].sort(key=lambda f: (f["step"], f["fact_id"]))
    return dict(sys_map), global_task


def get_agent_pipeline_order(fact_table):
    """Return agent names in their first-appearance order."""
    first_step = {}
    for fact in fact_table.get("agent_facts", []):
        agent = fact.get("agent", fact.get("source", "unknown"))
        step = fact.get("step", 999)
        if agent not in first_step or step < first_step[agent]:
            first_step[agent] = step
    return sorted(first_step, key=lambda a: first_step[a])


def group_by_step(facts):
    """Group facts by their step number, maintaining order."""
    step_map = defaultdict(list)
    for f in facts:
        step_map[f["step"]].append(f)
    return dict(sorted(step_map.items()))


# =====================================================================
#  Hypothesis cleaning
# =====================================================================

def clean_hypothesis(text):
    """Convert raw agent output to clean text for ReCEval's LM models."""
    if not text:
        return "No conclusion available."

    # Strip markdown code fences
    text = re.sub(r"```(?:json|python|bash)?\s*", "", text)
    text = re.sub(r"```", "", text)

    # If it looks like JSON, extract the values
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            parts = []
            for k, v in obj.items():
                if isinstance(v, list):
                    parts.append(f"{k}: {', '.join(str(x) for x in v)}")
                else:
                    parts.append(f"{k}: {v}")
            text = ". ".join(parts) + "."
        elif isinstance(obj, list):
            text = ". ".join(str(x) for x in obj) + "."
    except (json.JSONDecodeError, ValueError):
        pass

    # Strip markdown headers for cleaner text
    text = re.sub(r"^#{1,4}\s+", "", text, flags=re.MULTILINE)

    # Truncate to 500 chars
    if len(text) > 500:
        cut = text[:500].rfind(".")
        if cut > 200:
            text = text[: cut + 1]
        else:
            text = text[:500] + "..."

    return text.strip()


# =====================================================================
#  Tree construction
# =====================================================================

def build_reasoning_tree(facts, question, hypothesis):
    """
    Build one ReCEval reasoning tree from a list of facts.

    Uses pair-chaining: (fact_i, fact_i+1) -> fact_i+2
    Produces step texts like: "claim0 and claim1, so claim2."
    """
    if len(facts) < 2:
        return None

    sentences = {}
    keys = []
    for f in facts:
        key = f"s{f['fact_id']}"
        sentences[key] = f["claim"]
        keys.append(key)

    sentences["hypothesis"] = clean_hypothesis(hypothesis)

    steps = []
    i = 0
    while i + 2 < len(keys):
        steps.append({"parents": [keys[i], keys[i + 1]], "child": keys[i + 2]})
        i += 2

    # Handle trailing even-count facts
    if i + 1 < len(keys) and steps:
        last_child = steps[-1]["child"]
        trailing = keys[i + 1]
        if trailing != last_child:
            summary_key = "int_final"
            sentences[summary_key] = sentences[trailing]
            steps.append({"parents": [last_child, trailing], "child": summary_key})

    if not steps:
        steps.append({"parents": [keys[0]], "child": keys[1]})

    return {
        "question": question[:512] if len(question) > 512 else question,
        "steps": {"perturbed": steps},
        "sentences": {"perturbed": sentences},
        "perturbed": 0,
    }


def build_step_subtrees(facts, question, hypothesis):
    """
    Build multiple smaller trees by grouping facts within each step.

    Instead of one 27-step chain, produces several 2-5 step sub-chains.
    This matches ReCEval's intended use (short reasoning chains).
    """
    step_groups = group_by_step(facts)
    trees = []

    for step_num, step_facts in step_groups.items():
        if len(step_facts) < 2:
            continue
        tree = build_reasoning_tree(step_facts, question, hypothesis)
        if tree:
            tree["step_num"] = step_num
            trees.append(tree)

    return trees


# =====================================================================
#  Main tree generation
# =====================================================================

def build_all_trees(fact_table, traces):
    """
    Build trees using three strategies:

    1. Per-agent DOMAIN trees  -- system prompt as root + domain assertions
    2. Per-agent META trees    -- system prompt as root + meta-reasoning
    3. Per-agent STEP sub-trees -- small chains grouped by step
    4. Global pipeline tree    -- global task as root + agent conclusions

    System prompts are prepended as root nodes so ReCEval evaluates
    whether each agent's reasoning follows from its assigned instructions.
    """
    agent_groups = group_facts_by_agent(fact_table)
    agent_order = get_agent_pipeline_order(fact_table)
    sys_facts_map, global_task = get_system_facts_by_agent(fact_table)

    task_desc = traces.get("task_description", "Evaluate the reasoning chain.")
    session = traces.get("sessions", [{}])[0]
    final_output = session.get("final_output", "No final output available.")

    # Map agent -> output_text from traces
    agent_outputs = {}
    for interaction in session.get("interactions", []):
        if interaction.get("interaction_type") == "agent_response":
            src = interaction.get("source", "")
            name = src.split(":", 1)[-1] if ":" in src else src
            agent_outputs[name] = interaction.get("output_text", "")

    trees = []

    # ── Strategy 1: Per-agent DOMAIN-ONLY trees (system prompt as root) ──
    for agent in agent_order:
        all_facts = agent_groups.get(agent, [])
        domain_facts, meta_facts = classify_facts(all_facts)
        sys_facts = sys_facts_map.get(agent, [])

        hypothesis = agent_outputs.get(agent, "")
        if not hypothesis and all_facts:
            hypothesis = all_facts[-1]["claim"]

        # Domain tree: system prompt instructions → domain facts
        if len(domain_facts) >= 2:
            rooted_facts = sys_facts + domain_facts
            tree = build_reasoning_tree(rooted_facts, task_desc, hypothesis)
            if tree:
                tree["agent"] = agent
                tree["tree_type"] = "domain_only"
                tree["system_root_count"] = len(sys_facts)
                trees.append(tree)
                n_steps = len(tree["steps"]["perturbed"])
                print(f"  [OK] {agent}/domain: {len(sys_facts)} sys + {len(domain_facts)} domain -> {n_steps} steps")

        # Meta tree: system prompt instructions → meta-reasoning facts
        if len(meta_facts) >= 2:
            rooted_facts = sys_facts + meta_facts
            tree = build_reasoning_tree(rooted_facts, task_desc, hypothesis)
            if tree:
                tree["agent"] = agent
                tree["tree_type"] = "meta_reasoning"
                tree["system_root_count"] = len(sys_facts)
                trees.append(tree)
                n_steps = len(tree["steps"]["perturbed"])
                print(f"  [OK] {agent}/meta:   {len(sys_facts)} sys + {len(meta_facts)} meta -> {n_steps} steps")

    # ── Strategy 2: Per-agent step sub-trees (small chains) ──
    for agent in agent_order:
        all_facts = agent_groups.get(agent, [])
        hypothesis = agent_outputs.get(agent, "")
        if not hypothesis and all_facts:
            hypothesis = all_facts[-1]["claim"]

        subtrees = build_step_subtrees(all_facts, task_desc, hypothesis)
        for st in subtrees:
            st["agent"] = agent
            st["tree_type"] = f"step_{st.pop('step_num', 0)}"
            trees.append(st)
        if subtrees:
            print(f"  [OK] {agent}/steps:  {len(subtrees)} sub-trees")

    # ── Strategy 3: Global pipeline (global task as root + domain conclusions) ──
    agent_conclusions = []
    if global_task:
        agent_conclusions.append(global_task)

    for agent in agent_order:
        all_facts = agent_groups.get(agent, [])
        domain_facts, _ = classify_facts(all_facts)
        if domain_facts:
            contribution = domain_facts[-min(3, len(domain_facts)):]
            agent_conclusions.extend(contribution)

    if len(agent_conclusions) >= 2:
        global_tree = build_reasoning_tree(agent_conclusions, task_desc, final_output)
        if global_tree:
            global_tree["agent"] = "global_pipeline"
            global_tree["tree_type"] = "global_domain"
            global_tree["system_root_count"] = 1 if global_task else 0
            trees.append(global_tree)
            n_steps = len(global_tree["steps"]["perturbed"])
            print(f"  [OK] global/domain:  {len(agent_conclusions)} facts -> {n_steps} steps (task root: {'yes' if global_task else 'no'})")

    return trees


# =====================================================================
#  Validation
# =====================================================================

def validate_tree(entry):
    """Validate a single tree entry for schema correctness."""
    errors = []
    if "question" not in entry:
        errors.append("Missing 'question'")
    if "perturbed" not in entry:
        errors.append("Missing 'perturbed'")

    steps = entry.get("steps", {}).get("perturbed", [])
    sentences = entry.get("sentences", {}).get("perturbed", {})

    if not steps:
        errors.append("No steps defined")
    if "hypothesis" not in sentences:
        errors.append("Missing 'hypothesis' in sentences")

    for i, step in enumerate(steps):
        for parent in step.get("parents", []):
            if parent not in sentences:
                errors.append(f"Step {i}: parent '{parent}' not in sentences")
        child = step.get("child", "")
        if child not in sentences:
            errors.append(f"Step {i}: child '{child}' not in sentences")

    return errors


def validate_all(trees):
    """Validate all trees and print report."""
    all_valid = True
    for entry in trees:
        agent = entry.get("agent", "?")
        ttype = entry.get("tree_type", "?")
        errs = validate_tree(entry)
        if errs:
            print(f"  [FAIL] {agent}/{ttype}: {len(errs)} error(s)")
            for e in errs:
                print(f"         - {e}")
            all_valid = False
        else:
            n_steps = len(entry["steps"]["perturbed"])
            n_sents = len(entry["sentences"]["perturbed"])
            print(f"  [PASS] {agent}/{ttype}: {n_steps} steps, {n_sents} sentences")
    return all_valid


# =====================================================================
#  I/O
# =====================================================================

def save_trees(trees, output_path):
    """Save trees as JSONL (one JSON object per line)."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in trees:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\n  [SAVED] {len(trees)} trees -> {output_path}")


# =====================================================================
#  Public API — for use by MASEF pipeline
# =====================================================================

def run_adapter(run_id="research_team", *, fact_table_path=None, traces_path=None, output_path=None):
    """Run the adapter programmatically.

    Args:
        run_id: Evaluation output folder name (e.g. 'research_team').
                All paths are auto-resolved from evaluation_output/<run_id>/.
        fact_table_path: Override fact_table.json path.
        traces_path: Override artifact_layer_traces.json path.
        output_path: Override output JSONL path.

    Returns:
        List of generated reasoning trees.
    """
    paths = resolve_run_paths(run_id)
    fact_table_path = Path(fact_table_path) if fact_table_path else paths["fact_table"]
    traces_path = Path(traces_path) if traces_path else paths["traces"]
    output_path = Path(output_path) if output_path else paths["output"]

    if not fact_table_path.exists():
        raise FileNotFoundError(f"Fact table not found: {fact_table_path}")
    if not traces_path.exists():
        raise FileNotFoundError(f"Traces not found: {traces_path}")

    print("=" * 60)
    print("  MASEF -> ReCEval Adapter")
    print("=" * 60)
    print(f"  Run ID      : {run_id}")

    fact_table = load_json(fact_table_path)
    traces = load_json(traces_path)

    summary = fact_table.get("summary", {})
    print(f"  Fact table  : {fact_table_path}")
    print(f"  Total facts : {summary.get('total_facts', '?')}")
    print(f"  Agent facts : {summary.get('agent_facts_count', '?')}")
    print(f"  Inferred    : {summary.get('inferred_count', '?')}")
    print()

    trees = build_all_trees(fact_table, traces)

    if not trees:
        print("\n  [ERROR] No valid trees generated!")
        return []

    print(f"\n  Validating {len(trees)} trees...")
    valid = validate_all(trees)
    if not valid:
        print("\n  [WARN] Some trees have validation errors")

    save_trees(trees, str(output_path))

    print(f"\n  Done! Run evaluation with:")
    print(f"  python -m layers.artifact.receval.run_receval_artifact --run-id {run_id}")

    return trees


# =====================================================================
#  CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert MASEF fact_table.json to ReCEval perturbed_trees format"
    )
    parser.add_argument(
        "--run-id",
        default="research_team",
        help="Evaluation output folder name (default: research_team)",
    )
    parser.add_argument(
        "--validate-only", metavar="JSONL",
        help="Validate an existing JSONL file instead of generating",
    )
    args = parser.parse_args()

    if args.validate_only:
        print("=" * 60)
        print("  VALIDATING EXISTING TREES")
        print("=" * 60)
        entries = [json.loads(line) for line in open(args.validate_only)]
        ok = validate_all(entries)
        print(f"\n  {'ALL VALID' if ok else 'ERRORS FOUND'}")
        return

    run_adapter(args.run_id)


if __name__ == "__main__":
    main()
