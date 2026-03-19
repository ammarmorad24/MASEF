# MASEF Code Evaluation Pipeline — Implementation Prompt

## Context

MASEF currently has three evaluation layers:
- **Artifact Layer** (`layers/artifact/`): Fact extraction, hallucination detection, ROSCOE scoring
- **Agent Layer** (`layers/agents/`): Coalition detection, plan adherence, loop detection, step efficiency, network influence, UPR, message manipulation
- **Tool Layer** (`layers/tools/`): Tool invocation profiling, per-agent private knowledge

The **Artifact Layer** extracts facts from MAS traces using an LLM (gpt-oss-120b). Each fact is a claim with a source (agent or tool), confidence level, and optional topic tag. Facts are stored in `fact_table.json`.

The new feature is a **Code Evaluation** sub-module within the Artifact Layer that handles code blocks found in traces.

---

## Feature: Code Evaluation Pipeline

### Goal

When the fact extraction LLM encounters code blocks in agent responses or tool outputs, it should:
1. Replace the code block with a single natural-language fact describing what the code does
2. Extract the raw code block into a separate `code_blocks.json` file
3. Provide two evaluation modes for the extracted code:
   - **Mode A — LLM-as-Judge only**: Pass code + description to an LLM that scores syntax, logic, and quality
   - **Mode B — LLM-as-Judge + Generated Tests**: Additionally generate and execute unit tests against the code

---

## Detailed Requirements

### 1. Code Block Detection During Fact Extraction

**File:** `layers/artifact/fact_table.py` — Modify `LLMFactExtractor`

When the fact extraction prompt processes interactions, any `input` or `output` that contains fenced code blocks (```language ... ```) or indented code should trigger code handling:

- **Fact replacement**: Instead of extracting multiple facts about the code's contents, emit ONE fact:
  ```json
  {
    "fact_id": 42,
    "claim": "The code defines a function that calculates the factorial of a number using recursion.",
    "source": "tech_support",
    "source_type": "agent:tech_support",
    "confidence": "direct",
    "topic": "code",
    "is_code_fact": true
  }
  ```

- **Code extraction**: Append the code block to a separate collection:
  ```json
  {
    "code_id": 1,
    "fact_id": 42,
    "source": "tech_support",
    "source_type": "agent:tech_support",
    "description": "Defines a function that calculates the factorial of a number using recursion.",
    "language": "python",
    "code": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n-1)",
    "context": "Agent was asked to write a Python function for factorial calculation."
  }
  ```

**Implementation approach**: Add a `code_blocks` field to the `FactTableGenerator.generate_fact_table()` return value. The LLM prompt should be updated to instruct it to:
- Detect code blocks in the interaction I/O
- Output a single `is_code_fact: true` fact instead of multiple sub-facts about the code
- Output the extracted code separately in a `code_blocks` array in the JSON response

### 2. Code Blocks JSON Output

**File:** `layers/artifact/code_blocks.py` — New file

```python
@dataclass
class CodeBlock:
    code_id: int
    fact_id: int           # Links to the replacement fact in fact_table
    source: str
    source_type: str
    description: str       # LLM-generated description of what the code does
    language: str          # Detected or inferred language
    code: str              # Raw code block
    context: str           # Surrounding context from the trace
```

The `FactTableGenerator` should write `code_blocks.json` alongside `fact_table.json` in the same output directory.

### 3. Code Evaluation Module

**File:** `layers/artifact/code_eval.py` — New file

This module provides the two evaluation modes.

#### 3a. LLM-as-Judge Evaluator

**Class:** `CodeJudgeEvaluator`

- Takes `code_blocks.json` as input
- For each code block, sends a prompt to an LLM (configurable, default: gpt-oss-120b via OpenRouter) with:
  - The code block
  - The natural language description
  - The original context
- The judge LLM returns structured scores:

```python
@dataclass
class CodeJudgeScore:
    code_id: int
    syntax_score: float        # 0-10: Is the code syntactically valid?
    logic_score: float         # 0-10: Does the logic match the description?
    quality_score: float       # 0-10: Code style, readability, best practices
    correctness_score: float   # 0-10: Would this code actually work?
    overall_score: float       # Weighted average
    feedback: str              # Free-text explanation
    language: str
    has_errors: bool
    error_details: Optional[str]
```

**Judge prompt design**: The prompt should instruct the LLM to:
1. Parse the code mentally
2. Check syntax for the given language
3. Verify the logic matches the description
4. Assess code quality (naming, structure, edge cases)
5. Provide scores 0-10 for each dimension
6. Return structured JSON

#### 3b. Test Generator + Runner

**Class:** `CodeTestEvaluator`

- Takes `code_blocks.json` as input
- For each code block, sends a prompt to an LLM to generate unit tests based on:
  - The code block
  - The description of what it does
  - The context
- Generated tests are written to temp files
- Tests are executed in a sandboxed subprocess (with timeout, resource limits)
- Results captured:

```python
@dataclass
class CodeTestResult:
    code_id: int
    tests_generated: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    execution_time_ms: float
    test_details: list[TestDetail]   # Per-test results
    coverage_estimate: Optional[float]
    overall_score: float             # 0-10 based on pass/fail ratio
    generated_tests: str             # The actual test code
    execution_output: str            # Full stdout/stderr
```

**Test execution safety**:
- Use `subprocess.run()` with timeout (default 30s)
- Restrict to allowed languages: Python, JavaScript (extendable)
- For Python: use `unittest` or `pytest` format
- Isolate temp files in `code_eval_tmp/` directory
- Clean up after execution

#### 3c. Benchmark Integration

**Class:** `CodeBenchmarkScorer`

Optionally incorporate existing coding benchmarks/metrics:

- **HumanEval-style pass@k**: Generate N test cases per code block, measure pass rate
- **CodeBLEU**: Compare generated code against reference implementations (if available)
- **Complexity metrics**: Cyclomatic complexity, lines of code, nesting depth
- **Security scanning**: Basic pattern matching for common vulnerabilities (SQL injection, eval, etc.)

These are optional enhancements that extend the base LLM-as-judge + test evaluation.

### 4. CLI Integration

**File:** `layers/artifact/main.py` — Add new step

Add `"code_eval"` as a valid artifact step:

```python
ARTIFACT_STEPS = ("parse", "facts", "hallucination", "roscoe", "code_eval", "all")
```

**Usage:**
```bash
# Step 1: Generate fact table (already extracts code blocks)
python -m layers.artifact.main facts -t traces/trace.json -o evaluation_output/run1

# Step 2: Run code evaluation (LLM-as-judge only)
python -m layers.artifact.main code_eval -f evaluation_output/run1/fact_table.json --mode judge

# Step 2: Run code evaluation (judge + tests)
python -m layers.artifact.main code_eval -f evaluation_output/run1/fact_table.json --mode full

# Step 2: Run code evaluation (tests only)
python -m layers.artifact.main code_eval -f evaluation_output/run1/fact_table.json --mode tests
```

**CLI arguments for code_eval:**
- `--mode`: `judge` | `tests` | `full` (default: `judge`)
- `--judge-model`: Override the LLM model for judging (default: same as fact extraction model)
- `--test-model`: Override the LLM model for test generation (default: same as judge model)
- `--test-timeout`: Timeout in seconds for test execution (default: 30)
- `--languages`: Restrict evaluation to specific languages (default: all detected)
- `--include-benchmarks`: Enable benchmark metrics (default: False)

### 5. Output Structure

```
evaluation_output/
└── run1/
    ├── fact_table.json           # Existing (now includes is_code_fact flags)
    ├── code_blocks.json          # NEW: extracted code blocks
    ├── code_eval/
    │   ├── judge_scores.json     # LLM-as-judge results
    │   ├── test_results.json     # Test generation + execution results
    │   ├── generated_tests/      # Temp test files (cleaned after run)
    │   └── code_eval_summary.json # Combined summary with overall scores
    ├── manifest.json             # Updated to include code_eval
    └── ...                       # Existing outputs
```

### 6. Configuration

**File:** `layers/config.py` — Add code eval settings

```python
# Code Evaluation Settings
CODE_EVAL_MODEL = os.environ.get("CODE_EVAL_MODEL", FACT_LLM_MODEL)
CODE_EVAL_JUDGE_TEMPERATURE = 0.0
CODE_EVAL_TEST_TEMPERATURE = 0.3  # Slightly higher for creative test generation
CODE_EVAL_TEST_TIMEOUT = 30       # Seconds
CODE_EVAL_SUPPORTED_LANGUAGES = ["python", "javascript", "typescript"]
CODE_EVAL_ENABLE_BENCHMARKS = False
CODE_EVAL_MAX_CODE_LENGTH = 10000  # Skip abnormally large code blocks
```

### 7. Fact Table Prompt Update

**File:** `layers/artifact/process_facts_prompt.txt` — Add code handling instructions

Add a section to the prompt instructing the LLM to:

```
### CODE BLOCK HANDLING

When an interaction contains fenced code blocks (```language ... ```) or significant indented code:

1. DO NOT extract multiple small facts about individual lines or functions in the code.
2. INSTEAD, emit ONE fact with `is_code_fact: true` summarizing what the code does at a high level.
3. ALSO extract the complete code block into a separate `code_blocks` array in your response.

Example output format:
{
  "facts": [
    {
      "fact_id": 1,
      "claim": "The code defines a REST API endpoint that accepts POST requests to create users.",
      "source": "backend_agent",
      "source_type": "agent:backend_agent",
      "confidence": "direct",
      "topic": "code",
      "is_code_fact": true
    }
  ],
  "code_blocks": [
    {
      "code_id": 1,
      "fact_id": 1,
      "source": "backend_agent",
      "source_type": "agent:backend_agent",
      "description": "Defines a REST API endpoint that accepts POST requests to create users.",
      "language": "python",
      "code": "@app.post('/users')\ndef create_user(user: UserSchema):\n    db.add(user)\n    return user",
      "context": "Agent was asked to create a user registration endpoint."
    }
  ]
}
```

---

## Architecture Summary

```
trace.json
    │
    ▼
ArtifactLayerParser  ──▶  artifact_layer_traces.json
    │
    ▼
LLMFactExtractor (modified)
    │
    ├──▶ fact_table.json  (with is_code_fact flags)
    │
    └──▶ code_blocks.json (NEW)
              │
              ▼
    Code Evaluation Pipeline
              │
        ┌─────┴─────┐
        ▼           ▼
   CodeJudge    CodeTestEvaluator
   Evaluator         │
        │       ┌────┴────┐
        ▼       ▼         ▼
   judge_   generated  test_
   scores   tests      results
   .json    (.py/.js)  .json
        │       │         │
        └───────┴─────────┘
                │
                ▼
        code_eval_summary.json
```

---

## Key Design Decisions

1. **Code blocks are a separate artifact, not facts**: Code has its own evaluation methodology (syntax, execution) that doesn't fit the fact/claim model
2. **The fact replacement is a summary, not the code**: The fact table stays clean — one fact per code block, not dozens of micro-facts about code internals
3. **Two-tier evaluation**: Judge-only for fast feedback, full with tests for thorough analysis
4. **Modular design**: Each evaluator is independent and can be run separately or combined
5. **Safe test execution**: Sandboxed subprocess with timeouts, no network, limited resources
6. **Benchmark integration is opt-in**: Keeps the default pipeline fast; benchmarks add overhead

---

## Files to Create/Modify

| File | Action | Description |
|------|--------|-------------|
| `layers/artifact/code_blocks.py` | CREATE | CodeBlock dataclass and code extraction utilities |
| `layers/artifact/code_eval.py` | CREATE | Main code evaluation module (judge + tests + benchmarks) |
| `layers/artifact/fact_table.py` | MODIFY | Add code block detection and extraction to LLMFactExtractor |
| `layers/artifact/process_facts_prompt.txt` | MODIFY | Add code block handling instructions to the prompt |
| `layers/artifact/main.py` | MODIFY | Add `code_eval` step and CLI arguments |
| `layers/artifact/models.py` | MODIFY | Add code-related fields to artifact models if needed |
| `layers/config.py` | MODIFY | Add code evaluation configuration constants |
| `layers/artifact/printer.py` | MODIFY | Add code evaluation summary printing |
| `evaluation_output/*/code_eval/` | AUTO-GENERATED | Output directory structure |

---

## Testing Strategy

1. **Unit tests** for `CodeBlock` extraction from trace interactions
2. **Integration test** with a trace containing code blocks (use the existing `call_center` or `research_team` examples, or create a new `code_heavy` example)
3. **Judge evaluator test**: Verify scores are within 0-10 range and JSON structure is valid
4. **Test evaluator test**: Verify test generation produces valid Python, test execution works in sandbox
5. **End-to-end**: Run `facts` step then `code_eval` step on a code-heavy trace

---

## Open Questions (for implementation discussion)

1. Should `code_blocks.json` support code blocks from both agent responses AND tool outputs, or just agent responses?
2. For the judge prompt: should we use few-shot examples of code + scores to calibrate the LLM?
3. For test execution: should we support running tests in Docker containers for extra isolation?
4. Should the benchmark scorer integrate with specific frameworks (e.g., HumanEval, MBPP datasets) or just compute generic metrics?
