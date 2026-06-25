"""
Code Evaluation Module
=======================
Provides two evaluation modes for code blocks extracted from MAS traces:
  - Mode A: LLM-as-Judge — scores syntax, logic, quality, correctness
  - Mode B: LLM-as-Judge + Generated Tests — also generates and executes unit tests

Additionally provides optional benchmark metrics (CodeBLEU, complexity, security).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from layers import config
from layers.artifact.processing.extractor import CodeBlock


# ============================================================================
#  Data Models
# ============================================================================

@dataclass
class CodeJudgeScore:
    """LLM-as-judge evaluation result for a single code block."""
    code_id: int
    syntax_score: float           # 0-10
    logic_score: float            # 0-10
    quality_score: float          # 0-10
    correctness_score: float      # 0-10
    overall_score: float          # Weighted average
    feedback: str                 # Free-text explanation
    language: str
    has_errors: bool
    error_details: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TestDetail:
    """Result of a single generated test case."""
    test_name: str
    passed: bool
    error_message: Optional[str] = None
    output: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CodeTestResult:
    """Test generation + execution result for a single code block."""
    code_id: int
    tests_generated: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    execution_time_ms: float
    test_details: list[TestDetail] = field(default_factory=list)
    coverage_estimate: Optional[float] = None
    overall_score: float = 0.0
    generated_tests: str = ""
    execution_output: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d['test_details'] = [td.to_dict() for td in self.test_details]
        return d


@dataclass
class BenchmarkScore:
    """Optional benchmark metrics for a code block."""
    code_id: int
    cyclomatic_complexity: Optional[int] = None
    lines_of_code: int = 0
    max_nesting_depth: int = 0
    security_issues: list[str] = field(default_factory=list)
    codebleu_score: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CodeEvalSummary:
    """Combined summary of all code evaluation results."""
    run_id: str
    total_code_blocks: int
    languages: dict[str, int] = field(default_factory=dict)
    judge_scores: list[CodeJudgeScore] = field(default_factory=list)
    test_results: list[CodeTestResult] = field(default_factory=list)
    benchmark_scores: list[BenchmarkScore] = field(default_factory=list)
    overall_judge_score: float = 0.0
    overall_test_score: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d['judge_scores'] = [js.to_dict() for js in self.judge_scores]
        d['test_results'] = [tr.to_dict() for tr in self.test_results]
        d['benchmark_scores'] = [bs.to_dict() for bs in self.benchmark_scores]
        return d


# ============================================================================
#  LLM-as-Judge Evaluator
# ============================================================================

JUDGE_PROMPT = """You are an expert code reviewer. Evaluate the following code block.

**Language:** {language}

**Description:** {description}

**Context:** {context}

**Code:**
```{language}
{code}
```

Evaluate the code on these dimensions (score 0-10 each):
1. **syntax_score**: Is the code syntactically valid for the stated language?
2. **logic_score**: Does the logic match the description?
3. **quality_score**: Code style, readability, naming, structure, edge cases?
4. **correctness_score**: Would this code actually work correctly?

Also provide:
- **has_errors**: true/false — does the code have any obvious errors?
- **error_details**: If errors exist, describe them; otherwise null
- **feedback**: A brief explanation of your scores

Return ONLY valid JSON in this exact format (no markdown fences, no extra text):
{{
  "syntax_score": <0-10>,
  "logic_score": <0-10>,
  "quality_score": <0-10>,
  "correctness_score": <0-10>,
  "has_errors": <true|false>,
  "error_details": "<string or null>",
  "feedback": "<your evaluation>"
}}"""


class CodeJudgeEvaluator:
    """
    Evaluates code blocks using an LLM as a judge.

    For each code block, sends the code + description + context to an LLM
    and collects structured scores.
    """

    def __init__(self, model: str = None):
        # ``model`` is kept for backwards compatibility — it overrides the
        # ``code_judge`` role on the shared MASEF judge config.
        self._model = model
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            from core.registry import get_registry
            registry = get_registry()
            if self._model:
                registry.config.judge.overrides.setdefault(
                    "code_judge",
                    type(registry.config.judge.overrides["code_judge"])(),
                ).model = self._model
                registry.clear_judge("code_judge")
            self._llm = registry.judge(role="code_judge")
        return self._llm

    def evaluate(self, code_blocks: list[CodeBlock]) -> list[CodeJudgeScore]:
        """Evaluate all code blocks using LLM-as-judge."""
        scores = []
        llm = self._get_llm()
        from core.registry import get_registry
        resolved = get_registry().judge_config(role="code_judge")

        print(f"  Judge evaluation: {len(code_blocks)} code block(s) using {resolved.model}")

        for cb in code_blocks:
            if len(cb.code) > config.CODE_EVAL_MAX_CODE_LENGTH:
                print(f"    [SKIP] Code block {cb.code_id}: exceeds max length "
                      f"({len(cb.code)} > {config.CODE_EVAL_MAX_CODE_LENGTH})")
                continue

            if config.CODE_EVAL_SUPPORTED_LANGUAGES and \
               cb.language not in config.CODE_EVAL_SUPPORTED_LANGUAGES and \
               cb.language != 'unknown':
                print(f"    [SKIP] Code block {cb.code_id}: unsupported language '{cb.language}'")
                continue

            print(f"    Evaluating code block {cb.code_id} ({cb.language})...")
            score = self._evaluate_single(llm, cb)
            scores.append(score)
            print(f"      -> Overall: {score.overall_score:.1f}/10")

        return scores

    def _evaluate_single(self, llm, cb: CodeBlock) -> CodeJudgeScore:
        """Evaluate a single code block."""
        prompt = JUDGE_PROMPT.format(
            language=cb.language,
            description=cb.description,
            context=cb.context or 'No additional context.',
            code=cb.code,
        )

        try:
            response = llm.invoke(prompt)
            raw_text = response.content if hasattr(response, 'content') else str(response)
            data = self._parse_json_response(raw_text)
        except Exception as e:
            print(f"      [ERROR] Judge LLM call failed: {e}")
            return CodeJudgeScore(
                code_id=cb.code_id,
                syntax_score=0.0,
                logic_score=0.0,
                quality_score=0.0,
                correctness_score=0.0,
                overall_score=0.0,
                feedback=f"Evaluation failed: {e}",
                language=cb.language,
                has_errors=True,
                error_details=str(e),
            )

        syntax = float(data.get('syntax_score', 0))
        logic = float(data.get('logic_score', 0))
        quality = float(data.get('quality_score', 0))
        correctness = float(data.get('correctness_score', 0))
        overall = round((syntax * 0.2 + logic * 0.3 + quality * 0.2 + correctness * 0.3), 2)

        return CodeJudgeScore(
            code_id=cb.code_id,
            syntax_score=syntax,
            logic_score=logic,
            quality_score=quality,
            correctness_score=correctness,
            overall_score=overall,
            feedback=data.get('feedback', ''),
            language=cb.language,
            has_errors=bool(data.get('has_errors', False)),
            error_details=data.get('error_details'),
        )

    @staticmethod
    def _parse_json_response(text: str) -> dict:
        """Extract JSON from LLM response."""
        text = text.strip()

        if text.startswith('{'):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass

        # Try markdown fence extraction
        for pattern in [r'```json\s*\n(.*?)```', r'```\s*\n(.*?)```']:
            m = re.search(pattern, text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1).strip())
                except json.JSONDecodeError:
                    continue

        # Try to find JSON object
        m = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

        return {}


# ============================================================================
#  Test Generator + Runner
# ============================================================================

TEST_GENERATOR_PROMPT = """You are an expert test engineer. Generate unit tests for the following code.

**Language:** {language}

**Description:** {description}

**Context:** {context}

**Code:**
```{language}
{code}
```

Generate comprehensive unit tests that verify the code works correctly.
Focus on:
1. Basic functionality (happy path)
2. Edge cases
3. Error handling if applicable

For Python code, use the unittest framework.
For JavaScript code, use a simple assert-based test pattern.

Return ONLY the test code. No markdown fences, no explanations.
The code should be ready to run as-is.

For Python, structure it like:
```python
import unittest
# ... test class with test methods ...
if __name__ == '__main__':
    unittest.main()
```"""


class CodeTestEvaluator:
    """
    Generates and executes unit tests for code blocks.

    For each code block:
    1. Asks an LLM to generate unit tests
    2. Writes tests to a temp file
    3. Executes tests in a sandboxed subprocess
    4. Captures results
    """

    def __init__(self, model: str = None, timeout: int = None):
        self._model = model
        self._timeout = timeout or config.CODE_EVAL_TEST_TIMEOUT
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            from core.registry import get_registry
            registry = get_registry()
            if self._model:
                registry.config.judge.overrides.setdefault(
                    "code_test",
                    type(registry.config.judge.overrides["code_test"])(),
                ).model = self._model
                registry.clear_judge("code_test")
            self._llm = registry.judge(role="code_test")
        return self._llm

    def evaluate(self, code_blocks: list[CodeBlock], tmp_dir: str = None) -> list[CodeTestResult]:
        """Generate and run tests for all code blocks."""
        results = []
        llm = self._get_llm()
        from core.registry import get_registry
        resolved = get_registry().judge_config(role="code_test")

        print(f"  Test evaluation: {len(code_blocks)} code block(s) using {resolved.model}")

        for cb in code_blocks:
            if cb.language not in ('python', 'py', 'unknown'):
                print(f"    [SKIP] Code block {cb.code_id}: test execution only supports Python "
                      f"(got '{cb.language}')")
                continue

            if len(cb.code) > config.CODE_EVAL_MAX_CODE_LENGTH:
                print(f"    [SKIP] Code block {cb.code_id}: exceeds max length")
                continue

            print(f"    Testing code block {cb.code_id}...")
            result = self._evaluate_single(llm, cb, tmp_dir)
            results.append(result)
            print(f"      -> Score: {result.overall_score:.1f}/10 "
                  f"({result.tests_passed}/{result.tests_generated} passed)")

        return results

    def _evaluate_single(
        self, llm, cb: CodeBlock, tmp_dir: str = None
    ) -> CodeTestResult:
        """Generate and run tests for a single code block."""
        # Generate test code
        prompt = TEST_GENERATOR_PROMPT.format(
            language=cb.language,
            description=cb.description,
            context=cb.context or 'No additional context.',
            code=cb.code,
        )

        try:
            response = llm.invoke(prompt)
            raw_text = response.content if hasattr(response, 'content') else str(response)
            test_code = self._extract_test_code(raw_text)
        except Exception as e:
            print(f"      [ERROR] Test generation failed: {e}")
            return CodeTestResult(
                code_id=cb.code_id,
                tests_generated=0,
                tests_passed=0,
                tests_failed=0,
                tests_errored=1,
                execution_time_ms=0.0,
                overall_score=0.0,
                execution_output=f"Test generation failed: {e}",
            )

        if not test_code.strip():
            return CodeTestResult(
                code_id=cb.code_id,
                tests_generated=0,
                tests_passed=0,
                tests_failed=0,
                tests_errored=0,
                execution_time_ms=0.0,
                overall_score=0.0,
                execution_output="No test code generated.",
            )

        # Execute the tests
        return self._run_tests(cb, test_code, tmp_dir)

    def _run_tests(
        self, cb: CodeBlock, test_code: str, tmp_dir: str = None
    ) -> CodeTestResult:
        """Execute generated tests in a sandboxed subprocess."""
        use_tmp_dir = tmp_dir or tempfile.gettempdir()

        # Write the source code + tests to a temp file
        combined_code = self._build_test_file(cb, test_code)

        tmp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.py',
                dir=use_tmp_dir,
                delete=False,
                encoding='utf-8',
            ) as f:
                f.write(combined_code)
                tmp_file = f.name

            start_time = time.monotonic()
            try:
                proc = subprocess.run(
                    ['python', tmp_file],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    cwd=use_tmp_dir,
                )
                elapsed_ms = (time.monotonic() - start_time) * 1000
                stdout = proc.stdout or ''
                stderr = proc.stderr or ''
                output = stdout + '\n' + stderr if stderr else stdout

                # Parse unittest output
                return self._parse_unittest_output(cb.code_id, output, test_code, elapsed_ms)

            except subprocess.TimeoutExpired:
                elapsed_ms = self._timeout * 1000
                return CodeTestResult(
                    code_id=cb.code_id,
                    tests_generated=0,
                    tests_passed=0,
                    tests_failed=0,
                    tests_errored=1,
                    execution_time_ms=elapsed_ms,
                    overall_score=0.0,
                    generated_tests=test_code,
                    execution_output=f"Test execution timed out after {self._timeout}s",
                )
            except FileNotFoundError:
                return CodeTestResult(
                    code_id=cb.code_id,
                    tests_generated=0,
                    tests_passed=0,
                    tests_failed=0,
                    tests_errored=1,
                    execution_time_ms=0.0,
                    overall_score=0.0,
                    generated_tests=test_code,
                    execution_output="Python interpreter not found.",
                )
        finally:
            if tmp_file and os.path.exists(tmp_file):
                try:
                    os.unlink(tmp_file)
                except OSError:
                    pass

    def _build_test_file(self, cb: CodeBlock, test_code: str) -> str:
        """Combine source code and tests into a single executable file."""
        parts = [
            "# Auto-generated test file for code evaluation",
            "# Source code:",
            cb.code,
            "",
            "# Test code:",
            test_code,
        ]
        return '\n'.join(parts)

    @staticmethod
    def _extract_test_code(text: str) -> str:
        """Extract test code from LLM response."""
        text = text.strip()

        # Remove markdown fences if present
        for pattern in [r'```python\s*\n(.*?)```', r'```\s*\n(.*?)```']:
            m = re.search(pattern, text, re.DOTALL)
            if m:
                return m.group(1).strip()

        return text

    @staticmethod
    def _parse_unittest_output(
        code_id: int, output: str, test_code: str, elapsed_ms: float
    ) -> CodeTestResult:
        """Parse unittest output to extract test results."""
        # unittest output: "Ran X tests in Ys" and "OK" or "FAILED (failures=N, errors=M)"
        ran_match = re.search(r'Ran (\d+) test', output)
        tests_run = int(ran_match.group(1)) if ran_match else 0

        ok = 'OK' in output and 'FAILED' not in output
        failed_match = re.search(r'failures=(\d+)', output)
        error_match = re.search(r'errors=(\d+)', output)

        tests_failed = int(failed_match.group(1)) if failed_match else 0
        tests_errored = int(error_match.group(1)) if error_match else 0
        tests_passed = tests_run - tests_failed - tests_errored if ok else (
            tests_run - tests_failed - tests_errored
        )

        if not ok and tests_run == 0:
            # Probably a compilation error or import error
            tests_errored = 1
            tests_passed = 0

        # Parse individual test details from verbose output
        test_details = []
        for line in output.split('\n'):
            line = line.strip()
            if line.startswith('test_') or line.startswith('FAIL:') or line.startswith('ERROR:'):
                test_name = line.split()[0].replace('FAIL:', '').replace('ERROR:', '').strip()
                passed = not (line.startswith('FAIL') or line.startswith('ERROR'))
                test_details.append(TestDetail(
                    test_name=test_name,
                    passed=passed,
                    error_message=line if not passed else None,
                ))

        # Overall score: 0-10 based on pass ratio
        if tests_run > 0:
            overall = round((tests_passed / tests_run) * 10, 2)
        else:
            overall = 0.0

        return CodeTestResult(
            code_id=code_id,
            tests_generated=tests_run,
            tests_passed=max(tests_passed, 0),
            tests_failed=tests_failed,
            tests_errored=tests_errored,
            execution_time_ms=round(elapsed_ms, 2),
            test_details=test_details,
            overall_score=overall,
            generated_tests=test_code,
            execution_output=output,
        )


# ============================================================================
#  Benchmark Scorer (optional)
# ============================================================================

# Security patterns to check
_SECURITY_PATTERNS = [
    (re.compile(r'\beval\s*\(', re.I), 'Use of eval() — potential code injection'),
    (re.compile(r'\bexec\s*\(', re.I), 'Use of exec() — potential code injection'),
    (re.compile(r'__import__\s*\(', re.I), 'Dynamic import — potential code injection'),
    (re.compile(r'\binput\s*\(.*\)', re.I), 'Use of input() — potential injection in Python 2'),
    (re.compile(r'os\.system\s*\(', re.I), 'Use of os.system() — command injection risk'),
    (re.compile(r'subprocess\.call\s*\(.*shell\s*=\s*True', re.I),
     'subprocess with shell=True — command injection risk'),
    (re.compile(r'pickle\.loads?\s*\(', re.I), 'Use of pickle — deserialization vulnerability'),
    (re.compile(r'yaml\.load\s*\((?!.*Loader)', re.I), 'yaml.load without Loader — unsafe deserialization'),
    (re.compile(r'SELECT.*FROM.*WHERE.*\+\s', re.I), 'Possible SQL injection (string concatenation)'),
    (re.compile(r'innerHTML\s*=', re.I), 'innerHTML assignment — XSS risk'),
    (re.compile(r'document\.write\s*\(', re.I), 'document.write — XSS risk'),
]


class CodeBenchmarkScorer:
    """
    Optional benchmark metrics for code blocks.

    Computes:
    - Cyclomatic complexity (approximate)
    - Lines of code
    - Max nesting depth
    - Security pattern matching
    """

    def __init__(self):
        pass

    def score(self, code_blocks: list[CodeBlock]) -> list[BenchmarkScore]:
        """Compute benchmark metrics for all code blocks."""
        scores = []
        for cb in code_blocks:
            score = self._score_single(cb)
            scores.append(score)
        return scores

    def _score_single(self, cb: CodeBlock) -> BenchmarkScore:
        """Compute benchmark metrics for a single code block."""
        code = cb.code
        lines = code.split('\n')

        return BenchmarkScore(
            code_id=cb.code_id,
            cyclomatic_complexity=self._estimate_complexity(code),
            lines_of_code=len([l for l in lines if l.strip() and not l.strip().startswith('#')]),
            max_nesting_depth=self._estimate_nesting(code),
            security_issues=self._scan_security(code),
        )

    @staticmethod
    def _estimate_complexity(code: str) -> int:
        """Estimate cyclomatic complexity by counting decision points."""
        decision_keywords = [
            r'\bif\b', r'\belif\b', r'\belse\s*:', r'\bfor\b', r'\bwhile\b',
            r'\band\b', r'\bor\b', r'\bexcept\b', r'\?\s*:', r'\bcase\b',
            r'&&', r'\|\|',
        ]
        count = 1  # Base complexity
        for kw in decision_keywords:
            count += len(re.findall(kw, code))
        return count

    @staticmethod
    def _estimate_nesting(code: str) -> int:
        """Estimate maximum nesting depth by counting leading whitespace."""
        max_depth = 0
        for line in code.split('\n'):
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip())
            # Assume 4-space indentation
            depth = indent // 4
            max_depth = max(max_depth, depth)
        return max_depth

    @staticmethod
    def _scan_security(code: str) -> list[str]:
        """Scan code for common security vulnerability patterns."""
        issues = []
        for pattern, description in _SECURITY_PATTERNS:
            if pattern.search(code):
                issues.append(description)
        return issues


# ============================================================================
#  Orchestrator
# ============================================================================

class CodeEvaluator:
    """
    Orchestrates the full code evaluation pipeline.

    Supports three modes:
    - 'judge': LLM-as-judge only
    - 'tests': Test generation + execution only
    - 'full': Both judge and tests
    """

    def __init__(
        self,
        mode: str = 'judge',
        judge_model: str = None,
        test_model: str = None,
        test_timeout: int = None,
        include_benchmarks: bool = False,
    ):
        self.mode = mode
        self.judge_model = judge_model
        self.test_model = test_model or judge_model
        self.test_timeout = test_timeout
        self.include_benchmarks = include_benchmarks

        self._judge = None
        self._tester = None
        self._benchmarker = None

    @property
    def judge(self) -> CodeJudgeEvaluator:
        if self._judge is None:
            self._judge = CodeJudgeEvaluator(model=self.judge_model)
        return self._judge

    @property
    def tester(self) -> CodeTestEvaluator:
        if self._tester is None:
            self._tester = CodeTestEvaluator(
                model=self.test_model,
                timeout=self.test_timeout,
            )
        return self._tester

    @property
    def benchmarker(self) -> CodeBenchmarkScorer:
        if self._benchmarker is None:
            self._benchmarker = CodeBenchmarkScorer()
        return self._benchmarker

    def evaluate(
        self,
        code_blocks: list[CodeBlock],
        run_id: str = 'unknown',
        output_dir: str = None,
    ) -> CodeEvalSummary:
        """
        Run the full evaluation pipeline on extracted code blocks.

        Args:
            code_blocks: List of CodeBlock objects to evaluate
            run_id: Identifier for this evaluation run
            output_dir: Directory to write results to

        Returns:
            CodeEvalSummary with all results
        """
        if not code_blocks:
            print("  No code blocks to evaluate.")
            return CodeEvalSummary(run_id=run_id, total_code_blocks=0)

        print(f"\n{'=' * 60}")
        print(f"  CODE EVALUATION ({self.mode.upper()} mode)")
        print(f"{'=' * 60}")
        print(f"  Code blocks: {len(code_blocks)}")

        # Count languages
        languages = {}
        for cb in code_blocks:
            languages[cb.language] = languages.get(cb.language, 0) + 1
        print(f"  Languages  : {', '.join(f'{k} ({v})' for k, v in languages.items())}")

        judge_scores = []
        test_results = []
        benchmark_scores = []

        # Run judge evaluation
        if self.mode in ('judge', 'full'):
            print(f"\n{'-' * 50}")
            print(f"  LLM-as-Judge Evaluation")
            print(f"{'-' * 50}")
            try:
                judge_scores = self.judge.evaluate(code_blocks)
            except Exception as e:
                print(f"  [ERROR] Judge evaluation failed: {e}")

        # Run test evaluation
        if self.mode in ('tests', 'full'):
            print(f"\n{'-' * 50}")
            print(f"  Test Generation + Execution")
            print(f"{'-' * 50}")
            try:
                test_results = self.tester.evaluate(code_blocks)
            except Exception as e:
                print(f"  [ERROR] Test evaluation failed: {e}")

        # Run benchmarks (optional)
        if self.include_benchmarks:
            print(f"\n{'-' * 50}")
            print(f"  Benchmark Metrics")
            print(f"{'-' * 50}")
            try:
                benchmark_scores = self.benchmarker.score(code_blocks)
                for bs in benchmark_scores:
                    if bs.security_issues:
                        print(f"    [WARN] Code block {bs.code_id}: "
                              f"{len(bs.security_issues)} security issue(s)")
            except Exception as e:
                print(f"  [ERROR] Benchmark scoring failed: {e}")

        # Compute overall scores
        overall_judge = 0.0
        if judge_scores:
            overall_judge = round(
                sum(s.overall_score for s in judge_scores) / len(judge_scores), 2
            )

        overall_test = 0.0
        if test_results:
            overall_test = round(
                sum(r.overall_score for r in test_results) / len(test_results), 2
            )

        summary = CodeEvalSummary(
            run_id=run_id,
            total_code_blocks=len(code_blocks),
            languages=languages,
            judge_scores=judge_scores,
            test_results=test_results,
            benchmark_scores=benchmark_scores,
            overall_judge_score=overall_judge,
            overall_test_score=overall_test,
        )

        # Write outputs
        if output_dir:
            self._write_outputs(summary, output_dir)

        # Print summary
        print(f"\n{'=' * 60}")
        print(f"  CODE EVALUATION SUMMARY")
        print(f"{'=' * 60}")
        print(f"  Total code blocks  : {summary.total_code_blocks}")
        if judge_scores:
            print(f"  Overall judge score: {summary.overall_judge_score:.1f}/10")
        if test_results:
            print(f"  Overall test score : {summary.overall_test_score:.1f}/10")
        print(f"{'=' * 60}")

        return summary

    def _write_outputs(self, summary: CodeEvalSummary, output_dir: str) -> None:
        """Write evaluation results to output directory."""
        eval_dir = os.path.join(output_dir, 'code_eval')
        os.makedirs(eval_dir, exist_ok=True)

        # Write judge scores
        if summary.judge_scores:
            judge_path = os.path.join(eval_dir, 'judge_scores.json')
            with open(judge_path, 'w', encoding='utf-8') as f:
                json.dump(
                    [js.to_dict() for js in summary.judge_scores],
                    f, indent=2, ensure_ascii=False,
                )
            print(f"  [OK] Judge scores -> {judge_path}")

        # Write test results
        if summary.test_results:
            test_path = os.path.join(eval_dir, 'test_results.json')
            with open(test_path, 'w', encoding='utf-8') as f:
                json.dump(
                    [tr.to_dict() for tr in summary.test_results],
                    f, indent=2, ensure_ascii=False,
                )
            print(f"  [OK] Test results -> {test_path}")

        # Write benchmark scores
        if summary.benchmark_scores:
            bench_path = os.path.join(eval_dir, 'benchmark_scores.json')
            with open(bench_path, 'w', encoding='utf-8') as f:
                json.dump(
                    [bs.to_dict() for bs in summary.benchmark_scores],
                    f, indent=2, ensure_ascii=False,
                )
            print(f"  [OK] Benchmark scores -> {bench_path}")

        # Write combined summary
        summary_path = os.path.join(eval_dir, 'code_eval_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"  [OK] Summary -> {summary_path}")