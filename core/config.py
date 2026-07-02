"""
MASEF Configuration
====================

Single source of truth for every model and threshold used in the framework.

Layout
------

  judge:    one LLM-as-a-Judge shared by all layers (with optional per-role
            overrides for ``code_judge``, ``code_test``, ``fact_polish``,
            ``tool_opportunity``, ``tft``).
  nli:      one Natural Language Inference model.
  embedder: one sentence-embedding model.
  receval:  ReCEval-specific models (PVI + InfoGain).
  thresholds: similarity / groundedness / TFT cut-offs.
  artifact / code_eval / performance: layer-level knobs.

The config is loaded from (in priority order, last wins):

  1. Built-in defaults below.
  2. YAML file at ``--config`` / ``$MASEF_CONFIG`` (if it exists).
  3. Environment variables (``FACT_LLM_MODEL``, ``CODE_EVAL_MODEL``,
     ``LLM_MAX_TOKENS`` …) preserved for backwards-compat.
  4. CLI overrides (flat ``--judge-provider`` style, see :func:`add_config_args`).

Use :func:`load_config` once at process start and pass the resulting
:class:`MASEFConfig` to :func:`core.registry.init_registry`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

try:  # PyYAML is required for YAML config; we degrade gracefully if missing
    import yaml
except ImportError:  # pragma: no cover - tested through requirements.txt
    yaml = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
#  Pydantic models
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    """Base model that rejects unknown fields and is immutable after load."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class JudgeOverride(_Strict):
    """Per-role override of judge fields. Any field left ``None`` inherits."""

    provider: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    extra_headers: Optional[Dict[str, str]] = None


class JudgeConfig(_Strict):
    """Shared LLM-as-a-Judge configuration."""

    provider: str = "nvidia"  # nvidia | openrouter | google | groq | cerebras | openai | vllm | ollama
    model: str = "google/diffusiongemma-26b-a4b-it"
    temperature: float = 0.0
    max_tokens: int = 8192
    api_key_env: str = "NVIDIA_API_KEY"
    base_url: Optional[str] = "https://integrate.api.nvidia.com/v1"
    extra_body: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {
            "chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}
        }
    )
    extra_headers: Optional[Dict[str, str]] = None
    max_retries: int = 3
    request_timeout: float = 120.0

    overrides: Dict[str, JudgeOverride] = Field(
        default_factory=lambda: {
            # ── Artifact layer ────────────────────────────────────────────
            # ``fact_polish`` and ``tool_opportunity`` previously came from
            # ``LLMConfig.artifact()`` / ``LLMConfig.artifact_tool_opp()`` —
            # both Nvidia + z-ai/glm4.7 + max_tokens=8192 + thinking on.
            # Inheriting from the base ``JudgeConfig`` already gives us that,
            # but we still register the roles so callers can swap them out
            # from the YAML without editing code.
            "fact_polish": JudgeOverride(),
            "tool_opportunity": JudgeOverride(),

            # ── Tools layer ───────────────────────────────────────────────
            # TFT used to spawn its own OpenRouter client with
            # ``nvidia/nemotron-3-super-120b-a12b:free``. We now route it
            # through the shared judge by default; users override via YAML.
            "tft": JudgeOverride(),

            # ── Code-eval layer ───────────────────────────────────────────
            # Both ``CodeJudgeEvaluator`` and ``CodeTestEvaluator`` used to
            # call ``LLMConfig.openrouter(model=CODE_EVAL_MODEL)`` directly
            # (default model ``openai/gpt-oss-120b``, temperatures 0.0/0.2,
            # ``max_tokens=None`` → 4000 from LLMConfig).
            "code_judge": JudgeOverride(
                provider="openrouter",
                model="openai/gpt-oss-120b",
                temperature=0.0,
                max_tokens=4000,
                api_key_env="OPENROUTER_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                extra_body=None,
            ),
            "code_test": JudgeOverride(
                provider="openrouter",
                model="openai/gpt-oss-120b",
                temperature=0.2,
                max_tokens=4000,
                api_key_env="OPENROUTER_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                extra_body=None,
            ),
        }
    )


class NLIConfig(_Strict):
    """Single NLI model used by every layer that needs entailment."""

    model: str = "cross-encoder/nli-deberta-v3-large"
    device: str = "auto"  # auto | cpu | cuda | cuda:0 …
    fp16: bool = True
    batch: str | int = "auto"  # "auto" → compute_safe_nli_batch
    enabled: bool = True


class EmbedderConfig(_Strict):
    """Single sentence-embedding model used by every layer."""

    model: str = "BAAI/bge-large-en-v1.5"
    device: str = "auto"
    fp16: bool = True


class ReCEvalConfig(_Strict):
    enabled: bool = False
    infogain: bool = True
    pvi_inp_dir: Optional[str] = None
    pvi_noinp_dir: Optional[str] = None
    ig_model: str = "gpt2-xl"


class ThresholdConfig(_Strict):
    similarity: float = 0.85
    groundedness: float = 0.7
    kg_confidence: float = 0.5
    tft_semantic: float = 0.30
    tool_opportunity: float = 0.35


class ArtifactLayerConfig(_Strict):
    extraction_mode: str = "llm"
    format_compliance_strict: bool = True
    kg_enabled: bool = True
    kg_contradiction_mode: str = "semantic"  # strict | relaxed | semantic


class CodeEvalConfig(_Strict):
    max_code_length: int = 5000
    test_timeout_s: int = 30
    supported_languages: List[str] = Field(
        default_factory=lambda: [
            "python", "py", "javascript", "js", "typescript", "ts",
        ]
    )


class PerformanceLayerConfig(_Strict):
    metrics: List[str] = Field(
        default_factory=lambda: [
            "latency", "throughput", "resource_utilization", "cost_analysis", "scalability",
        ]
    )
    latency_hotspot_sigma: float = 2.0
    resource_monitor_interval_ms: int = 500
    enable_runtime_monitoring: bool = False


class OutputConfig(_Strict):
    dir: str = "evaluation_output"


class MASEFConfig(_Strict):
    """Top-level configuration object passed to :class:`MASEFRegistry`."""

    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    nli: NLIConfig = Field(default_factory=NLIConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    receval: ReCEvalConfig = Field(default_factory=ReCEvalConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    artifact: ArtifactLayerConfig = Field(default_factory=ArtifactLayerConfig)
    code_eval: CodeEvalConfig = Field(default_factory=CodeEvalConfig)
    performance: PerformanceLayerConfig = Field(default_factory=PerformanceLayerConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    # ---------------------------------------------------------------- helpers

    def resolved_judge(self, role: str | None = None) -> JudgeConfig:
        """Return a ``JudgeConfig`` with the per-role override applied."""
        if not role:
            return self.judge
        override = self.judge.overrides.get(role)
        if override is None:
            return self.judge
        merged = self.judge.model_dump()
        # Don't carry overrides into the merged config or it recurses
        merged.pop("overrides", None)
        for key, value in override.model_dump(exclude_none=True).items():
            merged[key] = value
        merged_cfg = JudgeConfig(**merged, overrides=self.judge.overrides)
        return merged_cfg


# ---------------------------------------------------------------------------
#  YAML loading
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise ImportError(
            "PyYAML is required to load MASEF YAML configs. "
            "Run: pip install pyyaml"
        )
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(
            f"MASEF config at {path} must be a YAML mapping, got {type(data).__name__}"
        )
    return data


# ---------------------------------------------------------------------------
#  Env-var compatibility shim
# ---------------------------------------------------------------------------


def _apply_env_overlay(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Map legacy env vars onto the structured config so old workflows still work."""

    judge_env = {
        "LLM_MAX_TOKENS": ("max_tokens", int),
    }
    judge = payload.setdefault("judge", {})
    for env_name, (field, cast) in judge_env.items():
        raw = os.environ.get(env_name)
        if raw:
            try:
                judge[field] = cast(raw)
            except (TypeError, ValueError):
                pass

    # Code eval model lives on the judge override path.
    code_eval_model = os.environ.get("CODE_EVAL_MODEL")
    if code_eval_model:
        overrides = judge.setdefault("overrides", {})
        code_judge = overrides.setdefault("code_judge", {})
        code_test = overrides.setdefault("code_test", {})
        code_judge.setdefault("provider", "openrouter")
        code_judge.setdefault("model", code_eval_model)
        code_judge.setdefault("api_key_env", "OPENROUTER_API_KEY")
        code_judge.setdefault(
            "base_url", "https://openrouter.ai/api/v1",
        )
        code_test.setdefault("provider", "openrouter")
        code_test.setdefault("model", code_eval_model)
        code_test.setdefault("api_key_env", "OPENROUTER_API_KEY")
        code_test.setdefault(
            "base_url", "https://openrouter.ai/api/v1",
        )

    fact_llm = os.environ.get("FACT_LLM_MODEL")
    if fact_llm:
        # ``FACT_LLM_MODEL`` historically pointed at a Cerebras model for fact
        # extraction. Surface it through ``fact_polish`` so the registry can
        # route the dedicated role to it.
        overrides = judge.setdefault("overrides", {})
        fact_polish = overrides.setdefault("fact_polish", {})
        fact_polish.setdefault("model", fact_llm)

    return payload


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------


def load_config(
    path: Optional[str | Path] = None,
    *,
    overrides: Optional[Dict[str, Any]] = None,
) -> MASEFConfig:
    """Load MASEF config from defaults + YAML + env vars + overrides.

    Parameters
    ----------
    path:
        Path to a YAML file. If ``None``, checks ``$MASEF_CONFIG`` and then
        the project-root ``configs/default.yaml`` (if present).
    overrides:
        Nested dict applied on top of the YAML payload (used by CLI overlays).
    """

    payload: Dict[str, Any] = {}

    # 1. YAML file
    resolved_path: Optional[Path] = None
    if path is not None:
        resolved_path = Path(path)
    elif os.environ.get("MASEF_CONFIG"):
        resolved_path = Path(os.environ["MASEF_CONFIG"])
    else:
        repo_default = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        if repo_default.exists():
            resolved_path = repo_default

    if resolved_path is not None and resolved_path.exists():
        payload = _load_yaml(resolved_path)

    # 2. Env-var overlay (legacy)
    payload = _apply_env_overlay(payload)

    # 3. Explicit overrides (CLI)
    if overrides:
        payload = _deep_merge(payload, overrides)

    return MASEFConfig.model_validate(payload)


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overlay`` into ``base`` (overlay wins for scalars)."""
    out: Dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


# ---------------------------------------------------------------------------
#  CLI integration  (flat ``--judge-provider`` style)
# ---------------------------------------------------------------------------


def _parse_bool(value: str | bool | int) -> bool:
    """Parse common truthy strings for CLI flags."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    norm = value.strip().lower()
    if norm in {"1", "true", "yes", "y", "on"}:
        return True
    if norm in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean from {value!r}")


# Map of CLI flag → (config path, type cast). The flag is added as
# ``--<flag>`` with underscores → dashes.
_CLI_FLAGS: Tuple[Tuple[str, Tuple[str, ...], Any], ...] = (
    ("judge-provider",       ("judge", "provider"),         str),
    ("judge-model",          ("judge", "model"),            str),
    ("judge-temperature",    ("judge", "temperature"),      float),
    ("judge-max-tokens",     ("judge", "max_tokens"),       int),
    ("judge-api-key-env",    ("judge", "api_key_env"),      str),
    ("judge-base-url",       ("judge", "base_url"),         str),

    ("nli-model",            ("nli", "model"),              str),
    ("nli-device",           ("nli", "device"),             str),
    ("nli-fp16",             ("nli", "fp16"),               _parse_bool),
    ("nli-enabled",          ("nli", "enabled"),            _parse_bool),

    ("embedder-model",       ("embedder", "model"),         str),
    ("embedder-device",      ("embedder", "device"),        str),
    ("embedder-fp16",        ("embedder", "fp16"),          _parse_bool),

    ("similarity-threshold", ("thresholds", "similarity"),       float),
    ("groundedness-threshold", ("thresholds", "groundedness"),   float),
    ("tft-semantic-threshold", ("thresholds", "tft_semantic"),   float),

    # NOTE: ``--output-dir`` intentionally not exposed here — each entry
    # point already takes ``-o/--output-dir`` and feeds it forward
    # (entry points may forward ``args.output_dir`` into the registry config
    # by passing ``output={"dir": args.output_dir}`` to ``load_config``).
)


def add_config_args(parser) -> None:
    """Attach MASEF config flags to an ``argparse`` parser.

    The user can override anything from the YAML / defaults via flat flags:

        --judge-provider groq --judge-model openai/gpt-oss-120b --embedder-model all-MiniLM-L6-v2
    """
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help=(
            "Path to MASEF YAML config. Falls back to $MASEF_CONFIG, then "
            "configs/default.yaml in the repo root."
        ),
    )
    for flag, _path, _cast in _CLI_FLAGS:
        parser.add_argument(f"--{flag}", default=None, type=str)


def config_from_args(args) -> MASEFConfig:
    """Build a :class:`MASEFConfig` from argparse ``Namespace``."""
    overrides: Dict[str, Any] = {}
    for flag, path, cast in _CLI_FLAGS:
        attr = flag.replace("-", "_")
        value = getattr(args, attr, None)
        if value is None or value == "":
            continue
        try:
            casted = cast(value)
        except (TypeError, ValueError) as exc:  # pragma: no cover - argparse already validates
            raise SystemExit(f"Invalid value for --{flag}: {value} ({exc})") from exc
        cursor = overrides
        for key in path[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[path[-1]] = casted

    return load_config(getattr(args, "config", None), overrides=overrides)


__all__ = [
    "ArtifactLayerConfig",
    "CodeEvalConfig",
    "EmbedderConfig",
    "JudgeConfig",
    "JudgeOverride",
    "MASEFConfig",
    "NLIConfig",
    "OutputConfig",
    "PerformanceLayerConfig",
    "ReCEvalConfig",
    "ThresholdConfig",
    "add_config_args",
    "config_from_args",
    "load_config",
]