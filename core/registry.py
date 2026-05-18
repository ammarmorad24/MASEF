"""
MASEF Runtime Registry
=======================

Single point of access for every shared evaluation resource:

* one LLM-as-a-Judge (with per-role overrides) — :meth:`MASEFRegistry.judge`
* one NLI model + tokenizer                    — :meth:`MASEFRegistry.nli`
* one sentence embedder                        — :meth:`MASEFRegistry.embedder`
* ReCEval PVI / InfoGain models                — :meth:`MASEFRegistry.pvi_models`

The registry wraps the shared :class:`core.models.ModelManager` (which keeps
its lazy-loading + VRAM lifecycle behaviour) and the :mod:`core.llm`
``LLMConfig`` factory. Every layer should pull models from here instead of
constructing its own caches.

Use :func:`init_registry` once at the top of an entry point (run_evaluation,
run_example, dashboard, individual layer mains) and :func:`get_registry`
everywhere else.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np

from core.config import JudgeConfig, MASEFConfig, load_config
from core.llm import LLMConfig, get_llm
from core.models import ModelManager


# ---------------------------------------------------------------------------
#  Judge LLM dispatcher
# ---------------------------------------------------------------------------

_PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
    "nvidia":     {"api_key_env": "NVIDIA_API_KEY",     "base_url": "https://integrate.api.nvidia.com/v1"},
    "openrouter": {"api_key_env": "OPENROUTER_API_KEY", "base_url": "https://openrouter.ai/api/v1"},
    "groq":       {"api_key_env": "GROQ_API_KEY",       "base_url": "https://api.groq.com/openai/v1"},
    "cerebras":   {"api_key_env": "CEREBRAS_API_KEY",   "base_url": "https://api.cerebras.ai/v1"},
    "openai":     {"api_key_env": "OPENAI_API_KEY",     "base_url": None},
    "google":     {"api_key_env": "GOOGLE_API_KEY",     "base_url": None},
    "vllm":       {"api_key_env": "VLLM_API_KEY",       "base_url": None},
    "ollama":     {"api_key_env": "OLLAMA_API_KEY",     "base_url": "http://localhost:11434/v1"},
}


def _judge_config_to_llm_config(cfg: JudgeConfig) -> LLMConfig:
    """Translate the structured ``JudgeConfig`` to a legacy ``LLMConfig``.

    Falls back to provider defaults for ``api_key_env`` / ``base_url`` when
    the YAML omits them, so the user only needs ``provider: groq`` to switch.
    """

    provider = cfg.provider.lower()
    defaults = _PROVIDER_DEFAULTS.get(provider, {})

    api_key_env = cfg.api_key_env or defaults.get("api_key_env") or "OPENAI_API_KEY"
    base_url = cfg.base_url if cfg.base_url is not None else defaults.get("base_url")

    # Map provider name to the LLMConfig "provider" attribute (google vs openai).
    llm_provider = "google" if provider == "google" else "openai"

    return LLMConfig(
        model=cfg.model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        provider=llm_provider,
        api_key_env_var=api_key_env,
        base_url=base_url,
        extra_headers=cfg.extra_headers,
        extra_body=cfg.extra_body,
        max_retries=cfg.max_retries,
        request_timeout=cfg.request_timeout,
    )


# ---------------------------------------------------------------------------
#  NLI service (thin wrapper around ModelManager)
# ---------------------------------------------------------------------------


class NLIService:
    """Convenience wrapper exposing the shared NLI model + tokenizer + idx."""

    def __init__(self, manager: ModelManager):
        self._manager = manager

    @property
    def manager(self) -> ModelManager:
        return self._manager

    def get(self) -> Tuple[Any, Any]:
        return self._manager.get_nli_model()

    @property
    def contradiction_idx(self) -> int:
        return self._manager.contradiction_idx

    @property
    def entailment_idx(self) -> int:
        return self._manager.entailment_idx

    def unload(self) -> None:
        self._manager.unload_nli()


# ---------------------------------------------------------------------------
#  Embedder service
# ---------------------------------------------------------------------------


class EmbedderService:
    """Shared sentence embedder, exposed as a callable ``embed(texts)``."""

    def __init__(self, manager: ModelManager):
        self._manager = manager

    @property
    def manager(self) -> ModelManager:
        return self._manager

    def model(self):  # SentenceTransformer instance
        return self._manager.get_sentence_model()

    def encode(
        self,
        texts: Union[str, Iterable[str]],
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)
        if not texts:
            return np.zeros((0, 0))
        return self._manager.get_sentence_model().encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=convert_to_numpy,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
        )

    def unload(self) -> None:
        self._manager.unload_sentence_model()


# ---------------------------------------------------------------------------
#  Registry
# ---------------------------------------------------------------------------


class MASEFRegistry:
    """Container for every shared model + the active :class:`MASEFConfig`."""

    def __init__(self, config: Optional[MASEFConfig] = None):
        self.config: MASEFConfig = config or load_config()

        device = self.config.nli.device
        device_arg = None if device == "auto" else device

        # Shared ModelManager — single owner of embedder + NLI + ReCEval.
        self._model_manager = ModelManager(
            sentence_model_name=self.config.embedder.model,
            nli_model_name=self.config.nli.model,
            device=device_arg,
            embedder_fp16=self.config.embedder.fp16,
            nli_fp16=self.config.nli.fp16,
            pvi_inp_dir=Path(self.config.receval.pvi_inp_dir)
                if self.config.receval.pvi_inp_dir else None,
            pvi_noinp_dir=Path(self.config.receval.pvi_noinp_dir)
                if self.config.receval.pvi_noinp_dir else None,
            infogain_model=self.config.receval.ig_model,
        )

        self._nli = NLIService(self._model_manager)
        self._embedder = EmbedderService(self._model_manager)

        # Cached LangChain LLM clients keyed by role.
        self._judge_cache: Dict[str, Any] = {}

    # ── Judge LLM ──────────────────────────────────────────────────────

    def judge(self, role: Optional[str] = None) -> Any:
        """Return the (cached) judge LLM for ``role`` (e.g. ``"code_judge"``)."""
        key = role or "default"
        if key not in self._judge_cache:
            judge_cfg = self.config.resolved_judge(role)
            self._judge_cache[key] = get_llm(_judge_config_to_llm_config(judge_cfg))
        return self._judge_cache[key]

    def judge_config(self, role: Optional[str] = None) -> JudgeConfig:
        """Return the resolved :class:`JudgeConfig` for ``role`` (read-only)."""
        return self.config.resolved_judge(role)

    def clear_judge(self, role: Optional[str] = None) -> None:
        """Drop cached LLM client(s); useful for tests / when swapping creds."""
        if role is None:
            self._judge_cache.clear()
        else:
            self._judge_cache.pop(role, None)

    # ── NLI ────────────────────────────────────────────────────────────

    @property
    def nli(self) -> NLIService:
        return self._nli

    # ── Embeddings ─────────────────────────────────────────────────────

    @property
    def embedder(self) -> EmbedderService:
        return self._embedder

    def embed(
        self,
        texts: Union[str, Iterable[str]],
        **kwargs: Any,
    ) -> np.ndarray:
        """Convenience shortcut: ``registry.embed(texts)``."""
        return self._embedder.encode(texts, **kwargs)

    # ── ReCEval pass-through ───────────────────────────────────────────

    def pvi_models(self) -> Tuple[Any, Any, Any, Any]:
        return self._model_manager.get_pvi_models()

    def infogain_model(self) -> Tuple[Any, Any]:
        return self._model_manager.get_infogain_model()

    @property
    def model_manager(self) -> ModelManager:
        """Underlying :class:`ModelManager` — exposed for legacy callers."""
        return self._model_manager

    # ── VRAM lifecycle ─────────────────────────────────────────────────

    def unload_nli(self) -> None:
        self._model_manager.unload_nli()

    def unload_embedder(self) -> None:
        self._model_manager.unload_sentence_model()

    def unload_pvi(self) -> None:
        self._model_manager.unload_pvi()

    def unload_infogain(self) -> None:
        self._model_manager.unload_infogain()

    def unload_all(self) -> None:
        self._model_manager.unload_all()

    @contextmanager
    def scope(self, *unload_after: str) -> Iterator["MASEFRegistry"]:
        """Context manager that unloads named resources on exit.

        Usage::

            with registry.scope("nli"):
                run_nli_phase()
            # NLI is unloaded; PVI can now load safely.

        Valid names: ``nli``, ``embedder``, ``pvi``, ``infogain``, ``all``.
        """
        try:
            yield self
        finally:
            for name in unload_after:
                method = {
                    "nli":       self.unload_nli,
                    "embedder":  self.unload_embedder,
                    "pvi":       self.unload_pvi,
                    "infogain":  self.unload_infogain,
                    "all":       self.unload_all,
                }.get(name.lower())
                if method is None:
                    raise ValueError(
                        f"Unknown scope target: {name!r} "
                        "(expected nli|embedder|pvi|infogain|all)"
                    )
                method()


# ---------------------------------------------------------------------------
#  Global accessor
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.RLock()
_REGISTRY: Optional[MASEFRegistry] = None


def init_registry(
    config: Optional[Union[MASEFConfig, str, Path]] = None,
    *,
    force: bool = False,
) -> MASEFRegistry:
    """Initialise the global :class:`MASEFRegistry`.

    Parameters
    ----------
    config:
        Either a :class:`MASEFConfig`, a path to a YAML file (``str`` /
        ``Path``), or ``None`` for built-in defaults + ``$MASEF_CONFIG``.
    force:
        If a registry already exists, replace it instead of returning the
        existing instance.
    """
    global _REGISTRY
    with _REGISTRY_LOCK:
        if _REGISTRY is not None and not force:
            return _REGISTRY

        if config is None or isinstance(config, (str, Path)):
            resolved = load_config(config)
        elif isinstance(config, MASEFConfig):
            resolved = config
        else:
            raise TypeError(
                f"config must be MASEFConfig, str, Path or None; got {type(config)}"
            )

        _REGISTRY = MASEFRegistry(resolved)
        return _REGISTRY


def get_registry() -> MASEFRegistry:
    """Return the active registry; auto-initialise with defaults if needed.

    Auto-initialisation keeps every call site simple — modules can call
    :func:`get_registry` without worrying about whether ``init_registry`` was
    called yet. For production runs, callers should still call
    :func:`init_registry` explicitly at the top of the entry point so the
    YAML / CLI overrides take effect.
    """
    global _REGISTRY
    with _REGISTRY_LOCK:
        if _REGISTRY is None:
            _REGISTRY = MASEFRegistry()
        return _REGISTRY


def reset_registry() -> None:
    """Drop the global registry. Intended for tests."""
    global _REGISTRY
    with _REGISTRY_LOCK:
        if _REGISTRY is not None:
            try:
                _REGISTRY.unload_all()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
        _REGISTRY = None


__all__ = [
    "EmbedderService",
    "MASEFRegistry",
    "NLIService",
    "get_registry",
    "init_registry",
    "reset_registry",
]