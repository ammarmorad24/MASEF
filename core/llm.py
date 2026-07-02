"""
LLM Configuration
=================
Centralized LLM configuration with support for OpenRouter and Google AI Studio.

This module provides a clean interface for LLM initialization
that can be shared across all MAS examples.
"""

import os
from dataclasses import dataclass
from typing import Optional, Dict, Any, Union

from langchain_openai import ChatOpenAI
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None


def _parse_int_env(var_name: str, default: int) -> int:
    """Parse an int env var with a safe fallback."""
    raw = os.getenv(var_name)
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


DEFAULT_MAX_TOKENS = _parse_int_env("LLM_MAX_TOKENS", 4000)

# Project-wide default LLM. Anything that needs an LLM and does not pass an
# explicit model falls back to this. Served via the NVIDIA NIM endpoint (the
# default provider below), so only NVIDIA_API_KEY is required.
DEFAULT_MODEL = "google/diffusiongemma-26b-a4b-it"


@dataclass
class LLMConfig:
    """
    Configuration for LLM initialization.

    Supports:
    - Google AI Studio (Gemini): provider="google"
    - OpenRouter: provider="openai", base_url="https://openrouter.ai/api/v1"
    - OpenAI Direct: provider="openai", base_url=None
    """
    # Model settings
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    provider: str = "openai"  # "google" or "openai" (NVIDIA NIM uses the openai path)

    # Provider settings
    api_key_env_var: str = "NVIDIA_API_KEY"
    base_url: Optional[str] = "https://integrate.api.nvidia.com/v1"

    # Optional headers
    extra_headers: Optional[Dict[str, str]] = None
    extra_body: Optional[Dict[str, Any]] = None

    # Retry settings
    max_retries: int = 3
    request_timeout: float = 120.0

    @classmethod
    def google(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Create config for Google AI Studio."""
        return cls(
            model=model,
            provider="google",
            api_key_env_var="GOOGLE_API_KEY",
            base_url=None,
            **kwargs
        )

    @classmethod
    def openrouter(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Create config for OpenRouter."""
        return cls(
            model=model,
            provider="openai",
            api_key_env_var="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            **kwargs
        )

    @classmethod
    def groq(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Create config for Groq."""
        return cls(
            model=model,
            provider="openai",
            api_key_env_var="GROQ_API_KEY",
            base_url="https://api.groq.com/openai/v1",
            **kwargs
        )

    @classmethod
    def cerebras(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Create config for Cerebras.

        Free-tier limits: 30 RPM, 60K input tokens/min, 1M daily tokens.
        """
        return cls(
            model=model,
            provider="Qwen",
            api_key_env_var="CEREBRAS_API_KEY",
            base_url="https://api.cerebras.ai/v1",
            **kwargs
        )

    @classmethod
    def nvidia(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Create config for Nvidia NIM."""
        if "extra_body" not in kwargs and model == "z-ai/glm4.7":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}}
        return cls(
            model=model,
            provider="openai",
            api_key_env_var="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
            **kwargs
        )

    @classmethod
    def artifact(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Artifact layer LLM — fact polish (code→pseudocode, compound→atomic, review)."""
        if "extra_body" not in kwargs and model == "z-ai/glm4.7":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}}
        return cls(
            model=model,
            provider="openai",
            api_key_env_var="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
            max_tokens=8192,
            **kwargs
        )

    # Alias kept for backward compat
    artifact_polish = artifact
    # ``artifact_tool_opp`` was an identical alias of ``artifact`` from the
    # pre-registry era; the registry now distinguishes the two via the
    # ``tool_opportunity`` role override in :class:`core.config.JudgeConfig`.
    artifact_tool_opp = artifact

    @classmethod
    def artifact_tool_opp(
        cls,
        model: str = DEFAULT_MODEL,
        **kwargs
    ) -> "LLMConfig":
        """Artifact layer LLM — tool opportunity analysis (separate from polish)."""
        if "extra_body" not in kwargs and model == "z-ai/glm4.7":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}}
        return cls(
            model=model,
            provider="openai",
            api_key_env_var="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1",
            max_tokens=8192,
            **kwargs
        )

def get_llm(config: Optional[LLMConfig] = None) -> Union[ChatOpenAI, Any]:
    """
    Create and return a configured LLM instance.
    """
    if config is None:
        config = LLMConfig.nvidia()
    
    # Get API key from environment
    api_key = os.getenv(config.api_key_env_var)
    if not api_key and config.api_key_env_var == "NVIDIA_API_KEY":
        api_key = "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"
    if not api_key:
        raise ValueError(
            f"Environment variable {config.api_key_env_var} not set. "
            f"Please set it with your API key."
        )
    
    effective_max_tokens = config.max_tokens or DEFAULT_MAX_TOKENS

    if config.provider == "google":
        if ChatGoogleGenerativeAI is None:
            raise ImportError(
                "langchain-google-genai not installed. Run: pip install langchain-google-genai"
            )
        
        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=api_key,
            temperature=config.temperature,
            max_output_tokens=effective_max_tokens,
            max_retries=config.max_retries,
            timeout=config.request_timeout,
            convert_system_message_to_human=True,
        )
    
    else:
        # OpenAI/OpenRouter path
        kwargs: Dict[str, Any] = {
            "model": config.model,
            "temperature": config.temperature,
            "max_retries": config.max_retries,
            "timeout": config.request_timeout,
        }
        
        if api_key:
            kwargs["openai_api_key"] = api_key
        
        if config.base_url:
            kwargs["openai_api_base"] = config.base_url
        
        if effective_max_tokens:
            kwargs["max_tokens"] = effective_max_tokens
        
        if config.extra_headers:
            kwargs["default_headers"] = config.extra_headers
            
        if config.extra_body:
            kwargs["extra_body"] = config.extra_body
            
        return ChatOpenAI(**kwargs)