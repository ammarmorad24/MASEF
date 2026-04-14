"""
LLM Configuration
=================
Centralized LLM configuration with OpenRouter support.

This module provides a clean interface for LLM initialization
that can be shared across all MAS examples.
"""

import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

from langchain_openai import ChatOpenAI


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


DEFAULT_MAX_TOKENS = _parse_int_env("LLM_MAX_TOKENS", 2000)


@dataclass
class LLMConfig:
    """
    Configuration for LLM initialization.
    
    Supports multiple providers through base_url configuration:
    - OpenRouter: base_url="https://openrouter.ai/api/v1"
    - OpenAI Direct: base_url=None (default)
    - Azure OpenAI: base_url="https://your-resource.openai.azure.com"
    - Local (Ollama): base_url="http://localhost:11434/v1"
    """
    # Model settings
    model: str = "nvidia/nemotron-3-nano-30b-a3b"
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    
    # Provider settings
    api_key_env_var: str = "OPENROUTER_API_KEY"
    base_url: str = "https://openrouter.ai/api/v1"
    
    # Optional headers (useful for OpenRouter)
    extra_headers: Optional[Dict[str, str]] = None
    
    # Retry settings
    max_retries: int = 3
    request_timeout: float = 60.0
    
    @classmethod
    def openrouter(
        cls,
        model: str = "nvidia/nemotron-3-nano-30b-a3b",
        **kwargs
    ) -> "LLMConfig":
        """Create config for OpenRouter."""
        return cls(
            model=model,
            api_key_env_var="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            **kwargs
        )

def get_llm(config: Optional[LLMConfig] = None) -> ChatOpenAI:
    """
    Create and return a configured LLM instance.
    
    Args:
        config: LLMConfig instance. If None, uses OpenRouter defaults.
        
    Returns:
        Configured ChatOpenAI instance
        
    Raises:
        ValueError: If required API key is not set
        
    Example:
        # Default OpenRouter
        llm = get_llm()
        
        # Custom config
        llm = get_llm(LLMConfig.openai(model="gpt-4-turbo"))
        
        # Explicit config
        llm = get_llm(LLMConfig(
            model="anthropic/claude-3-haiku",
            temperature=0.7,
        ))
    """
    if config is None:
        config = LLMConfig.openrouter()
    
    # Get API key from environment
    api_key = None
    if config.api_key_env_var:
        api_key = os.getenv(config.api_key_env_var)
        if not api_key:
            raise ValueError(
                f"Environment variable {config.api_key_env_var} not set. "
                f"Please set it with your API key."
            )
    
    # Build kwargs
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
    
    effective_max_tokens = config.max_tokens
    if effective_max_tokens is None:
        effective_max_tokens = DEFAULT_MAX_TOKENS

    if effective_max_tokens:
        kwargs["max_tokens"] = effective_max_tokens
    
    if config.extra_headers:
        kwargs["default_headers"] = config.extra_headers
    
    return ChatOpenAI(**kwargs)
