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
    model: str = "openai/gpt-oss-20b"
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
        model: str = "openai/gpt-oss-20b",
        **kwargs
    ) -> "LLMConfig":
        """Create config for OpenRouter."""
        return cls(
            model=model,
            api_key_env_var="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            extra_headers={
                "HTTP-Referer": "https://github.com/mas-eval-framework",
                "X-Title": "MAS Eval Framework"
            },
            **kwargs
        )
    
    @classmethod
    def openai(
        cls,
        model: str = "gpt-4o-mini", 
        **kwargs
    ) -> "LLMConfig":
        """Create config for direct OpenAI API."""
        return cls(
            model=model,
            api_key_env_var="OPENAI_API_KEY",
            base_url=None,  # Use default
            **kwargs
        )
    
    @classmethod
    def local_ollama(
        cls,
        model: str = "llama3.2",
        **kwargs
    ) -> "LLMConfig":
        """Create config for local Ollama."""
        return cls(
            model=model,
            api_key_env_var=None,  # No API key needed
            base_url="http://localhost:11434/v1",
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
    
    if config.max_tokens:
        kwargs["max_tokens"] = config.max_tokens
    
    if config.extra_headers:
        kwargs["default_headers"] = config.extra_headers
    
    return ChatOpenAI(**kwargs)
