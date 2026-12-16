"""LLM provider factory and exports."""

from __future__ import annotations

from agent.config import Settings
from agent.llm.anthropic import AnthropicProvider
from agent.llm.base import LLMProvider, LLMProviderError, LLMResponse
from agent.llm.gemini import GeminiProvider
from agent.llm.ollama import OllamaProvider

__all__ = [
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "OllamaProvider",
    "GeminiProvider",
    "AnthropicProvider",
    "create_provider",
]


def create_provider(
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Instantiate the configured LLMProvider from Settings."""
    provider_name = (provider_override or settings.llm_provider).strip().lower()

    default_models = {
        "ollama": "qwen2.5:7b",
        "gemini": "gemini-3.5-flash-lite",
        "anthropic": "claude-3-5-haiku-latest",
    }
    if model_override:
        model = model_override.strip()
    elif provider_override and provider_override.strip().lower() != settings.llm_provider:
        model = default_models.get(provider_name, settings.llm_model)
    else:
        model = settings.llm_model

    if provider_name == "ollama":
        return OllamaProvider(model=model, base_url=settings.ollama_base_url)
    if provider_name == "gemini":
        return GeminiProvider(model=model, api_key=settings.gemini_api_key)
    if provider_name == "anthropic":
        return AnthropicProvider(model=model, api_key=settings.anthropic_api_key)

    raise LLMProviderError(
        f"Unsupported LLM_PROVIDER {provider_name!r}. Choose 'ollama', 'gemini', or 'anthropic'."
    )
