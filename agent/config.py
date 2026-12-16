"""Configuration loader using environment variables (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


@dataclass
class Settings:
    """Runtime settings for the browser automation agent."""

    llm_provider: str
    llm_model: str
    ollama_base_url: str
    gemini_api_key: str | None
    anthropic_api_key: str | None
    max_steps: int
    headless: bool
    db_path: str
    action_timeout_ms: int


_DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-3-5-haiku-latest",
}


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(env_path: str | Path | None = None) -> Settings:
    """Load settings from .env and process environment."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    default_model = _DEFAULT_MODELS.get(provider, "qwen2.5:7b")
    model = os.getenv("LLM_MODEL", "").strip() or default_model

    return Settings(
        llm_provider=provider,
        llm_model=model,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        max_steps=int(os.getenv("MAX_STEPS", "15")),
        headless=_parse_bool(os.getenv("HEADLESS"), default=True),
        db_path=os.getenv("DB_PATH", "browser_agent.db").strip(),
        action_timeout_ms=int(os.getenv("ACTION_TIMEOUT_MS", "10000")),
    )
