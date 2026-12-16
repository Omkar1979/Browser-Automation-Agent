"""Provider-agnostic LLM interface, response model, and rate-limit retry helper."""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")


@dataclass
class LLMResponse:
    """Normalized LLM output across all providers."""

    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProviderError(Exception):
    """Raised when an LLM provider fails after retries or is misconfigured."""


def is_retryable_error(exc: Exception) -> bool:
    """Detect rate-limit (429) and transient server/network errors."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in {429, 500, 502, 503, 504}:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in {429, 500, 502, 503, 504}:
        return True

    msg = str(exc).lower()
    keywords = ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests", "temporarily unavailable", "timeout")
    return any(k in msg for k in keywords)


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 4,
    base_delay: float = 1.5,
    max_delay: float = 30.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute an async LLM call with exponential backoff and jitter on rate limits."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable_error(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            # Add small jitter (0..25%) so concurrent workers do not retry in lockstep.
            jitter = delay * random.uniform(0.0, 0.25)
            await sleep_fn(delay + jitter)
            attempt += 1


class LLMProvider(ABC):
    """Abstract interface that every swappable LLM backend must implement."""

    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send conversation messages and tool schemas, returning normalized LLMResponse."""
