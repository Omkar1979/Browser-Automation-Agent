"""Phase 3 tests for OllamaProvider, GeminiProvider, AnthropicProvider, and rate-limit retry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
import httpx
import pytest

from agent.config import Settings
from agent.llm import AnthropicProvider, GeminiProvider, LLMProviderError, LLMResponse, OllamaProvider, create_provider
from agent.tools import TOOL_SCHEMAS


async def _noop_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
async def test_ollama_provider_parses_tool_call_and_retries_429() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limited"}, request=request)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Navigating to Wikipedia.",
                    "tool_calls": [
                        {"function": {"name": "goto", "arguments": {"url": "https://wikipedia.org"}}}
                    ],
                },
                "prompt_eval_count": 120,
                "eval_count": 25,
            },
            request=request,
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(model="qwen2.5:7b", client=client, sleep_fn=_noop_sleep)
        resp = await provider.chat(
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            tools=TOOL_SCHEMAS,
        )

    assert attempts == 2
    assert isinstance(resp, LLMResponse)
    assert resp.text == "Navigating to Wikipedia."
    assert resp.tool_calls == [{"name": "goto", "args": {"url": "https://wikipedia.org"}}]
    assert resp.input_tokens == 120
    assert resp.output_tokens == 25


@pytest.mark.asyncio
async def test_gemini_provider_normalizes_function_call_and_retries() -> None:
    attempts = 0

    class FakeModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            part_text = SimpleNamespace(text="Clicking search button.", function_call=None)
            part_fc = SimpleNamespace(
                text=None,
                function_call=SimpleNamespace(name="click", args={"element_id": 4}),
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part_text, part_fc]))],
                usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=18),
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(model="gemini-2.5-flash", client=fake_client, sleep_fn=_noop_sleep)
    resp = await provider.chat(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "click search"},
            {"role": "assistant", "content": "thinking", "tool_calls": [{"name": "goto", "args": {"url": "https://example.com"}}]},
            {"role": "tool", "name": "goto", "content": "Navigated"},
        ],
        tools=TOOL_SCHEMAS,
    )

    assert attempts == 2
    assert resp.text == "Clicking search button."
    assert resp.tool_calls == [{"name": "click", "args": {"element_id": 4}}]
    assert resp.input_tokens == 90
    assert resp.output_tokens == 18


@pytest.mark.asyncio
async def test_anthropic_provider_normalizes_tool_use() -> None:
    class FakeMessages:
        async def create(self, **kwargs: Any) -> Any:
            assert kwargs["system"] == "sys"
            return SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text="Typing query."),
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_1",
                        name="type",
                        input={"element_id": 2, "text": "Pune", "press_enter": True},
                    ),
                ],
                usage=SimpleNamespace(input_tokens=110, output_tokens=30),
            )

    fake_client = SimpleNamespace(messages=FakeMessages())
    provider = AnthropicProvider(model="claude-3-5-haiku-latest", client=fake_client, sleep_fn=_noop_sleep)
    resp = await provider.chat(
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "search Pune"}],
        tools=TOOL_SCHEMAS,
    )

    assert resp.text == "Typing query."
    assert resp.tool_calls == [
        {"id": "toolu_1", "name": "type", "args": {"element_id": 2, "text": "Pune", "press_enter": True}}
    ]
    assert resp.input_tokens == 110
    assert resp.output_tokens == 30


def test_create_provider_factory_and_missing_keys() -> None:
    settings = Settings(
        llm_provider="ollama",
        llm_model="qwen2.5:7b",
        ollama_base_url="http://localhost:11434",
        gemini_api_key=None,
        anthropic_api_key=None,
        max_steps=15,
        headless=True,
        db_path="browser_agent.db",
        action_timeout_ms=10000,
    )
    assert isinstance(create_provider(settings), OllamaProvider)
    with pytest.raises(LLMProviderError):
        create_provider(settings, provider_override="gemini")
    with pytest.raises(LLMProviderError):
        create_provider(settings, provider_override="anthropic")
    with pytest.raises(LLMProviderError):
        create_provider(settings, provider_override="unknown")
