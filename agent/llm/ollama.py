"""Ollama LLM provider using local HTTP /api/chat with tool calling."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable
import asyncio
import httpx

from agent.llm.base import LLMProvider, LLMProviderError, LLMResponse, retry_with_backoff


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": msg.get("content", "") or "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": tc["name"],
                                "arguments": tc.get("args", {}),
                            }
                        }
                        for tc in msg["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "content": str(msg.get("content", "")),
                }
            )
        else:
            converted.append({"role": role, "content": str(msg.get("content", ""))})
    return converted


def _to_ollama_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in tools
    ]


def _parse_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _fallback_parse_json_tool(text: str) -> list[dict[str, Any]]:
    """Fallback for smaller local models that emit a single JSON tool object in plain text."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return []
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return []
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        args = obj.get("arguments") or obj.get("args") or {}
        if isinstance(args, dict):
            return [{"name": obj["name"], "args": args}]
    return []


class OllamaProvider(LLMProvider):
    """Calls a local Ollama server via /api/chat."""

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(model=model)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._external_client = client
        self._sleep_fn = sleep_fn

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": _to_ollama_messages(messages),
            "tools": _to_ollama_tools(tools),
            "stream": False,
        }

        async def _call() -> dict[str, Any]:
            if self._external_client is not None:
                resp = await self._external_client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                return resp.json()
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                return resp.json()

        try:
            data = await retry_with_backoff(_call, sleep_fn=self._sleep_fn)
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Ollama request failed ({self.base_url}): {exc}") from exc

        message = data.get("message") or {}
        text = (message.get("content") or "").strip()
        raw_calls = message.get("tool_calls") or []

        tool_calls: list[dict[str, Any]] = []
        for tc in raw_calls:
            fn = tc.get("function") or {}
            fn_name = fn.get("name")
            if fn_name:
                tool_calls.append({"name": fn_name, "args": _parse_args(fn.get("arguments"))})

        if not tool_calls and text:
            tool_calls = _fallback_parse_json_tool(text)

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
        )
