"""Anthropic Claude LLM provider using anthropic.AsyncAnthropic."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable
import anthropic

from agent.llm.base import LLMProvider, LLMProviderError, LLMResponse, retry_with_backoff


def _to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in tools
    ]


def _to_anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    for msg in messages:
        role = msg["role"]
        if role == "system":
            system_parts.append(str(msg.get("content", "")))
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: list[dict[str, Any]] = []
            text = (msg.get("content") or "").strip()
            if text:
                blocks.append({"type": "text", "text": text})
            for idx, tc in enumerate(msg["tool_calls"]):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"call_{len(out)}_{idx}",
                        "name": tc["name"],
                        "input": tc.get("args") or {},
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            tool_use_id = msg.get("tool_call_id")
            if tool_use_id:
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": str(msg.get("content", "")),
                            }
                        ],
                    }
                )
            else:
                out.append({"role": "user", "content": f"Tool result: {msg.get('content', '')}"})
        else:
            out.append({"role": "user" if role == "user" else "assistant", "content": str(msg.get("content", ""))})

    return "\n\n".join(system_parts), out


class AnthropicProvider(LLMProvider):
    """Calls Anthropic Messages API with tool calling and backoff."""

    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        api_key: str | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(model=model)
        if client is None and not api_key:
            raise LLMProviderError("ANTHROPIC_API_KEY is required when using AnthropicProvider.")
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key)
        self._sleep_fn = sleep_fn

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        system_prompt, anthropic_messages = _to_anthropic_messages(messages)
        anthropic_tools = _to_anthropic_tools(tools)

        async def _call() -> Any:
            return await self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=anthropic_messages,
                tools=anthropic_tools,
            )

        try:
            resp = await retry_with_backoff(_call, sleep_fn=self._sleep_fn)
        except Exception as exc:
            raise LLMProviderError(f"Anthropic request failed: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in getattr(resp, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": getattr(block, "id", ""),
                        "name": getattr(block, "name", ""),
                        "args": dict(getattr(block, "input", {}) or {}),
                    }
                )

        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text="\n".join(t for t in text_parts if t).strip(),
            tool_calls=tool_calls,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )
