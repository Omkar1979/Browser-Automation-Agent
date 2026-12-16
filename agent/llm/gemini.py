"""Google Gemini LLM provider using the google-genai SDK."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable
from google import genai
from google.genai import types

from agent.llm.base import LLMProvider, LLMProviderError, LLMResponse, retry_with_backoff


def _to_gemini_tool(tools: list[dict[str, Any]]) -> types.Tool:
    declarations = [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parameters_json_schema=tool["parameters"],
        )
        for tool in tools
    ]
    return types.Tool(function_declarations=declarations)


def _to_gemini_contents(messages: list[dict[str, Any]]) -> tuple[str | None, list[types.Content]]:
    system_parts: list[str] = []
    contents: list[types.Content] = []

    for msg in messages:
        role = msg["role"]
        if role == "system":
            system_parts.append(str(msg.get("content", "")))
            continue

        if role == "assistant":
            parts: list[types.Part] = []
            text = (msg.get("content") or "").strip()
            if text:
                parts.append(types.Part.from_text(text=text))
            for tc in msg.get("tool_calls") or []:
                parts.append(
                    types.Part.from_function_call(
                        name=tc["name"],
                        args=dict(tc.get("args") or {}),
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif role == "tool":
            fn_name = str(msg.get("name") or "browser_tool")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=fn_name,
                            response={"result": str(msg.get("content", ""))},
                        )
                    ],
                )
            )
        else:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=str(msg.get("content", "")))],
                )
            )

    system_instruction = "\n\n".join(p for p in system_parts if p) or None
    return system_instruction, contents


class GeminiProvider(LLMProvider):
    """Calls Gemini models via google-genai async client with function calling."""

    name = "gemini"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(model=model)
        if client is None and not api_key:
            raise LLMProviderError("GEMINI_API_KEY is required when using GeminiProvider.")
        self._client = client or genai.Client(api_key=api_key)
        self._sleep_fn = sleep_fn

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        system_instruction, contents = _to_gemini_contents(messages)
        gemini_tool = _to_gemini_tool(tools)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[gemini_tool],
            temperature=0.1,
        )

        async def _call() -> Any:
            return await self._client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

        try:
            resp = await retry_with_backoff(_call, sleep_fn=self._sleep_fn)
        except Exception as exc:
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        candidates = getattr(resp, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in candidates[0].content.parts or []:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append(
                        {
                            "name": fc.name,
                            "args": dict(getattr(fc, "args", None) or {}),
                        }
                    )

        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text="\n".join(t for t in text_parts if t).strip(),
            tool_calls=tool_calls,
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
        )
