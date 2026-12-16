"""Phase 4 tests for history trimming, error feedback, loop detection, and full agent loop."""

from __future__ import annotations

import functools
import http.server
import pathlib
import threading
from contextlib import contextmanager
from typing import Any, Iterator
import pytest

from agent.browser import BrowserManager
from agent.llm.base import LLMProvider, LLMResponse
from agent.loop import StepEvent, run_agent
from agent.memory import trim_history


FIXTURE_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Mini Wiki</title></head>
<body>
  <input id="q" type="text" placeholder="Search">
  <button id="go" onclick="document.getElementById('answer').textContent = 'Pune is a major city in Maharashtra.'">Search</button>
  <p id="answer">Waiting...</p>
</body>
</html>
"""


@contextmanager
def _serve_dir(directory: pathlib.Path) -> Iterator[str]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_trim_history_keeps_only_latest_two_observations() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "FULL OBS 1", "_is_observation": True, "_obs_summary": "SUM 1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "FULL OBS 2", "_is_observation": True, "_obs_summary": "SUM 2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "FULL OBS 3", "_is_observation": True, "_obs_summary": "SUM 3"},
    ]
    trimmed = trim_history(msgs, keep_full_states=2)
    assert trimmed[1]["content"] == "SUM 1"
    assert trimmed[3]["content"] == "FULL OBS 2"
    assert trimmed[5]["content"] == "FULL OBS 3"
    assert all(not k.startswith("_") for m in trimmed for k in m)


@pytest.mark.asyncio
async def test_agent_loop_completes_task_and_recovers_from_error(tmp_path: pathlib.Path) -> None:
    (tmp_path / "mini.html").write_text(FIXTURE_HTML, encoding="utf-8")

    with _serve_dir(tmp_path) as base_url:
        target_url = f"{base_url}/mini.html"

        class ScriptedProvider(LLMProvider):
            def __init__(self) -> None:
                super().__init__(model="scripted")
                self.turn = 0

            async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
                self.turn += 1
                if self.turn == 1:
                    return LLMResponse(
                        text="Opening local page.",
                        tool_calls=[{"name": "goto", "args": {"url": target_url}}],
                    )
                if self.turn == 2:
                    return LLMResponse(
                        text="Trying invalid element.",
                        tool_calls=[{"name": "click", "args": {"element_id": 999}}],
                    )
                if self.turn == 3:
                    assert any("ERROR:" in str(m.get("content", "")) for m in messages)
                    return LLMResponse(
                        text="Clicking real Search button [2].",
                        tool_calls=[{"name": "click", "args": {"element_id": 2}}],
                    )
                return LLMResponse(
                    text="Found answer in page text.",
                    tool_calls=[
                        {
                            "name": "done",
                            "args": {"summary": "Pune is a major city in Maharashtra.", "success": True},
                        }
                    ],
                )

        events: list[StepEvent] = []
        browser = BrowserManager(headless=True)
        await browser.start()
        try:
            result = await run_agent(
                "Find info about Pune",
                ScriptedProvider(),
                browser,
                max_steps=8,
                on_step=events.append,
            )
        finally:
            await browser.close()

    assert result.success is True
    assert "Maharashtra" in result.summary
    assert len(events) == 4
    assert events[1].is_error is True


@pytest.mark.asyncio
async def test_agent_loop_detects_and_aborts_repeated_actions(tmp_path: pathlib.Path) -> None:
    (tmp_path / "loop.html").write_text(FIXTURE_HTML, encoding="utf-8")

    with _serve_dir(tmp_path) as base_url:
        class LoopingProvider(LLMProvider):
            def __init__(self) -> None:
                super().__init__(model="looper")
                self.seen_loop_warning = False

            async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
                if any("LOOP WARNING" in str(m.get("content", "")) for m in messages):
                    self.seen_loop_warning = True
                return LLMResponse(
                    text="Scrolling down again.",
                    tool_calls=[{"name": "scroll", "args": {"direction": "down"}}],
                )

        provider = LoopingProvider()
        browser = BrowserManager(headless=True)
        await browser.start()
        try:
            await browser.goto(f"{base_url}/loop.html")
            result = await run_agent("Infinite scroll", provider, browser, max_steps=10)
        finally:
            await browser.close()

    assert result.success is False
    assert result.aborted_reason == "loop_detected"
    assert provider.seen_loop_warning is True
    assert len(result.steps) == 4
