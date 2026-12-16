"""Phase 2 tests for tool schemas and execute() dispatcher."""

from __future__ import annotations

import pathlib
import pytest

from agent.browser import BrowserManager
from agent.tools import TOOL_SCHEMAS, ActionCall, execute


FIXTURE_HTML = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Tools Test</title></head>
<body>
  <input id="query" type="text" placeholder="Type query">
  <button id="go-btn" onclick="document.getElementById('result').textContent = 'Query=' + document.getElementById('query').value">Run</button>
  <a id="result" href="#done">Initial</a>
</body>
</html>
"""


def test_tool_schemas_are_complete() -> None:
    names = [s["name"] for s in TOOL_SCHEMAS]
    assert names == ["goto", "click", "type", "scroll", "extract", "wait", "go_back", "done"]
    for schema in TOOL_SCHEMAS:
        assert "description" in schema
        assert schema["parameters"]["type"] == "object"


@pytest.mark.asyncio
async def test_execute_tools_end_to_end_and_errors(tmp_path: pathlib.Path) -> None:
    html_file = tmp_path / "tools.html"
    html_file.write_text(FIXTURE_HTML, encoding="utf-8")

    browser = BrowserManager(headless=True)
    await browser.start()
    try:
        res_goto = await execute(browser, {"name": "goto", "args": {"url": html_file.as_uri()}})
        assert "Navigated to" in res_goto

        state = await browser.observe()
        input_el = next(el for el in state.elements if el.tag == "input")
        btn_el = next(el for el in state.elements if el.tag == "button")
        link_el = next(el for el in state.elements if el.tag == "a")

        res_type = await execute(
            browser,
            ActionCall(name="type", args={"element_id": input_el.id, "text": "pune", "press_enter": False}),
        )
        assert "Typed 'pune'" in res_type

        res_click = await execute(browser, {"name": "click", "args": {"element_id": btn_el.id}})
        assert "Clicked" in res_click

        res_extract = await execute(browser, {"name": "extract", "args": {"element_id": link_el.id}})
        assert "Query=pune" in res_extract

        res_scroll = await execute(browser, {"name": "scroll", "args": {"direction": "down"}})
        assert "Scrolled down" in res_scroll

        res_wait = await execute(browser, {"name": "wait", "args": {"seconds": 0.1}})
        assert "Waited 0.1 seconds" in res_wait

        res_back = await execute(browser, {"name": "go_back", "args": {}})
        assert "previous history" in res_back or "Navigated back" in res_back

        res_done = await execute(browser, {"name": "done", "args": {"summary": "All good", "success": True}})
        assert "DONE [SUCCESS]: All good" == res_done

        # Error cases must return clear ERROR strings instead of crashing
        err_missing = await execute(browser, {"name": "click", "args": {"element_id": 9999}})
        assert err_missing.startswith("ERROR:")

        err_unknown = await execute(browser, {"name": "fly", "args": {}})
        assert err_unknown.startswith("ERROR: Unknown tool")

        err_bad_arg = await execute(browser, {"name": "scroll", "args": {"direction": "sideways"}})
        assert err_bad_arg.startswith("ERROR:")
    finally:
        await browser.close()
