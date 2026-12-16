"""Phase 1 tests for BrowserManager and get_page_state on a local HTML fixture."""

from __future__ import annotations

import pathlib
import pytest

from agent.browser import BrowserManager


HTML_FIXTURE = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Test Fixture Page</title></head>
<body>
  <h1>Welcome to Test Fixture</h1>
  <p>This is a visible paragraph used for testing text excerpts.</p>

  <form action="#submitted">
    <input id="search-box" type="text" name="q" placeholder="Search items" aria-label="Search input">
    <input type="hidden" name="secret_token" value="xyz">
    <button id="submit-btn" type="submit">Search Now</button>
  </form>

  <a id="visible-link" href="/about">About Us</a>
  <div role="button" onclick="document.getElementById('status').textContent='Clicked!'">Custom Action</div>
  <div id="status">Idle</div>

  <!-- Hidden elements that MUST be filtered out -->
  <button id="hidden-display" style="display: none;">Hidden Display</button>
  <button id="hidden-visibility" style="visibility: hidden;">Hidden Visibility</button>
  <button id="hidden-opacity" style="opacity: 0;">Hidden Opacity</button>

  <!-- Off-screen element far below viewport -->
  <div style="margin-top: 2500px;">
    <button id="offscreen-btn">Offscreen Button</button>
  </div>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_get_page_state_filters_hidden_and_offscreen_and_clicks(tmp_path: pathlib.Path) -> None:
    html_file = tmp_path / "fixture.html"
    html_file.write_text(HTML_FIXTURE, encoding="utf-8")

    browser = BrowserManager(headless=True)
    await browser.start()
    try:
        await browser.goto(html_file.as_uri())
        state = await browser.observe()

        assert state.title == "Test Fixture Page"
        assert "Welcome to Test Fixture" in state.text_excerpt

        texts = [el.text for el in state.elements]
        placeholders = [el.placeholder for el in state.elements]
        names = [el.name for el in state.elements]

        # Visible interactive elements are present
        assert "Search Now" in texts
        assert "About Us" in texts
        assert "Custom Action" in texts
        assert "Search items" in placeholders

        # Hidden and off-screen elements are excluded
        assert "secret_token" not in names
        assert "Hidden Display" not in texts
        assert "Hidden Visibility" not in texts
        assert "Hidden Opacity" not in texts
        assert "Offscreen Button" not in texts

        # Verify element IDs map to real handles and interactions work
        search_el = next(el for el in state.elements if el.placeholder == "Search items")
        await browser.type_text(search_el.id, "laptop", press_enter=False)
        assert await browser.extract(search_el.id) == "laptop"

        custom_btn = next(el for el in state.elements if el.text == "Custom Action")
        await browser.click(custom_btn.id)
        status_text = await browser.page.locator("#status").inner_text()
        assert status_text == "Clicked!"

        # Scroll down and verify offscreen button becomes visible
        await browser.scroll("down")
        await browser.page.evaluate("window.scrollTo(0, 2400)")
        scrolled_state = await browser.observe()
        scrolled_texts = [el.text for el in scrolled_state.elements]
        assert "Offscreen Button" in scrolled_texts
    finally:
        await browser.close()
