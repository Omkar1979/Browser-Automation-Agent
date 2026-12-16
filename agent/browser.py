"""Async Playwright browser wrapper for navigation, interaction, and screenshots."""

from __future__ import annotations

import asyncio
import base64
from playwright.async_api import (
    Browser,
    BrowserContext,
    ElementHandle,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from agent.page_state import ElementInfo, PageState, get_page_state


class BrowserError(Exception):
    """Raised when a browser action cannot be completed cleanly."""


class BrowserManager:
    """Manages a single Playwright browser session and element ID mappings."""

    def __init__(self, headless: bool = True, action_timeout_ms: int = 10000) -> None:
        self.headless = headless
        self.action_timeout_ms = action_timeout_ms
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self.element_handles: dict[int, ElementHandle] = {}
        self.element_info: dict[int, ElementInfo] = {}

    @property
    def page(self) -> Page:
        if self._page is None:
            raise BrowserError("Browser is not started. Call start() first.")
        return self._page

    async def start(self) -> None:
        """Launch Chromium and open a clean page."""
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self.headless)
        self._context = await self._browser.new_context(viewport={"width": 1280, "height": 800})
        self._page = await self._context.new_page()
        self._page.set_default_timeout(self.action_timeout_ms)

    async def close(self) -> None:
        """Close browser resources safely."""
        await self._clear_handles()
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        self._page = None

    async def _clear_handles(self) -> None:
        for handle in self.element_handles.values():
            try:
                await handle.dispose()
            except Exception:
                pass
        self.element_handles.clear()
        self.element_info.clear()

    async def observe(self, max_elements: int = 80, max_text_chars: int = 1500) -> PageState:
        """Capture current page state and refresh the id -> ElementHandle map."""
        await self._clear_handles()
        state = await get_page_state(
            self.page,
            max_elements=max_elements,
            max_text_chars=max_text_chars,
        )
        self.element_handles = state.element_handles
        self.element_info = {el.id: el for el in state.elements}
        return state

    def _get_handle(self, element_id: int) -> ElementHandle:
        handle = self.element_handles.get(element_id)
        if handle is None:
            raise BrowserError(
                f"Element [{element_id}] not found in the current page state. "
                "Observe the latest element IDs before acting."
            )
        return handle

    async def _settle(self, timeout_ms: int = 2500) -> None:
        """Wait briefly for navigation or dynamic DOM updates without failing on SPAs."""
        try:
            await self.page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
        except PlaywrightTimeoutError:
            pass
        await asyncio.sleep(0.25)

    async def goto(self, url: str) -> str:
        """Navigate to a URL and wait for DOM content to load."""
        await self.page.goto(url, wait_until="domcontentloaded", timeout=self.action_timeout_ms)
        await self._settle(timeout_ms=2000)
        title = await self.page.title()
        return f"Navigated to {self.page.url} (title: {title!r})"

    async def click(self, element_id: int) -> str:
        """Click the element mapped to element_id."""
        handle = self._get_handle(element_id)
        info = self.element_info.get(element_id)
        label = info.format_line() if info else f"[{element_id}]"
        try:
            await handle.scroll_into_view_if_needed()
            await handle.click(timeout=self.action_timeout_ms)
            await self._settle()
        except Exception as exc:
            raise BrowserError(f"Failed to click {label}: {exc}") from exc
        return f"Clicked {label}; current URL is {self.page.url}"

    async def type_text(self, element_id: int, text: str, press_enter: bool = False) -> str:
        """Focus and fill text into element_id, optionally pressing Enter."""
        handle = self._get_handle(element_id)
        info = self.element_info.get(element_id)
        label = info.format_line() if info else f"[{element_id}]"
        try:
            await handle.scroll_into_view_if_needed()
            await handle.click(timeout=self.action_timeout_ms)
            await handle.fill(text)
            if press_enter:
                await handle.press("Enter")
                await self._settle()
        except Exception as exc:
            raise BrowserError(f"Failed to type into {label}: {exc}") from exc
        suffix = " and pressed Enter" if press_enter else ""
        return f"Typed {text!r} into {label}{suffix}; current URL is {self.page.url}"

    async def scroll(self, direction: str) -> str:
        """Scroll the viewport up or down."""
        norm = direction.strip().lower()
        if norm not in {"up", "down"}:
            raise BrowserError(f"Invalid scroll direction {direction!r}; expected 'up' or 'down'.")
        delta = 560 if norm == "down" else -560
        pos = await self.page.evaluate(
            """(dy) => {
                window.scrollBy({ top: dy, behavior: 'instant' });
                return { y: Math.round(window.scrollY), max: Math.max(0, document.documentElement.scrollHeight - window.innerHeight) };
            }""",
            delta,
        )
        await asyncio.sleep(0.15)
        return f"Scrolled {norm} (scrollY={pos['y']} / {pos['max']})"

    async def extract(self, element_id: int) -> str:
        """Return the full visible text or value of element_id."""
        handle = self._get_handle(element_id)
        try:
            content: str = await handle.evaluate(
                """(el) => {
                    const tag = el.tagName.toLowerCase();
                    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
                        return el.value || '';
                    }
                    return (el.innerText || el.textContent || '').trim();
                }"""
            )
        except Exception as exc:
            raise BrowserError(f"Failed to extract text from [{element_id}]: {exc}") from exc
        return content or "(empty)"

    async def wait(self, seconds: float) -> str:
        """Pause execution for a bounded number of seconds."""
        clamped = min(max(float(seconds), 0.1), 15.0)
        await asyncio.sleep(clamped)
        return f"Waited {clamped:.1f} seconds."

    async def go_back(self) -> str:
        """Navigate back in browser history."""
        response = await self.page.go_back(wait_until="domcontentloaded", timeout=self.action_timeout_ms)
        await self._settle()
        if response is None:
            return f"No previous history entry; still at {self.page.url}"
        return f"Navigated back to {self.page.url}"

    async def screenshot_base64(self) -> str:
        """Capture current viewport as a base64-encoded PNG."""
        raw = await self.page.screenshot(type="png")
        return base64.b64encode(raw).decode("ascii")
