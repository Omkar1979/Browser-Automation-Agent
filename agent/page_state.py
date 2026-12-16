"""Extract a compact, numbered representation of visible interactive page elements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from playwright.async_api import ElementHandle, Page


@dataclass
class ElementInfo:
    """Metadata describing a single visible interactive DOM element."""

    id: int
    tag: str
    text: str = ""
    role: str = ""
    input_type: str = ""
    href: str = ""
    placeholder: str = ""
    aria_label: str = ""
    name: str = ""
    value: str = ""

    def format_line(self) -> str:
        """Render a compact single-line summary for the LLM prompt."""
        attrs: list[str] = []
        if self.input_type:
            attrs.append(f'type="{self.input_type}"')
        if self.role:
            attrs.append(f'role="{self.role}"')
        if self.name:
            attrs.append(f'name="{self.name}"')
        if self.placeholder:
            attrs.append(f'placeholder="{self.placeholder}"')
        if self.aria_label:
            attrs.append(f'aria-label="{self.aria_label}"')
        if self.href:
            attrs.append(f'href="{self.href}"')
        if self.value and self.input_type != "password":
            attrs.append(f'value="{self.value}"')

        attr_str = (" " + " ".join(attrs)) if attrs else ""
        text_part = f' "{self.text}"' if self.text else ""
        return f"[{self.id}] <{self.tag}{attr_str}>{text_part}"


@dataclass
class PageState:
    """Observed state of the current browser page."""

    url: str
    title: str
    elements: list[ElementInfo] = field(default_factory=list)
    element_handles: dict[int, ElementHandle] = field(default_factory=dict)
    text_excerpt: str = ""

    def format_for_llm(self, include_text_excerpt: bool = True) -> str:
        """Format URL, title, numbered elements, and optional visible text excerpt."""
        lines = [f"URL: {self.url}", f"Title: {self.title}", "Interactive Elements:"]
        if not self.elements:
            lines.append("(none visible in viewport)")
        else:
            for el in self.elements:
                lines.append(el.format_line())

        if include_text_excerpt and self.text_excerpt:
            lines.append("")
            lines.append("Visible Text Excerpt:")
            lines.append(self.text_excerpt)
        return "\n".join(lines)


_COLLECT_VISIBLE_ELEMENTS_JS = """
(maxElements) => {
    const selector = 'a, button, input, textarea, select, [role="button"], [onclick]';
    const candidates = Array.from(document.querySelectorAll(selector));
    const vw = window.innerWidth || document.documentElement.clientWidth;
    const vh = window.innerHeight || document.documentElement.clientHeight;
    const visible = [];
    const seen = new Set();

    for (const el of candidates) {
        if (seen.has(el)) continue;
        seen.add(el);

        if (el.tagName.toLowerCase() === 'input' && (el.type || '').toLowerCase() === 'hidden') {
            continue;
        }
        if (el.disabled || el.getAttribute('aria-hidden') === 'true') {
            continue;
        }

        const style = window.getComputedStyle(el);
        if (
            style.display === 'none' ||
            style.visibility === 'hidden' ||
            style.visibility === 'collapse' ||
            parseFloat(style.opacity) === 0
        ) {
            continue;
        }

        // offsetParent is null when an element or any ancestor has display:none (except fixed/body)
        if (el.offsetParent === null && style.position !== 'fixed' && el.tagName.toLowerCase() !== 'body') {
            continue;
        }

        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) {
            continue;
        }

        // Must intersect the current viewport to avoid listing off-screen elements
        const inViewport = (
            rect.bottom > 0 &&
            rect.right > 0 &&
            rect.top < vh &&
            rect.left < vw
        );
        if (!inViewport) {
            continue;
        }

        visible.push(el);
        if (visible.length >= maxElements) {
            break;
        }
    }
    return visible;
}
"""

_EXTRACT_METADATA_JS = """
(elements) => {
    const clean = (s, maxLen = 100) => {
        if (!s) return '';
        return String(s).replace(/\\s+/g, ' ').trim().slice(0, maxLen);
    };

    return elements.map((el) => {
        const tag = el.tagName.toLowerCase();
        const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
        let rawText = '';
        if (tag === 'input') {
            rawText = (inputType === 'submit' || inputType === 'button' || inputType === 'reset')
                ? (el.value || '')
                : '';
        } else if (tag === 'select') {
            const selected = el.options && el.selectedIndex >= 0 ? el.options[el.selectedIndex] : null;
            rawText = selected ? selected.text : '';
        } else {
            rawText = el.innerText || el.textContent || '';
        }

        let value = '';
        if (tag === 'input' || tag === 'textarea') {
            value = inputType === 'password' ? '' : clean(el.value || '', 60);
        }

        return {
            tag,
            text: clean(rawText, 100),
            role: clean(el.getAttribute('role') || '', 40),
            input_type: clean(inputType, 30),
            href: clean(el.getAttribute('href') || '', 120),
            placeholder: clean(el.getAttribute('placeholder') || '', 80),
            aria_label: clean(el.getAttribute('aria-label') || '', 80),
            name: clean(el.getAttribute('name') || '', 60),
            value,
        };
    });
}
"""


async def get_page_state(
    page: Page,
    max_elements: int = 80,
    max_text_chars: int = 1500,
) -> PageState:
    """Inspect the active Playwright page and return visible interactive elements + text excerpt."""
    url = page.url
    title = await page.title()

    # Keep a live JS array handle so element IDs map 1:1 to real ElementHandles without mutating the DOM.
    array_handle = await page.evaluate_handle(_COLLECT_VISIBLE_ELEMENTS_JS, max_elements)
    elements: list[ElementInfo] = []
    element_handles: dict[int, ElementHandle] = {}

    try:
        meta_list: list[dict[str, Any]] = await array_handle.evaluate(_EXTRACT_METADATA_JS)
        props = await array_handle.get_properties()

        for idx, meta in enumerate(meta_list):
            prop_handle = props.get(str(idx))
            elem_handle = prop_handle.as_element() if prop_handle is not None else None
            if elem_handle is None:
                continue

            elem_id = len(elements) + 1
            elements.append(
                ElementInfo(
                    id=elem_id,
                    tag=meta["tag"],
                    text=meta["text"],
                    role=meta["role"],
                    input_type=meta["input_type"],
                    href=meta["href"],
                    placeholder=meta["placeholder"],
                    aria_label=meta["aria_label"],
                    name=meta["name"],
                    value=meta["value"],
                )
            )
            element_handles[elem_id] = elem_handle
    finally:
        await array_handle.dispose()

    text_excerpt: str = await page.evaluate(
        """(limit) => {
            if (!document.body) return '';
            return (document.body.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, limit);
        }""",
        max_text_chars,
    )

    return PageState(
        url=url,
        title=title,
        elements=elements,
        element_handles=element_handles,
        text_excerpt=text_excerpt,
    )
