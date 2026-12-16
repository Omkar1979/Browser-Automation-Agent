"""Tool JSON schemas and execution dispatcher for the browser automation agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.browser import BrowserError, BrowserManager


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "goto",
        "description": "Navigate the browser to an http:// or https:// URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL to visit (must start with http:// or https://).",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "click",
        "description": "Click a visible interactive element by its numeric ID from the current page state.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "integer",
                    "description": "Numeric element ID shown in brackets like [12].",
                }
            },
            "required": ["element_id"],
        },
    },
    {
        "name": "type",
        "description": "Type text into an input or textarea element by its numeric ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "integer",
                    "description": "Numeric element ID of the input/textarea.",
                },
                "text": {
                    "type": "string",
                    "description": "Text to type into the field.",
                },
                "press_enter": {
                    "type": "boolean",
                    "description": "Whether to press Enter after typing (useful for search boxes).",
                },
            },
            "required": ["element_id", "text"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll the current viewport up or down to reveal more content.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["up", "down"],
                    "description": "Scroll direction: 'up' or 'down'.",
                }
            },
            "required": ["direction"],
        },
    },
    {
        "name": "extract",
        "description": "Extract the full text or value of a specific element by its numeric ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "integer",
                    "description": "Numeric element ID to read text from.",
                }
            },
            "required": ["element_id"],
        },
    },
    {
        "name": "wait",
        "description": "Wait for a short duration (in seconds) for asynchronous page updates.",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "number",
                    "description": "Seconds to wait (between 0.1 and 15).",
                }
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "go_back",
        "description": "Navigate back to the previous page in browser history.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "done",
        "description": "Finish the task and report the final answer or failure reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise final answer or explanation of what happened.",
                },
                "success": {
                    "type": "boolean",
                    "description": "True if the user's goal was achieved, False otherwise.",
                },
            },
            "required": ["summary", "success"],
        },
    },
]


@dataclass
class ActionCall:
    """Normalized tool call passed into execute()."""

    name: str
    args: dict[str, Any]


def _require_int(args: dict[str, Any], key: str) -> int:
    if key not in args:
        raise ValueError(f"Missing required integer argument '{key}'.")
    raw = args[key]
    if isinstance(raw, bool):
        raise ValueError(f"Argument '{key}' must be an integer, got boolean.")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Argument '{key}' must be an integer, got {raw!r}.") from exc


def _require_str(args: dict[str, Any], key: str) -> str:
    if key not in args or args[key] is None:
        raise ValueError(f"Missing required string argument '{key}'.")
    return str(args[key])


async def execute(browser: BrowserManager, action: ActionCall | dict[str, Any]) -> str:
    """Execute a tool call against BrowserManager and return a short result or error string."""
    if isinstance(action, dict):
        name = str(action.get("name", "")).strip()
        args = action.get("args") or {}
    else:
        name = action.name.strip()
        args = action.args or {}

    if not isinstance(args, dict):
        return f"ERROR: Tool '{name}' received invalid args (expected object, got {type(args).__name__})."

    try:
        if name == "goto":
            url = _require_str(args, "url").strip()
            return await browser.goto(url)

        if name == "click":
            element_id = _require_int(args, "element_id")
            return await browser.click(element_id)

        if name == "type":
            element_id = _require_int(args, "element_id")
            text = _require_str(args, "text")
            press_enter = bool(args.get("press_enter", False))
            return await browser.type_text(element_id, text, press_enter=press_enter)

        if name == "scroll":
            direction = _require_str(args, "direction")
            return await browser.scroll(direction)

        if name == "extract":
            element_id = _require_int(args, "element_id")
            content = await browser.extract(element_id)
            if len(content) > 1200:
                content = content[:1200] + "... [truncated]"
            return f"Extracted from [{element_id}]: {content}"

        if name == "wait":
            if "seconds" not in args:
                raise ValueError("Missing required numeric argument 'seconds'.")
            seconds = float(args["seconds"])
            return await browser.wait(seconds)

        if name == "go_back":
            return await browser.go_back()

        if name == "done":
            summary = _require_str(args, "summary")
            success = bool(args.get("success", True))
            status = "SUCCESS" if success else "FAILED"
            return f"DONE [{status}]: {summary}"

        return (
            f"ERROR: Unknown tool '{name}'. Available tools: "
            + ", ".join(schema["name"] for schema in TOOL_SCHEMAS)
        )
    except (BrowserError, ValueError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:
        return f"ERROR: Unexpected failure executing '{name}': {exc}"
