"""Safety controls: URL restrictions, risky-action detection, and prompt-injection delimiters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from agent.page_state import ElementInfo

UNTRUSTED_START = "<<<UNTRUSTED_WEBPAGE_DATA_START>>>"
UNTRUSTED_END = "<<<UNTRUSTED_WEBPAGE_DATA_END>>>"

_CLICK_RISKY_RE = re.compile(
    r"\b(submit|post|comment|buy|purchase|checkout|order|pay|delete|remove|send|publish|confirm)\b",
    re.IGNORECASE,
)

_TYPE_RISKY_RE = re.compile(
    r"\b(comment|message|reply|post|dm|chat|feedback|review)\b",
    re.IGNORECASE,
)


@dataclass
class SafetyDecision:
    """Result of evaluating a proposed tool call before execution."""

    blocked: bool = False
    requires_approval: bool = False
    reason: str = ""


def validate_url(url: str) -> tuple[bool, str]:
    """Allow only http:// and https:// URLs."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return False, f"Blocked navigation to non-http(s) URL scheme {scheme!r}: {url}"
    if not parsed.netloc:
        return False, f"Blocked invalid URL without host: {url}"
    return True, ""


def wrap_untrusted_page_content(page_text: str) -> str:
    """Wrap page text in clear delimiters and neutralize spoofed end markers."""
    sanitized = page_text.replace(UNTRUSTED_START, "[STRIPPED_START_MARKER]").replace(
        UNTRUSTED_END, "[STRIPPED_END_MARKER]"
    )
    return f"{UNTRUSTED_START}\n{sanitized}\n{UNTRUSTED_END}"


def assess_action_risk(
    action_name: str,
    action_args: dict[str, Any],
    element_info: ElementInfo | None = None,
) -> SafetyDecision:
    """Evaluate whether a tool call must be blocked or paused for human approval."""
    if action_name == "goto":
        url = str(action_args.get("url", ""))
        ok, err = validate_url(url)
        if not ok:
            return SafetyDecision(blocked=True, reason=err)
        return SafetyDecision()

    if action_name == "click" and element_info is not None:
        searchable = " ".join(
            [
                element_info.text,
                element_info.aria_label,
                element_info.name,
                element_info.placeholder,
                element_info.value,
            ]
        )
        match = _CLICK_RISKY_RE.search(searchable)
        if match:
            return SafetyDecision(
                requires_approval=True,
                reason=f"Clicking [{element_info.id}] ({element_info.tag}) matches risky action keyword '{match.group(1)}'.",
            )

    if action_name == "type" and element_info is not None:
        searchable = " ".join(
            [
                element_info.placeholder,
                element_info.aria_label,
                element_info.name,
                element_info.text,
            ]
        )
        match = _TYPE_RISKY_RE.search(searchable)
        if element_info.tag == "textarea" or match:
            detail = f"keyword '{match.group(1)}'" if match else "textarea input"
            return SafetyDecision(
                requires_approval=True,
                reason=f"Typing into [{element_info.id}] ({detail}) requires human approval.",
            )

    return SafetyDecision()
