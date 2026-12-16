"""Conversation history trimming and token estimation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough ~4-chars-per-token estimate across message contents and tool calls."""
    total_chars = 0
    for msg in messages:
        total_chars += len(str(msg.get("content") or ""))
        for tc in msg.get("tool_calls") or []:
            total_chars += len(str(tc))
    return max(1, total_chars // 4)


def trim_history(
    messages: list[dict[str, Any]],
    keep_full_states: int = 2,
) -> list[dict[str, Any]]:
    """Keep only the latest `keep_full_states` page observations in full.

    Older observations are replaced with a compact one-line summary so prompt size
    stays bounded across long multi-step runs. Internal metadata keys starting
    with '_' are stripped from the returned messages.
    """
    obs_indices = [i for i, msg in enumerate(messages) if msg.get("_is_observation")]
    stale_indices = set(obs_indices[:-keep_full_states]) if keep_full_states > 0 else set(obs_indices)

    trimmed: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        clean = {k: v for k, v in deepcopy(msg).items() if not k.startswith("_")}
        if idx in stale_indices:
            summary = msg.get("_obs_summary") or "[Older page observation omitted]"
            clean["content"] = summary
        trimmed.append(clean)
    return trimmed
