"""Core observe -> think -> act agent loop and stateful multi-turn BrowserChatSession."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from agent.browser import BrowserManager
from agent.llm.base import LLMProvider, LLMProviderError
from agent.memory import estimate_tokens, trim_history
from agent.prompts import SYSTEM_PROMPT, format_observation
from agent.safety import assess_action_risk
from agent.tools import TOOL_SCHEMAS, execute

logger = logging.getLogger(__name__)


@dataclass
class StepEvent:
    """Telemetry and UI stream event emitted for each loop step."""

    step: int
    url: str
    title: str
    thought: str
    action_name: str
    action_args: dict[str, Any]
    result: str
    duration_ms: int
    estimated_tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    screenshot_b64: str | None = None
    is_error: bool = False
    approval_required: bool = False
    approval_granted: bool | None = None


@dataclass
class ApprovalRequest:
    """Payload sent to a human reviewer before executing a risky action."""

    step: int
    action_name: str
    action_args: dict[str, Any]
    reason: str
    url: str
    element_label: str = ""


@dataclass
class StepPauseDecision:
    """User decision when stepping interactively after an agent step."""

    action: str = "continue"  # "continue" | "prompt" | "stop"
    prompt: str = ""


@dataclass
class AgentResult:
    """Final outcome of a complete turn or run_agent() execution."""

    success: bool
    summary: str
    steps: list[StepEvent] = field(default_factory=list)
    total_duration_ms: int = 0
    aborted_reason: str | None = None


StepCallback = Callable[[StepEvent], Awaitable[None] | None]
ApprovalCallback = Callable[[ApprovalRequest], Awaitable[bool] | bool]
StepPauseCallback = Callable[[StepEvent], Awaitable[StepPauseDecision] | StepPauseDecision]


def _canonical_action(name: str, args: dict[str, Any]) -> tuple[str, str]:
    try:
        serialized = json.dumps(args, sort_keys=True)
    except TypeError:
        serialized = str(args)
    return (name, serialized)


async def _emit_step(callback: StepCallback | None, event: StepEvent) -> None:
    if callback is None:
        return
    maybe_awaitable = callback(event)
    if inspect.isawaitable(maybe_awaitable):
        await maybe_awaitable


async def _request_approval(
    callback: ApprovalCallback | None,
    req: ApprovalRequest,
    auto_approve: bool,
) -> bool:
    if callback is not None:
        res = callback(req)
        if inspect.isawaitable(res):
            return bool(await res)
        return bool(res)
    return auto_approve


async def _request_step_pause(
    callback: StepPauseCallback | None,
    event: StepEvent,
) -> StepPauseDecision:
    if callback is None:
        return StepPauseDecision(action="continue")
    res = callback(event)
    if inspect.isawaitable(res):
        return await res
    return res


class BrowserChatSession:
    """Maintains persistent browser + LLM conversation state across multiple user prompts."""

    def __init__(self, provider: LLMProvider, browser: BrowserManager) -> None:
        self.provider = provider
        self.browser = browser
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.total_steps: int = 0

    def reset_history(self) -> None:
        """Clear conversation history while keeping the same provider and browser."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.total_steps = 0

    async def run_turn(
        self,
        task: str,
        *,
        max_steps: int = 15,
        step_by_step: bool = False,
        on_step: StepCallback | None = None,
        on_approval: ApprovalCallback | None = None,
        on_step_pause: StepPauseCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        auto_approve_risky: bool = False,
        capture_screenshots: bool = False,
    ) -> AgentResult:
        """Execute one conversational turn until `done`, `max_steps`, or user stop."""
        turn_start = time.perf_counter()
        active_task = task
        turn_steps: list[StepEvent] = []
        recent_actions: list[tuple[str, str]] = []
        loop_hint_injected = False

        for turn_step in range(1, max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                return AgentResult(
                    success=False,
                    summary="Stopped by user.",
                    steps=turn_steps,
                    total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
                    aborted_reason="cancelled",
                )

            self.total_steps += 1
            step_num = self.total_steps
            step_start = time.perf_counter()

            # 1. OBSERVE
            page_state = await self.browser.observe()
            obs_text = format_observation(
                task=active_task,
                step=turn_step,
                max_steps=max_steps,
                page_text=page_state.format_for_llm(include_text_excerpt=True),
            )
            obs_summary = (
                f"[Step {step_num} observation omitted: URL={page_state.url}, "
                f"title={page_state.title!r}, elements={len(page_state.elements)}]"
            )
            self.messages.append(
                {
                    "role": "user",
                    "content": obs_text,
                    "_is_observation": True,
                    "_obs_summary": obs_summary,
                }
            )

            # Keep only the latest 2 page states in full
            prompt_messages = trim_history(self.messages, keep_full_states=2)
            est_tokens = estimate_tokens(prompt_messages)

            # 2. THINK
            try:
                llm_resp = await self.provider.chat(prompt_messages, TOOL_SCHEMAS)
            except LLMProviderError as exc:
                duration_ms = int((time.perf_counter() - step_start) * 1000)
                err_msg = f"LLM error: {exc}"
                event = StepEvent(
                    step=step_num,
                    url=page_state.url,
                    title=page_state.title,
                    thought="",
                    action_name="error",
                    action_args={},
                    result=err_msg,
                    duration_ms=duration_ms,
                    estimated_tokens=est_tokens,
                    is_error=True,
                )
                turn_steps.append(event)
                await _emit_step(on_step, event)
                return AgentResult(
                    success=False,
                    summary=err_msg,
                    steps=turn_steps,
                    total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
                    aborted_reason="llm_error",
                )

            thought = llm_resp.text or ""
            if not llm_resp.tool_calls:
                result_str = (
                    "ERROR: No tool call returned. You must call one of the provided tools "
                    "(e.g. goto, click, type, done)."
                )
                self.messages.append({"role": "assistant", "content": thought})
                self.messages.append({"role": "user", "content": result_str})
                duration_ms = int((time.perf_counter() - step_start) * 1000)
                shot = await self.browser.screenshot_base64() if capture_screenshots else None
                event = StepEvent(
                    step=step_num,
                    url=page_state.url,
                    title=page_state.title,
                    thought=thought,
                    action_name="none",
                    action_args={},
                    result=result_str,
                    duration_ms=duration_ms,
                    estimated_tokens=est_tokens,
                    input_tokens=llm_resp.input_tokens,
                    output_tokens=llm_resp.output_tokens,
                    screenshot_b64=shot,
                    is_error=True,
                )
                turn_steps.append(event)
                await _emit_step(on_step, event)
                continue

            tool_call = llm_resp.tool_calls[0]
            action_name = str(tool_call.get("name", "")).strip()
            action_args = dict(tool_call.get("args") or {})
            action_sig = _canonical_action(action_name, action_args)

            # Loop detection: same action 3 times in a row -> inject hint, 4th -> abort
            is_repeat_three = (
                len(recent_actions) >= 2
                and recent_actions[-1] == action_sig
                and recent_actions[-2] == action_sig
            )
            if is_repeat_three:
                if loop_hint_injected:
                    duration_ms = int((time.perf_counter() - step_start) * 1000)
                    abort_msg = (
                        f"Aborted: action loop detected ({action_name} with {action_args} "
                        "repeated even after loop-warning hint)."
                    )
                    shot = await self.browser.screenshot_base64() if capture_screenshots else None
                    event = StepEvent(
                        step=step_num,
                        url=page_state.url,
                        title=page_state.title,
                        thought=thought,
                        action_name=action_name,
                        action_args=action_args,
                        result=abort_msg,
                        duration_ms=duration_ms,
                        estimated_tokens=est_tokens,
                        input_tokens=llm_resp.input_tokens,
                        output_tokens=llm_resp.output_tokens,
                        screenshot_b64=shot,
                        is_error=True,
                    )
                    turn_steps.append(event)
                    await _emit_step(on_step, event)
                    return AgentResult(
                        success=False,
                        summary=abort_msg,
                        steps=turn_steps,
                        total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
                        aborted_reason="loop_detected",
                    )

                loop_hint_injected = True
                hint_result = (
                    f"LOOP WARNING: You chose {action_name}({action_args}) 3 times in a row. "
                    "Do NOT repeat this exact action again. Try a different element, scroll, go_back, "
                    "or call done(summary=..., success=false) if blocked."
                )
                self.messages.append({"role": "assistant", "content": thought, "tool_calls": [tool_call]})
                tool_msg: dict[str, Any] = {"role": "tool", "name": action_name, "content": hint_result}
                if "id" in tool_call:
                    tool_msg["tool_call_id"] = tool_call["id"]
                self.messages.append(tool_msg)
                recent_actions.append(action_sig)

                duration_ms = int((time.perf_counter() - step_start) * 1000)
                shot = await self.browser.screenshot_base64() if capture_screenshots else None
                event = StepEvent(
                    step=step_num,
                    url=page_state.url,
                    title=page_state.title,
                    thought=thought,
                    action_name=action_name,
                    action_args=action_args,
                    result=hint_result,
                    duration_ms=duration_ms,
                    estimated_tokens=est_tokens,
                    input_tokens=llm_resp.input_tokens,
                    output_tokens=llm_resp.output_tokens,
                    screenshot_b64=shot,
                    is_error=True,
                )
                turn_steps.append(event)
                await _emit_step(on_step, event)
                continue
            else:
                loop_hint_injected = False

            recent_actions.append(action_sig)

            # 3. SAFETY CHECK & APPROVAL HOOK
            elem_info = None
            raw_elem_id = action_args.get("element_id")
            if isinstance(raw_elem_id, int) or (isinstance(raw_elem_id, str) and raw_elem_id.isdigit()):
                elem_info = self.browser.element_info.get(int(raw_elem_id))

            decision = assess_action_risk(action_name, action_args, elem_info)
            approval_required = decision.requires_approval
            approval_granted: bool | None = None

            if decision.blocked:
                result_str = f"ERROR: {decision.reason}"
                is_error = True
            elif decision.requires_approval:
                elem_label = elem_info.format_line() if elem_info else ""
                req = ApprovalRequest(
                    step=step_num,
                    action_name=action_name,
                    action_args=action_args,
                    reason=decision.reason,
                    url=page_state.url,
                    element_label=elem_label,
                )
                approval_granted = await _request_approval(on_approval, req, auto_approve_risky)
                if approval_granted:
                    result_str = await execute(self.browser, {"name": action_name, "args": action_args})
                    is_error = result_str.startswith("ERROR:")
                else:
                    result_str = (
                        f"ACTION DENIED BY USER: {decision.reason} "
                        "Do not retry this denied action; inform the user or pick a safe alternative."
                    )
                    is_error = True
            else:
                # 4. ACT
                result_str = await execute(self.browser, {"name": action_name, "args": action_args})
                is_error = result_str.startswith("ERROR:")

            self.messages.append({"role": "assistant", "content": thought, "tool_calls": [tool_call]})
            tool_msg = {"role": "tool", "name": action_name, "content": result_str}
            if "id" in tool_call:
                tool_msg["tool_call_id"] = tool_call["id"]
            self.messages.append(tool_msg)

            duration_ms = int((time.perf_counter() - step_start) * 1000)
            shot = await self.browser.screenshot_base64() if capture_screenshots else None
            logger.info(
                "step=%d action=%s args=%s duration_ms=%d est_tokens=%d tokens=(%d,%d) error=%s",
                step_num,
                action_name,
                action_args,
                duration_ms,
                est_tokens,
                llm_resp.input_tokens,
                llm_resp.output_tokens,
                is_error,
            )

            event = StepEvent(
                step=step_num,
                url=self.browser.page.url,
                title=await self.browser.page.title(),
                thought=thought,
                action_name=action_name,
                action_args=action_args,
                result=result_str,
                duration_ms=duration_ms,
                estimated_tokens=est_tokens,
                input_tokens=llm_resp.input_tokens,
                output_tokens=llm_resp.output_tokens,
                screenshot_b64=shot,
                is_error=is_error,
                approval_required=approval_required,
                approval_granted=approval_granted,
            )
            turn_steps.append(event)
            await _emit_step(on_step, event)

            if action_name == "done":
                done_success = bool(action_args.get("success", True))
                done_summary = str(action_args.get("summary") or result_str)
                return AgentResult(
                    success=done_success,
                    summary=done_summary,
                    steps=turn_steps,
                    total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
                )

            # Optional interactive step-by-step pause: let user steer or continue
            if step_by_step and on_step_pause is not None:
                pause_decision = await _request_step_pause(on_step_pause, event)
                if pause_decision.action == "stop":
                    return AgentResult(
                        success=True,
                        summary=f"Stopped after step {step_num}. Current page: {event.url}",
                        steps=turn_steps,
                        total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
                        aborted_reason="user_paused_stop",
                    )
                if pause_decision.action == "prompt" and pause_decision.prompt.strip():
                    active_task = pause_decision.prompt.strip()
                    recent_actions.clear()
                    loop_hint_injected = False
                    self.messages.append(
                        {
                            "role": "user",
                            "content": f"NEW USER INSTRUCTION FOR NEXT STEP: {active_task}",
                        }
                    )

        return AgentResult(
            success=False,
            summary=f"Stopped after reaching MAX_STEPS ({max_steps}) without calling done().",
            steps=turn_steps,
            total_duration_ms=int((time.perf_counter() - turn_start) * 1000),
            aborted_reason="max_steps_reached",
        )


async def run_agent(
    task: str,
    provider: LLMProvider,
    browser: BrowserManager,
    *,
    max_steps: int = 15,
    on_step: StepCallback | None = None,
    on_approval: ApprovalCallback | None = None,
    auto_approve_risky: bool = False,
    capture_screenshots: bool = False,
) -> AgentResult:
    """Single-turn convenience entry point using BrowserChatSession."""
    session = BrowserChatSession(provider=provider, browser=browser)
    return await session.run_turn(
        task,
        max_steps=max_steps,
        on_step=on_step,
        on_approval=on_approval,
        auto_approve_risky=auto_approve_risky,
        capture_screenshots=capture_screenshots,
    )
