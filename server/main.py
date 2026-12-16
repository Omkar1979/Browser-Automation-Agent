"""FastAPI application with WebSocket streaming, multi-turn chat, and human-in-the-loop approvals."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from agent.browser import BrowserManager
from agent.config import Settings, load_settings
from agent.llm import LLMProvider, LLMProviderError, create_provider
from agent.loop import (
    AgentResult,
    ApprovalRequest,
    BrowserChatSession,
    StepEvent,
    StepPauseDecision,
    run_agent,
)
from server.db import Database


WEB_DIR = Path(__file__).resolve().parent.parent / "web"

ProviderFactory = Callable[[Settings, str | None, str | None], LLMProvider]
BrowserFactory = Callable[[Settings], BrowserManager]


def create_app(
    *,
    settings: Settings | None = None,
    db: Database | None = None,
    provider_factory: ProviderFactory | None = None,
    browser_factory: BrowserFactory | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    database = db or Database(cfg.db_path)
    make_provider = provider_factory or create_provider
    make_browser = browser_factory or (
        lambda s: BrowserManager(headless=s.headless, action_timeout_ms=s.action_timeout_ms)
    )

    app = FastAPI(title="Browser Automation Agent", version="1.1.0")
    app.state.settings = cfg
    app.state.db = database

    @app.get("/", response_class=HTMLResponse)
    async def index() -> Any:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>web/index.html not found</h1>", status_code=404)
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "default_provider": cfg.llm_provider,
            "default_model": cfg.llm_model,
            "max_steps": cfg.max_steps,
            "headless": cfg.headless,
        }

    @app.get("/api/runs")
    async def list_runs(limit: int = 25) -> list[dict[str, Any]]:
        return database.list_runs(limit=limit)

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: int) -> dict[str, Any]:
        run = database.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run

    @app.websocket("/ws/run")
    async def ws_run(websocket: WebSocket) -> None:
        """Single-task WebSocket endpoint (retained for automated runs & backward compatibility)."""
        await websocket.accept()
        browser: BrowserManager | None = None
        agent_task: asyncio.Task[AgentResult] | None = None

        try:
            raw_start = await websocket.receive_text()
            start_msg = json.loads(raw_start)
            task_text = str(start_msg.get("task", "")).strip()
            if not task_text:
                await websocket.send_json({"type": "error", "message": "Task instruction cannot be empty."})
                await websocket.close()
                return

            provider_name = start_msg.get("provider") or None
            model_name = start_msg.get("model") or None
            max_steps = int(start_msg.get("max_steps") or cfg.max_steps)

            try:
                provider = make_provider(cfg, provider_name, model_name)
            except LLMProviderError as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.close()
                return

            run_id = database.create_run(
                task=task_text,
                provider=getattr(provider, "name", str(provider_name or cfg.llm_provider)),
                model=provider.model,
            )
            await websocket.send_json(
                {
                    "type": "run_started",
                    "run_id": run_id,
                    "task": task_text,
                    "provider": getattr(provider, "name", cfg.llm_provider),
                    "model": provider.model,
                }
            )

            approval_queue: asyncio.Queue[bool] = asyncio.Queue()

            async def on_step(event: StepEvent) -> None:
                database.add_step(run_id, event)
                await websocket.send_json(
                    {
                        "type": "step",
                        "run_id": run_id,
                        "step": event.step,
                        "url": event.url,
                        "title": event.title,
                        "thought": event.thought,
                        "action_name": event.action_name,
                        "action_args": event.action_args,
                        "result": event.result,
                        "duration_ms": event.duration_ms,
                        "estimated_tokens": event.estimated_tokens,
                        "input_tokens": event.input_tokens,
                        "output_tokens": event.output_tokens,
                        "is_error": event.is_error,
                        "approval_required": event.approval_required,
                        "approval_granted": event.approval_granted,
                        "screenshot": event.screenshot_b64,
                    }
                )

            async def on_approval(req: ApprovalRequest) -> bool:
                await websocket.send_json(
                    {
                        "type": "approval_request",
                        "run_id": run_id,
                        "step": req.step,
                        "action_name": req.action_name,
                        "action_args": req.action_args,
                        "reason": req.reason,
                        "url": req.url,
                        "element_label": req.element_label,
                    }
                )
                return await approval_queue.get()

            browser = make_browser(cfg)
            await browser.start()

            agent_task = asyncio.create_task(
                run_agent(
                    task_text,
                    provider,
                    browser,
                    max_steps=max_steps,
                    on_step=on_step,
                    on_approval=on_approval,
                    capture_screenshots=True,
                )
            )

            async def _listen_client() -> None:
                while not agent_task.done():
                    raw = await websocket.receive_text()
                    msg = json.loads(raw)
                    if msg.get("type") == "approval":
                        await approval_queue.put(bool(msg.get("approved", False)))

            listener_task = asyncio.create_task(_listen_client())
            try:
                result = await agent_task
            finally:
                listener_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, Exception):
                    await listener_task

            database.finish_run(run_id, result)
            await websocket.send_json(
                {
                    "type": "done",
                    "run_id": run_id,
                    "success": result.success,
                    "summary": result.summary,
                    "total_duration_ms": result.total_duration_ms,
                    "steps_count": len(result.steps),
                    "aborted_reason": result.aborted_reason,
                }
            )
        except WebSocketDisconnect:
            if agent_task is not None and not agent_task.done():
                agent_task.cancel()
        except Exception as exc:
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "message": str(exc)})
        finally:
            if browser is not None:
                with contextlib.suppress(Exception):
                    await browser.close()

    @app.websocket("/ws/chat")
    async def ws_chat(websocket: WebSocket) -> None:
        """Persistent ChatGPT-style browser session supporting multi-turn & step-by-step prompts."""
        await websocket.accept()
        browser: BrowserManager | None = None
        session: BrowserChatSession | None = None
        run_id: int | None = None
        active_turn_task: asyncio.Task[AgentResult] | None = None
        cancel_event: asyncio.Event | None = None
        step_by_step = False
        waiting_approval = False
        waiting_step_pause = False

        approval_queue: asyncio.Queue[bool] = asyncio.Queue()
        step_pause_queue: asyncio.Queue[StepPauseDecision] = asyncio.Queue()

        async def _ensure_session(provider_name: str | None, model_name: str | None, first_task: str) -> bool:
            nonlocal browser, session, run_id
            if browser is None:
                browser = make_browser(cfg)
                await browser.start()

            if session is None:
                try:
                    provider = make_provider(cfg, provider_name, model_name)
                except LLMProviderError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    return False
                session = BrowserChatSession(provider=provider, browser=browser)
                run_id = database.create_run(
                    task=first_task or "Interactive Chat Session",
                    provider=getattr(provider, "name", str(provider_name or cfg.llm_provider)),
                    model=provider.model,
                )
                await websocket.send_json(
                    {
                        "type": "session_ready",
                        "run_id": run_id,
                        "provider": getattr(provider, "name", cfg.llm_provider),
                        "model": provider.model,
                    }
                )
            return True

        def _clear_queues() -> None:
            while not approval_queue.empty():
                approval_queue.get_nowait()
            while not step_pause_queue.empty():
                step_pause_queue.get_nowait()

        async def _launch_turn(prompt_text: str, max_steps: int) -> None:
            nonlocal active_turn_task, cancel_event, waiting_approval, waiting_step_pause
            assert session is not None and browser is not None and run_id is not None
            _clear_queues()
            waiting_approval = False
            waiting_step_pause = False
            cancel_event = asyncio.Event()

            async def on_step(event: StepEvent) -> None:
                assert run_id is not None
                database.add_step(run_id, event)
                await websocket.send_json(
                    {
                        "type": "step",
                        "run_id": run_id,
                        "step": event.step,
                        "url": event.url,
                        "title": event.title,
                        "thought": event.thought,
                        "action_name": event.action_name,
                        "action_args": event.action_args,
                        "result": event.result,
                        "duration_ms": event.duration_ms,
                        "estimated_tokens": event.estimated_tokens,
                        "input_tokens": event.input_tokens,
                        "output_tokens": event.output_tokens,
                        "is_error": event.is_error,
                        "approval_required": event.approval_required,
                        "approval_granted": event.approval_granted,
                        "screenshot": event.screenshot_b64,
                    }
                )

            async def on_approval(req: ApprovalRequest) -> bool:
                nonlocal waiting_approval
                waiting_approval = True
                try:
                    await websocket.send_json(
                        {
                            "type": "approval_request",
                            "run_id": run_id,
                            "step": req.step,
                            "action_name": req.action_name,
                            "action_args": req.action_args,
                            "reason": req.reason,
                            "url": req.url,
                            "element_label": req.element_label,
                        }
                    )
                    return await approval_queue.get()
                finally:
                    waiting_approval = False

            async def on_step_pause(event: StepEvent) -> StepPauseDecision:
                nonlocal waiting_step_pause
                if not step_by_step:
                    return StepPauseDecision(action="continue")
                waiting_step_pause = True
                try:
                    await websocket.send_json(
                        {
                            "type": "awaiting_user",
                            "run_id": run_id,
                            "step": event.step,
                            "url": event.url,
                            "title": event.title,
                            "action_name": event.action_name,
                            "result": event.result,
                        }
                    )
                    return await step_pause_queue.get()
                finally:
                    waiting_step_pause = False

            async def _runner() -> AgentResult:
                assert session is not None and browser is not None and run_id is not None
                result = await session.run_turn(
                    prompt_text,
                    max_steps=max_steps,
                    step_by_step=True,  # Controlled dynamically inside on_step_pause via `step_by_step` flag
                    on_step=on_step,
                    on_approval=on_approval,
                    on_step_pause=on_step_pause,
                    cancel_event=cancel_event,
                    capture_screenshots=True,
                )
                database.finish_run(run_id, result)
                current_title = ""
                with contextlib.suppress(Exception):
                    current_title = await browser.page.title()
                await websocket.send_json(
                    {
                        "type": "turn_done",
                        "run_id": run_id,
                        "success": result.success,
                        "summary": result.summary,
                        "url": browser.page.url,
                        "title": current_title,
                        "total_duration_ms": result.total_duration_ms,
                        "steps_count": len(result.steps),
                        "aborted_reason": result.aborted_reason,
                    }
                )
                return result

            active_turn_task = asyncio.create_task(_runner())

        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")

                if "step_by_step" in msg:
                    step_by_step = bool(msg.get("step_by_step"))

                if mtype == "set_mode":
                    if waiting_step_pause and not step_by_step:
                        await step_pause_queue.put(StepPauseDecision(action="continue"))
                    continue

                if mtype == "approval":
                    if waiting_approval:
                        await approval_queue.put(bool(msg.get("approved", False)))
                    continue

                if mtype == "step_action":
                    if waiting_step_pause:
                        act = str(msg.get("action", "continue")).strip().lower()
                        if act not in {"continue", "stop"}:
                            act = "continue"
                        await step_pause_queue.put(StepPauseDecision(action=act))
                    continue

                if mtype == "stop":
                    if cancel_event is not None:
                        cancel_event.set()
                    if waiting_approval:
                        await approval_queue.put(False)
                    if waiting_step_pause:
                        await step_pause_queue.put(StepPauseDecision(action="stop"))
                    continue

                if mtype == "reset":
                    if active_turn_task is not None and not active_turn_task.done():
                        if cancel_event is not None:
                            cancel_event.set()
                        if waiting_approval:
                            await approval_queue.put(False)
                        if waiting_step_pause:
                            await step_pause_queue.put(StepPauseDecision(action="stop"))
                        with contextlib.suppress(Exception):
                            await active_turn_task
                    if browser is not None:
                        with contextlib.suppress(Exception):
                            await browser.goto("about:blank")
                    session = None
                    run_id = None
                    await websocket.send_json({"type": "session_reset"})
                    continue

                if mtype == "user_message":
                    text = str(msg.get("text", "")).strip()
                    if not text:
                        await websocket.send_json({"type": "error", "message": "Message cannot be empty."})
                        continue

                    if waiting_step_pause:
                        await step_pause_queue.put(StepPauseDecision(action="prompt", prompt=text))
                        continue

                    if active_turn_task is not None and not active_turn_task.done():
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": "Agent is currently executing a step. Click Stop or wait for pause.",
                            }
                        )
                        continue

                    provider_name = msg.get("provider") or None
                    model_name = msg.get("model") or None
                    max_steps = int(msg.get("max_steps") or cfg.max_steps)

                    ok = await _ensure_session(provider_name, model_name, text)
                    if not ok:
                        continue
                    await _launch_turn(text, max_steps)

        except WebSocketDisconnect:
            if active_turn_task is not None and not active_turn_task.done():
                if cancel_event is not None:
                    cancel_event.set()
                active_turn_task.cancel()
        except Exception as exc:
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "message": str(exc)})
        finally:
            if active_turn_task is not None and not active_turn_task.done():
                active_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active_turn_task
            if browser is not None:
                with contextlib.suppress(Exception):
                    await browser.close()

    return app


app = create_app()
