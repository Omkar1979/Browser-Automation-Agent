"""Phase 6 tests for SQLite persistence, FastAPI endpoints, and WebSocket approval flow."""

from __future__ import annotations

import functools
import http.server
import pathlib
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from fastapi.testclient import TestClient

from agent.config import Settings
from agent.llm.base import LLMProvider, LLMResponse
from server.db import Database
from server.main import create_app


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Server Test Page</title></head>
<body>
  <button id="post-btn" onclick="document.getElementById('msg').textContent='Submitted!'">Submit Order</button>
  <p id="msg">Pending</p>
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


def test_websocket_streams_steps_handles_approval_and_persists_sqlite(tmp_path: pathlib.Path) -> None:
    (tmp_path / "order.html").write_text(HTML_PAGE, encoding="utf-8")
    db = Database(tmp_path / "test_runs.db")
    settings = Settings(
        llm_provider="ollama",
        llm_model="test-model",
        ollama_base_url="http://localhost:11434",
        gemini_api_key=None,
        anthropic_api_key=None,
        max_steps=6,
        headless=True,
        db_path=str(tmp_path / "test_runs.db"),
        action_timeout_ms=10000,
    )

    with _serve_dir(tmp_path) as base_url:
        target_url = f"{base_url}/order.html"

        class FakeProvider(LLMProvider):
            name = "fake"

            def __init__(self) -> None:
                super().__init__(model="fake-v1")
                self.turn = 0

            async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
                self.turn += 1
                if self.turn == 1:
                    return LLMResponse(
                        text="Opening order page.",
                        tool_calls=[{"name": "goto", "args": {"url": target_url}}],
                    )
                if self.turn == 2:
                    return LLMResponse(
                        text="Clicking Submit Order.",
                        tool_calls=[{"name": "click", "args": {"element_id": 1}}],
                    )
                return LLMResponse(
                    text="Order submitted.",
                    tool_calls=[{"name": "done", "args": {"summary": "Order completed", "success": True}}],
                )

        app = create_app(
            settings=settings,
            db=db,
            provider_factory=lambda _s, _p, _m: FakeProvider(),
        )
        client = TestClient(app)

        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/").status_code == 200

        received_types: list[str] = []
        with client.websocket_connect("/ws/run") as ws:
            ws.send_json({"type": "start", "task": "Submit the order"})
            while True:
                msg = ws.receive_json()
                received_types.append(msg["type"])
                if msg["type"] == "approval_request":
                    assert msg["action_name"] == "click"
                    ws.send_json({"type": "approval", "approved": True})
                elif msg["type"] == "step":
                    assert msg["screenshot"] is not None
                elif msg["type"] == "done":
                    assert msg["success"] is True
                    run_id = msg["run_id"]
                    break

        assert "run_started" in received_types
        assert "approval_request" in received_types
        assert received_types.count("step") == 3

        runs = client.get("/api/runs").json()
        assert len(runs) == 1
        assert runs[0]["id"] == run_id
        assert runs[0]["status"] == "completed"

        run_detail = client.get(f"/api/runs/{run_id}").json()
        assert len(run_detail["steps"]) == 3
        assert run_detail["steps"][1]["approval_required"] == 1
        assert run_detail["steps"][1]["approval_granted"] == 1
