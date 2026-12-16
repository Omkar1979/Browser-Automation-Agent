"""Phase 7 tests for mock_site, evals/tasks.json, and evals/run_evals.py."""

from __future__ import annotations

import json
import pathlib
import pytest
from fastapi.testclient import TestClient

from agent.config import Settings
from evals.run_evals import TASKS_PATH, run_suite, write_reports
from mock_site.app import create_mock_app


def test_mock_site_routes_and_comment_flow() -> None:
    app = create_mock_app()
    client = TestClient(app)

    home = client.get("/?q=alice")
    assert home.status_code == 200
    assert "Alice Sharma" in home.text

    profile = client.get("/user/alice")
    assert profile.status_code == 200
    assert "Building Reliable Browser Agents" in profile.text

    post = client.get("/post/101")
    assert post.status_code == 200

    res = client.post("/post/101/comment", data={"comment": "Pytest comment!"})
    assert res.status_code == 200
    assert "Pytest comment!" in res.text

    login = client.post("/login", data={"username": "demo", "password": "demo123"})
    assert login.status_code == 200
    assert "WELCOME-AGENT-2026" in login.text


def test_tasks_json_has_20_valid_tasks() -> None:
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    assert len(tasks) == 20
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == 20
    allowed_sites = {"mock_site", "wikipedia.org", "saucedemo.com", "the-internet.herokuapp.com"}
    for t in tasks:
        assert t["site"] in allowed_sites
        assert t["instruction"]
        assert "expected_checks" in t


@pytest.mark.asyncio
async def test_offline_smoke_eval_suite_passes_all_mock_site_tasks(tmp_path: pathlib.Path) -> None:
    settings = Settings(
        llm_provider="ollama",
        llm_model="qwen2.5:7b",
        ollama_base_url="http://localhost:11434",
        gemini_api_key=None,
        anthropic_api_key=None,
        max_steps=10,
        headless=True,
        db_path=str(tmp_path / "db.sqlite"),
        action_timeout_ms=10000,
    )
    results = await run_suite(["offline_smoke"], settings, offline_smoke=True)
    assert len(results) == 8
    assert all(r.passed for r in results), [r for r in results if not r.passed]

    md_path = tmp_path / "results.md"
    csv_path = tmp_path / "results.csv"
    write_reports(results, md_path=md_path, csv_path=csv_path, note="test")
    assert "100.0%" in md_path.read_text(encoding="utf-8")
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 9
