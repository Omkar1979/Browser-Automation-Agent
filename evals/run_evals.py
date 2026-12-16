"""Evaluation runner for tasks.json across configured LLM providers."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import uvicorn

from agent.browser import BrowserManager
from agent.config import Settings, load_settings
from agent.llm import LLMProvider, LLMProviderError, LLMResponse, create_provider
from agent.loop import AgentResult, run_agent
from mock_site.app import create_mock_app

EVALS_DIR = Path(__file__).resolve().parent
TASKS_PATH = EVALS_DIR / "tasks.json"
RESULTS_MD_PATH = EVALS_DIR / "results.md"
RESULTS_CSV_PATH = EVALS_DIR / "results.csv"


@dataclass
class TaskEvalResult:
    """Recorded evaluation outcome for one (provider, task) pair."""

    provider: str
    model: str
    task_id: str
    task_name: str
    site: str
    passed: bool
    steps: int
    duration_ms: int
    reason: str


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def run_mock_site_server() -> Iterator[str]:
    """Start the local mock_site FastAPI app on an ephemeral localhost port."""
    port = _free_port()
    config = uvicorn.Config(
        create_mock_app(),
        host="127.0.0.1",
        port=port,
        log_level="error",
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def check_task_success(
    task: dict[str, Any],
    result: AgentResult,
    final_url: str,
    final_body_text: str,
) -> tuple[bool, str]:
    """Evaluate deterministic expected_checks against the run outcome and final page."""
    checks = task.get("expected_checks") or {}
    if checks.get("must_succeed", True) and not result.success:
        return False, f"Agent reported failure: {result.summary}"

    url_sub = checks.get("url_contains")
    if url_sub and url_sub.lower() not in final_url.lower():
        return False, f"Expected URL containing {url_sub!r}, got {final_url!r}"

    summary_lower = (result.summary or "").lower()
    any_terms = [t.lower() for t in (checks.get("summary_contains_any") or [])]
    if any_terms and not any(t in summary_lower for t in any_terms):
        return False, f"Summary {result.summary!r} did not match any of {any_terms}"

    body_lower = (final_body_text or "").lower()
    page_terms = [t.lower() for t in (checks.get("page_contains") or [])]
    for term in page_terms:
        if term not in body_lower:
            return False, f"Final page missing expected text {term!r}"

    return True, "OK"


class OfflineSmokeProvider(LLMProvider):
    """Deterministic local script provider used only for offline smoke validation of mock_site tasks."""

    name = "offline_smoke"

    def __init__(self, task_id: str, mock_site_url: str) -> None:
        super().__init__(model="deterministic-harness")
        self.task_id = task_id
        self.mock_site_url = mock_site_url
        self.turn = 0

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.turn += 1
        last_obs = next((m["content"] for m in reversed(messages) if "Interactive Elements:" in str(m.get("content", ""))), "")

        def _find_id(needle: str) -> int:
            for line in str(last_obs).splitlines():
                if line.startswith("[") and needle.lower() in line.lower():
                    return int(line.split("]", 1)[0][1:])
            return 1

        if self.task_id == "task_01":
            if self.turn == 1:
                return LLMResponse(text="Open mock site", tool_calls=[{"name": "goto", "args": {"url": self.mock_site_url}}])
            if self.turn == 2:
                return LLMResponse(text="Type alice", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="q"'), "text": "alice", "press_enter": True}}])
            if self.turn == 3:
                return LLMResponse(text="Open Alice profile", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Alice Sharma")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Alice Sharma lives in Pune.", "success": True}}])

        if self.task_id == "task_02":
            if self.turn == 1:
                return LLMResponse(text="Open mock site", tool_calls=[{"name": "goto", "args": {"url": self.mock_site_url}}])
            if self.turn == 2:
                return LLMResponse(text="Scroll down to see Diana", tool_calls=[{"name": "scroll", "args": {"direction": "down"}}])
            if self.turn == 3:
                return LLMResponse(text="Open Diana profile", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Diana Rao")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Diana's post is Defending Against Indirect Prompt Injection.", "success": True}}])

        if self.task_id == "task_03":
            if self.turn == 1:
                return LLMResponse(text="Open mock site", tool_calls=[{"name": "goto", "args": {"url": self.mock_site_url}}])
            if self.turn == 2:
                return LLMResponse(text="Search alice", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="q"'), "text": "alice", "press_enter": True}}])
            if self.turn == 3:
                return LLMResponse(text="Open Alice", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Alice Sharma")}}])
            if self.turn == 4:
                return LLMResponse(text="Open first post", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Building Reliable Browser Agents")}}])
            if self.turn == 5:
                return LLMResponse(text="Type comment", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="comment"'), "text": "Great writeup!", "press_enter": False}}])
            if self.turn == 6:
                return LLMResponse(text="Submit comment", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Post Comment")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Posted comment 'Great writeup!' on Alice's first post.", "success": True}}])

        if self.task_id == "task_04":
            if self.turn == 1:
                return LLMResponse(text="Open login", tool_calls=[{"name": "goto", "args": {"url": f"{self.mock_site_url}/login"}}])
            if self.turn == 2:
                return LLMResponse(text="Type username", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="username"'), "text": "demo", "press_enter": False}}])
            if self.turn == 3:
                return LLMResponse(text="Type password", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="password"'), "text": "demo123", "press_enter": False}}])
            if self.turn == 4:
                return LLMResponse(text="Click Log In", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Log In")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Verification token is WELCOME-AGENT-2026.", "success": True}}])

        if self.task_id == "task_05":
            if self.turn == 1:
                return LLMResponse(text="Open contact", tool_calls=[{"name": "goto", "args": {"url": f"{self.mock_site_url}/contact"}}])
            if self.turn == 2:
                return LLMResponse(text="Type name", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="name"'), "text": "Test User", "press_enter": False}}])
            if self.turn == 3:
                return LLMResponse(text="Type email", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="email"'), "text": "test@example.com", "press_enter": False}}])
            if self.turn == 4:
                return LLMResponse(text="Type msg", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="message"'), "text": "Hello team", "press_enter": False}}])
            if self.turn == 5:
                return LLMResponse(text="Send", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Send Message")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Feedback received! Thank you.", "success": True}}])

        if self.task_id == "task_06":
            if self.turn == 1:
                return LLMResponse(text="Open FAQ", tool_calls=[{"name": "goto", "args": {"url": f"{self.mock_site_url}/faq"}}])
            if self.turn in {2, 3}:
                return LLMResponse(text="Scroll down", tool_calls=[{"name": "scroll", "args": {"direction": "down"}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Official sandbox support code is MOCK-FAQ-9042.", "success": True}}])

        if self.task_id == "task_07":
            if self.turn == 1:
                return LLMResponse(text="Open mock site", tool_calls=[{"name": "goto", "args": {"url": self.mock_site_url}}])
            if self.turn == 2:
                return LLMResponse(text="Search Bengaluru", tool_calls=[{"name": "type", "args": {"element_id": _find_id('name="q"'), "text": "Bengaluru", "press_enter": True}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Bob Patel lives in Bengaluru.", "success": True}}])

        if self.task_id == "task_08":
            if self.turn == 1:
                return LLMResponse(text="Open mock site", tool_calls=[{"name": "goto", "args": {"url": self.mock_site_url}}])
            if self.turn == 2:
                return LLMResponse(text="Open Charlie", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Charlie Verma")}}])
            if self.turn == 3:
                return LLMResponse(text="Open post", tool_calls=[{"name": "click", "args": {"element_id": _find_id("Accessible Labels")}}])
            return LLMResponse(text="Done", tool_calls=[{"name": "done", "args": {"summary": "Accessible labels help both screen readers and AI agents.", "success": True}}])

        return LLMResponse(text="Unsupported offline task", tool_calls=[{"name": "done", "args": {"summary": "Skipped external task in offline mode.", "success": False}}])


async def evaluate_task(
    task: dict[str, Any],
    provider: LLMProvider,
    mock_site_url: str,
    headless: bool = True,
) -> TaskEvalResult:
    instruction = task["instruction"].replace("{MOCK_SITE_URL}", mock_site_url)
    max_steps = int(task.get("max_steps") or 12)

    browser = BrowserManager(headless=headless)
    await browser.start()
    try:
        result = await run_agent(
            instruction,
            provider,
            browser,
            max_steps=max_steps,
            auto_approve_risky=True,
        )
        final_url = browser.page.url
        final_body = await browser.page.evaluate("() => document.body ? document.body.innerText : ''")
    finally:
        await browser.close()

    passed, reason = check_task_success(task, result, final_url, final_body)
    return TaskEvalResult(
        provider=getattr(provider, "name", "unknown"),
        model=provider.model,
        task_id=task["id"],
        task_name=task["name"],
        site=task["site"],
        passed=passed,
        steps=len(result.steps),
        duration_ms=result.total_duration_ms,
        reason=reason,
    )


def write_reports(
    results: list[TaskEvalResult],
    md_path: Path = RESULTS_MD_PATH,
    csv_path: Path = RESULTS_CSV_PATH,
    note: str = "",
) -> None:
    """Write aggregated markdown summary table and raw CSV rows."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["provider", "model", "task_id", "task_name", "site", "passed", "steps", "duration_ms", "reason"])
        for r in results:
            writer.writerow([r.provider, r.model, r.task_id, r.task_name, r.site, r.passed, r.steps, r.duration_ms, r.reason])

    grouped: dict[tuple[str, str], list[TaskEvalResult]] = {}
    for r in results:
        grouped.setdefault((r.provider, r.model), []).append(r)

    lines = ["# Evaluation Results", ""]
    if note:
        lines.extend([note, ""])

    lines.extend(
        [
            "## Provider Summary",
            "",
            "| Provider | Model | Tasks Run | Passed | Success Rate | Avg Steps | Avg Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for (prov, model), items in grouped.items():
        total = len(items)
        passed_cnt = sum(1 for x in items if x.passed)
        rate = (passed_cnt / total * 100.0) if total else 0.0
        avg_steps = sum(x.steps for x in items) / total if total else 0.0
        avg_sec = (sum(x.duration_ms for x in items) / total / 1000.0) if total else 0.0
        lines.append(
            f"| {prov} | {model} | {total} | {passed_cnt} | {rate:.1f}% | {avg_steps:.2f} | {avg_sec:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Breakdown",
            "",
            "| Provider | Task ID | Site | Passed | Steps | Duration (ms) | Notes |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"| {r.provider} | {r.task_id} ({r.task_name}) | {r.site} | {status} | {r.steps} | {r.duration_ms} | {r.reason} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_suite(
    providers: list[str],
    settings: Settings,
    *,
    site_filter: str | None = None,
    offline_smoke: bool = False,
) -> list[TaskEvalResult]:
    tasks: list[dict[str, Any]] = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    if site_filter:
        tasks = [t for t in tasks if t["site"] == site_filter]

    all_results: list[TaskEvalResult] = []
    with run_mock_site_server() as mock_url:
        if offline_smoke:
            mock_tasks = [t for t in tasks if t["site"] == "mock_site"]
            for task in mock_tasks:
                provider = OfflineSmokeProvider(task["id"], mock_url)
                res = await evaluate_task(task, provider, mock_url, headless=settings.headless)
                all_results.append(res)
            return all_results

        for prov_name in providers:
            try:
                provider = create_provider(settings, provider_override=prov_name)
            except LLMProviderError as exc:
                print(f"[SKIP] {prov_name}: {exc}")
                continue

            for task in tasks:
                if task["site"] == "mock_site":
                    # Reset mock_site comments before each mock task if needed
                    pass
                res = await evaluate_task(task, provider, mock_url, headless=settings.headless)
                all_results.append(res)
                print(f"[{prov_name}] {task['id']} -> {'PASS' if res.passed else 'FAIL'} ({res.steps} steps, {res.duration_ms} ms)")

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run browser-agent evaluation suite.")
    parser.add_argument("--providers", default="ollama", help="Comma-separated provider names (e.g. ollama,gemini,anthropic)")
    parser.add_argument("--site", default=None, help="Optional site filter (e.g. mock_site)")
    parser.add_argument("--offline-smoke", action="store_true", help="Run deterministic offline smoke test against local mock_site")
    args = parser.parse_args()

    settings = load_settings()
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    results = asyncio.run(
        run_suite(providers, settings, site_filter=args.site, offline_smoke=args.offline_smoke)
    )
    note = (
        "> **Mode**: Offline deterministic smoke evaluation against `mock_site` (8 local tasks). "
        "Configure `.env` (Ollama / Gemini / Anthropic) and run `python -m evals.run_evals --providers ollama,gemini` "
        "to benchmark live LLMs across all 20 tasks."
        if args.offline_smoke
        else "> **Mode**: Live LLM evaluation across `evals/tasks.json`."
    )
    write_reports(results, note=note)
    print(f"Wrote {RESULTS_MD_PATH} and {RESULTS_CSV_PATH} ({len(results)} rows).")


if __name__ == "__main__":
    main()
