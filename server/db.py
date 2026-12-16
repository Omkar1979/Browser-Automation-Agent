"""SQLite persistence for agent runs and step telemetry."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.loop import AgentResult, StepEvent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight SQLite store for runs and steps."""

    def __init__(self, db_path: str | Path = "browser_agent.db") -> None:
        self.db_path = str(db_path)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        """Create tables if they do not yet exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    success INTEGER,
                    summary TEXT,
                    total_duration_ms INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    step_number INTEGER NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    thought TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    action_args_json TEXT NOT NULL,
                    result TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    estimated_tokens INTEGER NOT NULL,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    is_error INTEGER NOT NULL DEFAULT 0,
                    approval_required INTEGER NOT NULL DEFAULT 0,
                    approval_granted INTEGER,
                    screenshot_b64 TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );
                """
            )

    def create_run(self, task: str, provider: str, model: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (task, provider, model, status, created_at)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (task, provider, model, _utc_now()),
            )
            return int(cur.lastrowid)

    def add_step(self, run_id: int, event: StepEvent) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO steps (
                    run_id, step_number, url, title, thought, action_name,
                    action_args_json, result, duration_ms, estimated_tokens,
                    input_tokens, output_tokens, is_error,
                    approval_required, approval_granted, screenshot_b64, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    event.step,
                    event.url,
                    event.title,
                    event.thought,
                    event.action_name,
                    json.dumps(event.action_args),
                    event.result,
                    event.duration_ms,
                    event.estimated_tokens,
                    event.input_tokens,
                    event.output_tokens,
                    int(event.is_error),
                    int(event.approval_required),
                    None if event.approval_granted is None else int(event.approval_granted),
                    event.screenshot_b64,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, result: AgentResult) -> None:
        status = "completed" if result.success else "failed"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, success = ?, summary = ?, total_duration_ms = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(result.success),
                    result.summary,
                    result.total_duration_ms,
                    _utc_now(),
                    run_id,
                ),
            )

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, COUNT(s.id) AS step_count
                FROM runs r
                LEFT JOIN steps s ON s.run_id = r.id
                GROUP BY r.id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            run_row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run_row is None:
                return None
            step_rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_number ASC, id ASC",
                (run_id,),
            ).fetchall()

        run_dict = dict(run_row)
        steps_list: list[dict[str, Any]] = []
        for s in step_rows:
            item = dict(s)
            try:
                item["action_args"] = json.loads(item.pop("action_args_json") or "{}")
            except json.JSONDecodeError:
                item["action_args"] = {}
            steps_list.append(item)
        run_dict["steps"] = steps_list
        return run_dict
