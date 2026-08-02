from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL, source_file_name TEXT NOT NULL,
 source_artifact_id TEXT NOT NULL, prompt TEXT NOT NULL, model TEXT NOT NULL,
 requested_iterations INTEGER NOT NULL, completed_iterations INTEGER NOT NULL,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT, total_latency_ms INTEGER,
 resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto', quality TEXT NOT NULL DEFAULT 'medium',
 output_format TEXT NOT NULL DEFAULT 'png', pricing_version TEXT,
 estimated_cost_micro_usd INTEGER NOT NULL DEFAULT 0, estimated_budget_micro_usd INTEGER,
 stop_requested_at TEXT, stop_reason TEXT, stopped_at TEXT
);
CREATE TABLE IF NOT EXISTS steps (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 step_index INTEGER NOT NULL, status TEXT NOT NULL, input_artifact_id TEXT NOT NULL,
 output_artifact_id TEXT, model TEXT NOT NULL, prompt_snapshot TEXT NOT NULL,
 latency_ms INTEGER, retry_count INTEGER NOT NULL, error_code TEXT, error_message TEXT,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
 resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto', quality TEXT NOT NULL DEFAULT 'medium',
 output_format TEXT NOT NULL DEFAULT 'png', provider_request_id TEXT,
 input_text_tokens INTEGER, cached_input_text_tokens INTEGER, input_image_tokens INTEGER,
 cached_input_image_tokens INTEGER, output_image_tokens INTEGER, total_tokens INTEGER,
 estimated_cost_micro_usd INTEGER, cost_basis TEXT, pricing_version TEXT,
 cost_complete INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS generation_attempts (
 id TEXT PRIMARY KEY, step_id TEXT NOT NULL REFERENCES steps(id) ON DELETE CASCADE,
 attempt_number INTEGER NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
 completed_at TEXT, latency_ms INTEGER, provider_request_id TEXT,
 provider_status_code INTEGER, error_code TEXT, error_message TEXT,
 retry_delay_ms INTEGER, retry_reason TEXT,
 UNIQUE(step_id, attempt_number)
);
CREATE TABLE IF NOT EXISTS artifacts (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 step_id TEXT, kind TEXT NOT NULL, display_name TEXT NOT NULL, media_type TEXT NOT NULL,
 size_bytes INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
 storage_path TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_steps_run_index ON steps(run_id, step_index);
CREATE INDEX IF NOT EXISTS idx_artifacts_run_id ON artifacts(run_id);
CREATE INDEX IF NOT EXISTS idx_attempts_step_id ON generation_attempts(step_id, attempt_number);
"""

RUN_MIGRATIONS = {
    "resolved_model": "TEXT",
    "size": "TEXT NOT NULL DEFAULT 'auto'",
    "quality": "TEXT NOT NULL DEFAULT 'medium'",
    "output_format": "TEXT NOT NULL DEFAULT 'png'",
    "pricing_version": "TEXT",
    "estimated_cost_micro_usd": "INTEGER NOT NULL DEFAULT 0",
    "estimated_budget_micro_usd": "INTEGER",
    "stop_requested_at": "TEXT",
    "stop_reason": "TEXT",
    "stopped_at": "TEXT",
}

STEP_MIGRATIONS = {
    "started_at": "TEXT",
    "resolved_model": "TEXT",
    "size": "TEXT NOT NULL DEFAULT 'auto'",
    "quality": "TEXT NOT NULL DEFAULT 'medium'",
    "output_format": "TEXT NOT NULL DEFAULT 'png'",
    "provider_request_id": "TEXT",
    "input_text_tokens": "INTEGER",
    "cached_input_text_tokens": "INTEGER",
    "input_image_tokens": "INTEGER",
    "cached_input_image_tokens": "INTEGER",
    "output_image_tokens": "INTEGER",
    "total_tokens": "INTEGER",
    "estimated_cost_micro_usd": "INTEGER",
    "cost_basis": "TEXT",
    "pricing_version": "TEXT",
    "cost_complete": "INTEGER NOT NULL DEFAULT 0",
}


class DatabaseError(RuntimeError):
    """Raised when a SQLite operation fails after application startup."""


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            self._add_columns(connection, "runs", RUN_MIGRATIONS)
            self._add_columns(connection, "steps", STEP_MIGRATIONS)
            connection.execute("UPDATE runs SET status = 'draft' WHERE status = 'pending'")
            connection.execute("UPDATE steps SET status = 'queued' WHERE status = 'pending'")

    @staticmethod
    def _add_columns(
        connection: sqlite3.Connection, table: str, migrations: dict[str, str]
    ) -> None:
        columns = {
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, declaration in migrations.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    def ready(self) -> bool:
        try:
            with self.connect() as connection:
                return connection.execute("SELECT 1").fetchone()[0] == 1
        except sqlite3.Error:
            return False

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        try:
            with self.connect() as connection:
                connection.execute(sql, params)
        except sqlite3.Error as error:
            raise DatabaseError("SQLite write failed.") from error

    def execute_rowcount(self, sql: str, params: tuple[Any, ...]) -> int:
        try:
            with self.connect() as connection:
                cursor = connection.execute(sql, params)
                return cursor.rowcount
        except sqlite3.Error as error:
            raise DatabaseError("SQLite write failed.") from error

    def query_one(self, sql: str, params: tuple[Any, ...]) -> sqlite3.Row | None:
        try:
            with self.connect() as connection:
                return connection.execute(sql, params).fetchone()
        except sqlite3.Error as error:
            raise DatabaseError("SQLite read failed.") from error

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        try:
            with self.connect() as connection:
                return connection.execute(sql, params).fetchall()
        except sqlite3.Error as error:
            raise DatabaseError("SQLite read failed.") from error
