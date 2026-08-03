from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL, source_file_name TEXT,
 source_artifact_id TEXT, origin_type TEXT NOT NULL DEFAULT 'uploadedImage',
 prompt TEXT NOT NULL, initial_prompt TEXT, iteration_prompt TEXT NOT NULL DEFAULT '',
 model TEXT NOT NULL,
 requested_iterations INTEGER NOT NULL, completed_iterations INTEGER NOT NULL,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT, total_latency_ms INTEGER,
 resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto', quality TEXT NOT NULL DEFAULT 'medium',
 output_format TEXT NOT NULL DEFAULT 'png', pricing_version TEXT,
 estimated_cost_micro_usd INTEGER NOT NULL DEFAULT 0, estimated_budget_micro_usd INTEGER,
 stop_requested_at TEXT, stop_reason TEXT, stopped_at TEXT,
 lineage_id TEXT NOT NULL, parent_run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
 branch_source_artifact_id TEXT, branch_source_run_id_snapshot TEXT,
 branch_source_run_name_snapshot TEXT, branch_source_step_index INTEGER,
 branch_source_frame_label TEXT, branched_at TEXT,
 candidate_batch_id_snapshot TEXT, candidate_id_snapshot TEXT,
 candidate_ordinal_snapshot INTEGER, candidate_source_label TEXT,
 size_mode TEXT NOT NULL DEFAULT 'auto', width INTEGER, height INTEGER,
 output_compression INTEGER, background TEXT NOT NULL DEFAULT 'auto',
 moderation TEXT NOT NULL DEFAULT 'auto'
);
CREATE TABLE IF NOT EXISTS run_phases (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL, name TEXT NOT NULL, prompt TEXT NOT NULL,
 requested_steps INTEGER NOT NULL, start_step_index INTEGER NOT NULL,
 end_step_index INTEGER NOT NULL, completed_steps INTEGER NOT NULL DEFAULT 0,
 status TEXT NOT NULL DEFAULT 'planned', revision INTEGER NOT NULL DEFAULT 1,
 prompt_improvement_id TEXT, created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
 UNIQUE(run_id, ordinal), UNIQUE(run_id, start_step_index),
 CHECK(requested_steps > 0), CHECK(end_step_index >= start_step_index)
);
CREATE TABLE IF NOT EXISTS steps (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 step_index INTEGER NOT NULL, status TEXT NOT NULL, input_artifact_id TEXT,
 output_artifact_id TEXT, model TEXT NOT NULL, prompt_snapshot TEXT NOT NULL,
 operation TEXT NOT NULL DEFAULT 'edit',
 latency_ms INTEGER, retry_count INTEGER NOT NULL, error_code TEXT, error_message TEXT,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
 resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto', quality TEXT NOT NULL DEFAULT 'medium',
 output_format TEXT NOT NULL DEFAULT 'png', provider_request_id TEXT,
 input_text_tokens INTEGER, cached_input_text_tokens INTEGER, input_image_tokens INTEGER,
 cached_input_image_tokens INTEGER, output_image_tokens INTEGER, total_tokens INTEGER,
 estimated_cost_micro_usd INTEGER, cost_basis TEXT, pricing_version TEXT,
 cost_complete INTEGER NOT NULL DEFAULT 0, size_mode TEXT NOT NULL DEFAULT 'auto',
 width INTEGER, height INTEGER, output_compression INTEGER,
 background TEXT NOT NULL DEFAULT 'auto', moderation TEXT NOT NULL DEFAULT 'auto',
 phase_id TEXT REFERENCES run_phases(id) ON DELETE RESTRICT, phase_step_index INTEGER,
 phase_name_snapshot TEXT, phase_ordinal_snapshot INTEGER,
 execution_mode TEXT NOT NULL DEFAULT 'single', candidate_batch_id TEXT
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
CREATE TABLE IF NOT EXISTS candidate_batches (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 phase_id TEXT NOT NULL REFERENCES run_phases(id) ON DELETE RESTRICT,
 target_step_id TEXT NOT NULL REFERENCES steps(id) ON DELETE CASCADE,
 target_step_index INTEGER NOT NULL, phase_step_index INTEGER NOT NULL,
 source_artifact_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE RESTRICT,
 source_run_name_snapshot TEXT NOT NULL, source_frame_label TEXT NOT NULL,
 source_width INTEGER NOT NULL, source_height INTEGER NOT NULL,
 source_media_type TEXT NOT NULL, lineage_id_snapshot TEXT NOT NULL,
 phase_name_snapshot TEXT NOT NULL, phase_ordinal_snapshot INTEGER NOT NULL,
 operation TEXT NOT NULL, prompt_snapshot TEXT NOT NULL, settings_json TEXT NOT NULL,
 settings_schema_version TEXT NOT NULL, model TEXT NOT NULL,
 candidate_count INTEGER NOT NULL, status TEXT NOT NULL, selected_candidate_id TEXT,
 completed_candidates INTEGER NOT NULL DEFAULT 0, failed_candidates INTEGER NOT NULL DEFAULT 0,
 estimated_cost_micro_usd INTEGER, observed_cost_micro_usd INTEGER NOT NULL DEFAULT 0,
 pricing_version TEXT, previous_run_status TEXT NOT NULL, cancel_requested_at TEXT,
 created_at TEXT NOT NULL, started_at TEXT, ready_at TEXT, resolved_at TEXT,
 completed_at TEXT, error_code TEXT, error_message TEXT,
 CHECK(candidate_count BETWEEN 2 AND 4), CHECK(operation = 'edit')
);
CREATE TABLE IF NOT EXISTS candidates (
 id TEXT PRIMARY KEY, batch_id TEXT NOT NULL REFERENCES candidate_batches(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL, status TEXT NOT NULL,
 artifact_id TEXT REFERENCES artifacts(id) ON DELETE SET NULL, latency_ms INTEGER,
 retry_count INTEGER NOT NULL DEFAULT 0, provider_request_id TEXT, resolved_model TEXT,
 input_text_tokens INTEGER, cached_input_text_tokens INTEGER, input_image_tokens INTEGER,
 cached_input_image_tokens INTEGER, output_image_tokens INTEGER, total_tokens INTEGER,
 estimated_cost_micro_usd INTEGER, cost_basis TEXT, pricing_version TEXT,
 cost_complete INTEGER NOT NULL DEFAULT 0, error_code TEXT, error_message TEXT,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT, selected_at TEXT,
 UNIQUE(batch_id, ordinal), CHECK(ordinal BETWEEN 1 AND 4)
);
CREATE TABLE IF NOT EXISTS candidate_attempts (
 id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
 attempt_number INTEGER NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
 completed_at TEXT, latency_ms INTEGER, provider_request_id TEXT,
 provider_status_code INTEGER, error_code TEXT, error_message TEXT,
 retry_delay_ms INTEGER, retry_reason TEXT, UNIQUE(candidate_id, attempt_number)
);
CREATE TABLE IF NOT EXISTS prompt_improvements (
 id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(id) ON DELETE CASCADE,
 phase_id TEXT REFERENCES run_phases(id) ON DELETE SET NULL,
 purpose TEXT NOT NULL, style TEXT NOT NULL, original_prompt TEXT NOT NULL,
 improved_prompt TEXT, accepted_prompt TEXT, result_json TEXT,
 context_artifact_id TEXT REFERENCES artifacts(id) ON DELETE SET NULL,
 included_image_context INTEGER NOT NULL DEFAULT 0, model TEXT NOT NULL,
 resolved_model TEXT, template_version TEXT NOT NULL, provider_request_id TEXT,
 input_tokens INTEGER, cached_input_tokens INTEGER, image_input_tokens INTEGER,
 output_tokens INTEGER, reasoning_tokens INTEGER, total_tokens INTEGER,
 estimated_cost_micro_usd INTEGER, pricing_version TEXT NOT NULL, latency_ms INTEGER,
 retry_count INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, disposition TEXT NOT NULL,
 refusal_message TEXT, error_code TEXT, error_message TEXT, mock INTEGER NOT NULL DEFAULT 0,
 created_at TEXT NOT NULL, accepted_at TEXT, rejected_at TEXT
);
CREATE TABLE IF NOT EXISTS comparisons (
 id TEXT PRIMARY KEY, artifact_a_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
 artifact_b_id TEXT NOT NULL REFERENCES artifacts(id) ON DELETE CASCADE,
 metric_version TEXT NOT NULL, normalization_version TEXT NOT NULL,
 normalized_width INTEGER NOT NULL, normalized_height INTEGER NOT NULL,
 ssim REAL NOT NULL, phash_distance INTEGER NOT NULL, phash_normalized REAL NOT NULL,
 color_distance REAL NOT NULL, edge_similarity REAL NOT NULL,
 mean_absolute_difference REAL NOT NULL, drift_index REAL NOT NULL, created_at TEXT NOT NULL,
 UNIQUE(artifact_a_id, artifact_b_id, metric_version, normalization_version)
);
CREATE TABLE IF NOT EXISTS local_jobs (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
 kind TEXT NOT NULL, status TEXT NOT NULL, total_items INTEGER NOT NULL,
 completed_items INTEGER NOT NULL DEFAULT 0, error_message TEXT, cancel_requested_at TEXT,
 created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
 lineage_id TEXT, export_id TEXT, progress_percent INTEGER NOT NULL DEFAULT 0,
 stage TEXT NOT NULL DEFAULT 'queued', message TEXT, error_code TEXT
);
CREATE TABLE IF NOT EXISTS exports (
 id TEXT PRIMARY KEY,
 source_run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
 lineage_id TEXT NOT NULL, source_run_name_snapshot TEXT NOT NULL,
 source_lineage_name_snapshot TEXT, scope TEXT NOT NULL, format TEXT NOT NULL,
 status TEXT NOT NULL, settings_json TEXT NOT NULL, settings_schema_version TEXT NOT NULL,
 sequence_projection_version TEXT NOT NULL, frame_count INTEGER NOT NULL,
 duration_ms INTEGER, output_storage_path TEXT, media_type TEXT, file_name TEXT,
 size_bytes INTEGER, width INTEGER, height INTEGER, codec TEXT,
 render_time_ms INTEGER, encode_time_ms INTEGER,
 error_code TEXT, error_message TEXT, created_at TEXT NOT NULL,
 started_at TEXT, completed_at TEXT
);
CREATE TABLE IF NOT EXISTS export_frames (
 export_id TEXT NOT NULL REFERENCES exports(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL, artifact_id TEXT REFERENCES artifacts(id) ON DELETE SET NULL,
 artifact_id_snapshot TEXT NOT NULL, run_id_snapshot TEXT NOT NULL,
 run_name_snapshot TEXT NOT NULL, lineage_id TEXT NOT NULL, step_index INTEGER,
 label TEXT NOT NULL, kind TEXT NOT NULL, operation TEXT, prompt_snapshot TEXT,
 width INTEGER NOT NULL, height INTEGER NOT NULL, media_type TEXT NOT NULL,
 branch_boundary_before INTEGER NOT NULL DEFAULT 0, branch_boundary_label TEXT,
 phase_id_snapshot TEXT, phase_name_snapshot TEXT, phase_ordinal_snapshot INTEGER,
 phase_step_index INTEGER, phase_boundary_before INTEGER NOT NULL DEFAULT 0,
 candidate_batch_id_snapshot TEXT, candidate_id_snapshot TEXT,
 candidate_ordinal_snapshot INTEGER, candidate_count_snapshot INTEGER,
 created_at TEXT NOT NULL, UNIQUE(export_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id);
CREATE INDEX IF NOT EXISTS idx_phases_run_ordinal ON run_phases(run_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_phases_run_status ON run_phases(run_id, status);
CREATE INDEX IF NOT EXISTS idx_phases_ranges
ON run_phases(run_id, start_step_index, end_step_index);
CREATE INDEX IF NOT EXISTS idx_prompt_improvements_run
ON prompt_improvements(run_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_steps_run_index ON steps(run_id, step_index);
CREATE INDEX IF NOT EXISTS idx_artifacts_run_id ON artifacts(run_id);
CREATE INDEX IF NOT EXISTS idx_jobs_run_id ON local_jobs(run_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_exports_created_at ON exports(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_exports_run_id ON exports(source_run_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_export_frames_export_id ON export_frames(export_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_attempts_step_id ON generation_attempts(step_id, attempt_number);
CREATE INDEX IF NOT EXISTS idx_candidate_batches_run_created
ON candidate_batches(run_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_candidate_batches_run_status
ON candidate_batches(run_id, status);
CREATE INDEX IF NOT EXISTS idx_candidate_batches_phase ON candidate_batches(phase_id);
CREATE INDEX IF NOT EXISTS idx_candidates_batch ON candidates(batch_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_candidate_attempts_candidate
ON candidate_attempts(candidate_id, attempt_number);
CREATE UNIQUE INDEX IF NOT EXISTS idx_candidate_batch_unresolved_step
ON candidate_batches(target_step_id)
WHERE status IN ('queued', 'running', 'awaitingSelection');
CREATE UNIQUE INDEX IF NOT EXISTS idx_candidate_batch_active_run
ON candidate_batches(run_id)
WHERE status IN ('queued', 'running', 'awaitingSelection');
"""

RUN_MIGRATIONS = {
    "origin_type": "TEXT NOT NULL DEFAULT 'uploadedImage'",
    "initial_prompt": "TEXT",
    "iteration_prompt": "TEXT NOT NULL DEFAULT ''",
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
    "lineage_id": "TEXT",
    "parent_run_id": "TEXT",
    "branch_source_artifact_id": "TEXT",
    "branch_source_run_id_snapshot": "TEXT",
    "branch_source_run_name_snapshot": "TEXT",
    "branch_source_step_index": "INTEGER",
    "branch_source_frame_label": "TEXT",
    "branched_at": "TEXT",
    "size_mode": "TEXT NOT NULL DEFAULT 'auto'",
    "width": "INTEGER",
    "height": "INTEGER",
    "output_compression": "INTEGER",
    "background": "TEXT NOT NULL DEFAULT 'auto'",
    "moderation": "TEXT NOT NULL DEFAULT 'auto'",
    "initial_prompt_improvement_id": "TEXT",
    "candidate_batch_id_snapshot": "TEXT",
    "candidate_id_snapshot": "TEXT",
    "candidate_ordinal_snapshot": "INTEGER",
    "candidate_source_label": "TEXT",
}

STEP_MIGRATIONS = {
    "operation": "TEXT NOT NULL DEFAULT 'edit'",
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
    "size_mode": "TEXT NOT NULL DEFAULT 'auto'",
    "width": "INTEGER",
    "height": "INTEGER",
    "output_compression": "INTEGER",
    "background": "TEXT NOT NULL DEFAULT 'auto'",
    "moderation": "TEXT NOT NULL DEFAULT 'auto'",
    "phase_id": "TEXT",
    "phase_step_index": "INTEGER",
    "phase_name_snapshot": "TEXT",
    "phase_ordinal_snapshot": "INTEGER",
    "execution_mode": "TEXT NOT NULL DEFAULT 'single'",
    "candidate_batch_id": "TEXT",
}

LOCAL_JOB_MIGRATIONS = {
    "lineage_id": "TEXT",
    "export_id": "TEXT",
    "progress_percent": "INTEGER NOT NULL DEFAULT 0",
    "stage": "TEXT NOT NULL DEFAULT 'queued'",
    "message": "TEXT",
    "error_code": "TEXT",
}

EXPORT_MIGRATIONS = {
    "render_time_ms": "INTEGER",
    "encode_time_ms": "INTEGER",
}

EXPORT_FRAME_MIGRATIONS = {
    "phase_id_snapshot": "TEXT",
    "phase_name_snapshot": "TEXT",
    "phase_ordinal_snapshot": "INTEGER",
    "phase_step_index": "INTEGER",
    "phase_boundary_before": "INTEGER NOT NULL DEFAULT 0",
    "candidate_batch_id_snapshot": "TEXT",
    "candidate_id_snapshot": "TEXT",
    "candidate_ordinal_snapshot": "INTEGER",
    "candidate_count_snapshot": "INTEGER",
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
            self._add_columns(connection, "local_jobs", LOCAL_JOB_MIGRATIONS)
            self._add_columns(connection, "exports", EXPORT_MIGRATIONS)
            self._add_columns(connection, "export_frames", EXPORT_FRAME_MIGRATIONS)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_export_id "
                "ON local_jobs(export_id, created_at DESC)"
            )
            connection.execute(
                "UPDATE local_jobs SET kind = 'driftAnalysis' WHERE kind = 'driftSeries'"
            )
            connection.execute(
                "UPDATE runs SET iteration_prompt = prompt WHERE iteration_prompt = ''"
            )
            connection.execute(
                "UPDATE runs SET origin_type = 'branch' WHERE parent_run_id IS NOT NULL"
            )
            rows = connection.execute(
                "SELECT id FROM runs WHERE lineage_id IS NULL OR lineage_id = ''"
            ).fetchall()
            for row in rows:
                connection.execute(
                    "UPDATE runs SET lineage_id = ? WHERE id = ?",
                    (f"lin_{row['id'][:24]}", row["id"]),
                )
            connection.commit()
            self._rebuild_for_nullable_sources(connection)
            # The legacy nullable-source rebuild replaces runs and steps. Reapply
            # additive migrations so newer columns survive that one-time upgrade.
            self._add_columns(connection, "runs", RUN_MIGRATIONS)
            self._add_columns(connection, "steps", STEP_MIGRATIONS)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_lineage_id ON runs(lineage_id, created_at)"
            )
            connection.execute("UPDATE runs SET status = 'draft' WHERE status = 'pending'")
            connection.execute("UPDATE steps SET status = 'queued' WHERE status = 'pending'")
            self._migrate_run_phases(connection)

    @staticmethod
    def _migrate_run_phases(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            """SELECT runs.* FROM runs
            WHERE NOT EXISTS (SELECT 1 FROM run_phases WHERE run_phases.run_id = runs.id)"""
        ).fetchall()
        for run in rows:
            generate_offset = 1 if run["origin_type"] == "textPrompt" else 0
            requested = max(0, run["requested_iterations"] - generate_offset)
            if requested == 0:
                continue
            start = 1 + generate_offset
            phase_id = f"phase_{run['id'][:24]}_1"
            completed = connection.execute(
                """SELECT COUNT(*) FROM steps WHERE run_id = ? AND operation = 'edit'
                AND status = 'completed'""",
                (run["id"],),
            ).fetchone()[0]
            has_failed = connection.execute(
                "SELECT 1 FROM steps WHERE run_id = ? AND operation = 'edit' AND status = 'failed'",
                (run["id"],),
            ).fetchone()
            if completed >= requested:
                status = "completed"
            elif has_failed:
                status = "failed"
            elif run["status"] in {"queued", "running"}:
                status = "active"
            elif completed or run["status"] == "canceled":
                status = "paused"
            else:
                status = "planned"
            started_at = run["started_at"] if status != "planned" else None
            completed_at = run["completed_at"] if status == "completed" else None
            connection.execute(
                """INSERT OR IGNORE INTO run_phases
                (id, run_id, ordinal, name, prompt, requested_steps, start_step_index,
                 end_step_index, completed_steps, status, revision, created_at, started_at,
                 completed_at)
                VALUES (?, ?, 1, 'Original phase', ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
                (
                    phase_id,
                    run["id"],
                    run["iteration_prompt"] or run["prompt"],
                    requested,
                    start,
                    start + requested - 1,
                    min(completed, requested),
                    status,
                    run["created_at"],
                    started_at,
                    completed_at,
                ),
            )
            connection.execute(
                """UPDATE steps SET phase_id = ?, phase_step_index = step_index - ? + 1,
                phase_name_snapshot = 'Original phase', phase_ordinal_snapshot = 1
                WHERE run_id = ? AND operation = 'edit' AND phase_id IS NULL""",
                (phase_id, start, run["id"]),
            )

    @staticmethod
    def _rebuild_for_nullable_sources(connection: sqlite3.Connection) -> None:
        run_columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(runs)")}
        step_columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(steps)")}
        if (
            not run_columns["source_artifact_id"]["notnull"]
            and not step_columns["input_artifact_id"]["notnull"]
        ):
            return

        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                """CREATE TABLE runs_v3 (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,
                source_file_name TEXT, source_artifact_id TEXT,
                origin_type TEXT NOT NULL DEFAULT 'uploadedImage', prompt TEXT NOT NULL,
                initial_prompt TEXT, iteration_prompt TEXT NOT NULL DEFAULT '', model TEXT NOT NULL,
                requested_iterations INTEGER NOT NULL, completed_iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT,
                total_latency_ms INTEGER, resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto',
                quality TEXT NOT NULL DEFAULT 'medium',
                output_format TEXT NOT NULL DEFAULT 'png', pricing_version TEXT,
                estimated_cost_micro_usd INTEGER NOT NULL DEFAULT 0,
                estimated_budget_micro_usd INTEGER,
                stop_requested_at TEXT, stop_reason TEXT, stopped_at TEXT, lineage_id TEXT NOT NULL,
                parent_run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
                branch_source_artifact_id TEXT,
                branch_source_run_id_snapshot TEXT, branch_source_run_name_snapshot TEXT,
                branch_source_step_index INTEGER, branch_source_frame_label TEXT, branched_at TEXT,
                size_mode TEXT NOT NULL DEFAULT 'auto', width INTEGER, height INTEGER,
                output_compression INTEGER, background TEXT NOT NULL DEFAULT 'auto',
                moderation TEXT NOT NULL DEFAULT 'auto', initial_prompt_improvement_id TEXT)"""
            )
            connection.execute(
                """CREATE TABLE steps_v3 (
                id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                step_index INTEGER NOT NULL, status TEXT NOT NULL, input_artifact_id TEXT,
                output_artifact_id TEXT, model TEXT NOT NULL, prompt_snapshot TEXT NOT NULL,
                operation TEXT NOT NULL DEFAULT 'edit', latency_ms INTEGER,
                retry_count INTEGER NOT NULL,
                error_code TEXT, error_message TEXT, created_at TEXT NOT NULL, started_at TEXT,
                completed_at TEXT, resolved_model TEXT, size TEXT NOT NULL DEFAULT 'auto',
                quality TEXT NOT NULL DEFAULT 'medium', output_format TEXT NOT NULL DEFAULT 'png',
                provider_request_id TEXT, input_text_tokens INTEGER,
                cached_input_text_tokens INTEGER, input_image_tokens INTEGER,
                cached_input_image_tokens INTEGER, output_image_tokens INTEGER,
                total_tokens INTEGER, estimated_cost_micro_usd INTEGER, cost_basis TEXT,
                pricing_version TEXT, cost_complete INTEGER NOT NULL DEFAULT 0,
                size_mode TEXT NOT NULL DEFAULT 'auto', width INTEGER, height INTEGER,
                output_compression INTEGER, background TEXT NOT NULL DEFAULT 'auto',
                moderation TEXT NOT NULL DEFAULT 'auto', phase_id TEXT,
                phase_step_index INTEGER, phase_name_snapshot TEXT,
                phase_ordinal_snapshot INTEGER)"""
            )
            for table in ("runs", "steps"):
                target = f"{table}_v3"
                names = [row["name"] for row in connection.execute(f"PRAGMA table_info({target})")]
                available = {
                    row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
                }
                common = [name for name in names if name in available]
                columns = ", ".join(common)
                connection.execute(
                    f"INSERT INTO {target} ({columns}) SELECT {columns} FROM {table}"
                )
            connection.execute("DROP TABLE steps")
            connection.execute("DROP TABLE runs")
            connection.execute("ALTER TABLE runs_v3 RENAME TO runs")
            connection.execute("ALTER TABLE steps_v3 RENAME TO steps")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.execute("PRAGMA foreign_keys = ON")
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise sqlite3.IntegrityError("Foreign key check failed after generation migration.")
        connection.executescript(
            """CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_runs_lineage_id ON runs(lineage_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_steps_run_index ON steps(run_id, step_index);"""
        )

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
