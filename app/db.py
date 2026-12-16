"""Async SQLite job store for Sift."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import aiosqlite

DEFAULT_DB_PATH = Path("sift.db")


class JobStatus(str, Enum):
    """Lifecycle states for a routing job."""

    PENDING = "pending"
    PROCESSING = "processing"
    ROUTED = "routed"
    NEEDS_REVIEW = "needs_review"
    REVIEWED = "reviewed"
    FAILED = "failed"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    data = dict(row)
    probs_raw = data.get("probabilities_json")
    data["probabilities"] = json.loads(probs_raw) if probs_raw is not None else None
    is_urgent_raw = data.get("is_urgent")
    data["is_urgent"] = None if is_urgent_raw is None else bool(is_urgent_raw)
    return data


class Database:
    """Async SQLite persistence layer for routing jobs and human reviews."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self._db_target: str | Path = (
            ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        )
        self.db_path: Path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not initialized. Call init() first.")
        return self._conn

    async def init(self) -> None:
        """Open the SQLite connection, configure pragmas, and ensure schema exists."""
        if self._conn is not None:
            return
        if isinstance(self._db_target, Path):
            self._db_target.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._db_target)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                status TEXT NOT NULL,
                category TEXT,
                human_label TEXT,
                confidence REAL,
                margin REAL,
                is_urgent INTEGER,
                action TEXT,
                reason TEXT,
                probabilities_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_jobs_status_created_at
            ON jobs (status, created_at)
            """
        )
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def enqueue_job(self, text: str) -> str:
        """Insert a new pending job and return its generated ID."""
        conn = self._require_conn()
        job_id = str(uuid.uuid4())
        now = _utc_now()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO jobs (id, text, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, text, JobStatus.PENDING.value, now, now),
            )
            await conn.commit()
        return job_id

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job by ID, or None if it does not exist."""
        conn = self._require_conn()
        async with conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)) as cursor:
            row = await cursor.fetchone()
        return _row_to_dict(row) if row is not None else None

    async def claim_pending_jobs(self, limit: int = 8) -> list[dict[str, Any]]:
        """Atomically claim up to `limit` oldest pending jobs for processing."""
        if limit <= 0:
            return []
        conn = self._require_conn()
        now = _utc_now()
        async with self._lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    """
                    SELECT id FROM jobs
                    WHERE status = ?
                    ORDER BY created_at ASC, rowid ASC
                    LIMIT ?
                    """,
                    (JobStatus.PENDING.value, limit),
                ) as cursor:
                    rows = await cursor.fetchall()

                job_ids = [row["id"] for row in rows]
                if not job_ids:
                    await conn.commit()
                    return []

                placeholders = ",".join("?" for _ in job_ids)
                await conn.execute(
                    f"""
                    UPDATE jobs
                    SET status = ?, updated_at = ?
                    WHERE id IN ({placeholders})
                    """,
                    [JobStatus.PROCESSING.value, now, *job_ids],
                )
                async with conn.execute(
                    f"SELECT * FROM jobs WHERE id IN ({placeholders})",
                    job_ids,
                ) as cursor:
                    updated_rows = await cursor.fetchall()
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

        by_id = {row["id"]: _row_to_dict(row) for row in updated_rows}
        return [by_id[job_id] for job_id in job_ids if job_id in by_id]

    async def update_job_decision(
        self,
        job_id: str,
        *,
        status: JobStatus | str,
        category: str | None = None,
        confidence: float | None = None,
        margin: float | None = None,
        is_urgent: bool | None = None,
        action: str | None = None,
        reason: str | None = None,
        probabilities: dict[str, float] | None = None,
    ) -> None:
        """Persist the routing decision or failure state for a job."""
        conn = self._require_conn()
        status_val = status.value if isinstance(status, JobStatus) else str(status)
        is_urgent_val = None if is_urgent is None else int(is_urgent)
        probs_json = None if probabilities is None else json.dumps(probabilities)
        now = _utc_now()
        async with self._lock:
            await conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    category = ?,
                    confidence = ?,
                    margin = ?,
                    is_urgent = ?,
                    action = ?,
                    reason = ?,
                    probabilities_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status_val,
                    category,
                    confidence,
                    margin,
                    is_urgent_val,
                    action,
                    reason,
                    probs_json,
                    now,
                    job_id,
                ),
            )
            await conn.commit()

    async def list_reviews(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """List jobs awaiting human review, ordered oldest first."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM jobs
            WHERE status = ?
            ORDER BY created_at ASC, rowid ASC
            LIMIT ? OFFSET ?
            """,
            (JobStatus.NEEDS_REVIEW.value, limit, offset),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_dict(row) for row in rows]

    async def label_review(self, job_id: str, human_label: str) -> dict[str, Any] | None:
        """Record a human label for a job and mark it as reviewed."""
        conn = self._require_conn()
        now = _utc_now()
        async with self._lock:
            cursor = await conn.execute(
                """
                UPDATE jobs
                SET human_label = ?,
                    status = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (human_label, JobStatus.REVIEWED.value, now, job_id),
            )
            await conn.commit()
            if cursor.rowcount == 0:
                return None
        return await self.get_job(job_id)

    async def iter_export_jsonl(self) -> AsyncIterator[str]:
        """Yield Kev-compatible fine-tuning JSONL lines for all reviewed jobs."""
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT * FROM jobs
            WHERE status = ?
            ORDER BY updated_at ASC, created_at ASC, rowid ASC
            """,
            (JobStatus.REVIEWED.value,),
        ) as cursor:
            async for row in cursor:
                job = _row_to_dict(row)
                record = {
                    "id": job["id"],
                    "state": job["text"],
                    "label": job["human_label"],
                    "predicted_category": job["category"],
                    "confidence": job["confidence"],
                    "margin": job["margin"],
                    "is_urgent": job["is_urgent"],
                    "probabilities": job["probabilities"],
                }
                yield json.dumps(record) + "\n"
