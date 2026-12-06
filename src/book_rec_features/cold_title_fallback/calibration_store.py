"""SQLite WAL persistence for per-view temperature calibration state."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from book_rec_features.core.reading_wal_db import ReadingWalDB


class ViewCalibrationStore:
    """Persists temperature-scaling calibration state keyed by feature view id.

    the calibrated temperature feeds every cold-start score, so it must survive
    restarts alongside the encoder tables for identical inputs to keep identical
    scores; the save path accepts an external transaction connection to commit
    atomically with the packaging batch.
    """

    def __init__(self, db: ReadingWalDB) -> None:
        self.db = db

    def save_state_txn(
        self,
        conn: sqlite3.Connection,
        *,
        view_id: str,
        state: dict[str, Any],
        now_ts: float | None = None,
    ) -> None:
        """Upsert the calibration snapshot inside an existing WAL transaction."""
        now = float(now_ts) if now_ts is not None else time.time()
        conn.execute(
            """
            INSERT INTO view_calibration_states (
                view_id, temperature, state_json, updated_at_ts
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(view_id) DO UPDATE SET
                temperature = excluded.temperature,
                state_json = excluded.state_json,
                updated_at_ts = excluded.updated_at_ts;
            """,
            (
                view_id,
                float(state["temperature"]),
                json.dumps(state, ensure_ascii=False, sort_keys=True),
                now,
            ),
        )

    def save_state(
        self,
        *,
        view_id: str,
        state: dict[str, Any],
        now_ts: float | None = None,
    ) -> None:
        """Upsert the calibration snapshot in its own WAL transaction."""
        with self.db.transaction() as conn:
            self.save_state_txn(conn, view_id=view_id, state=state, now_ts=now_ts)

    def load_state(self, view_id: str) -> dict[str, Any] | None:
        """Load the persisted calibration snapshot for view_id, or None if absent."""
        with self.db.readonly() as conn:
            row = conn.execute(
                "SELECT state_json FROM view_calibration_states WHERE view_id = ?;",
                (view_id,),
            ).fetchone()
        if row is None:
            return None
        parsed = json.loads(row["state_json"])
        if not isinstance(parsed, dict):
            return None
        return parsed
