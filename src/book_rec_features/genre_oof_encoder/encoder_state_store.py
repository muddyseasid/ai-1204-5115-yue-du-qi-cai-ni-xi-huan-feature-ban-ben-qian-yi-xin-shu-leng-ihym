"""SQLite WAL persistence for per-view fitted encoder state snapshots."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from book_rec_features.core.reading_wal_db import ReadingWalDB


class ViewEncoderStateStore:
    """Persists fitted OOF encoder states keyed by feature view id.

    the snapshot lets a restarted process reuse the exact encoding tables bound
    to the active view instead of refitting on empty tables, and the save path
    accepts an external transaction connection so that packaging, pointer
    commits, and cache eviction commit in one atomic batch.
    """

    def __init__(self, db: ReadingWalDB) -> None:
        self.db = db

    def save_state_txn(
        self,
        conn: sqlite3.Connection,
        *,
        view_id: str,
        schema_digest: str,
        encoder_digest: str,
        train_count: int,
        state: dict[str, Any],
        now_ts: float | None = None,
    ) -> None:
        """Upsert the encoder snapshot inside an existing WAL transaction."""
        now = float(now_ts) if now_ts is not None else time.time()
        conn.execute(
            """
            INSERT INTO view_encoder_states (
                view_id, schema_digest, encoder_digest, train_count, state_json, updated_at_ts
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(view_id) DO UPDATE SET
                schema_digest = excluded.schema_digest,
                encoder_digest = excluded.encoder_digest,
                train_count = excluded.train_count,
                state_json = excluded.state_json,
                updated_at_ts = excluded.updated_at_ts;
            """,
            (
                view_id,
                schema_digest,
                encoder_digest,
                int(train_count),
                json.dumps(state, ensure_ascii=False, sort_keys=True),
                now,
            ),
        )

    def save_state(
        self,
        *,
        view_id: str,
        schema_digest: str,
        encoder_digest: str,
        train_count: int,
        state: dict[str, Any],
        now_ts: float | None = None,
    ) -> None:
        """Upsert the encoder snapshot in its own WAL transaction."""
        with self.db.transaction() as conn:
            self.save_state_txn(
                conn,
                view_id=view_id,
                schema_digest=schema_digest,
                encoder_digest=encoder_digest,
                train_count=train_count,
                state=state,
                now_ts=now_ts,
            )

    def load_state(self, view_id: str) -> dict[str, Any] | None:
        """Load the persisted encoder snapshot for view_id, or None if absent."""
        with self.db.readonly() as conn:
            row = conn.execute(
                "SELECT state_json FROM view_encoder_states WHERE view_id = ?;",
                (view_id,),
            ).fetchone()
        if row is None:
            return None
        parsed = json.loads(row["state_json"])
        if not isinstance(parsed, dict):
            return None
        return parsed
