"""Public service facade for causal OOF target encoding and Welford scaling."""

from __future__ import annotations

import sqlite3
from typing import Any, Sequence

from book_rec_features.catalog_version_shim.contracts import ActiveViewState
from book_rec_features.core.reading_wal_db import ReadingWalDB
from book_rec_features.genre_oof_encoder.contracts import (
    EncodedFeatureRow,
    OofEncoderConfig,
    OofFitSummary,
    TrainingInteraction,
)
from book_rec_features.genre_oof_encoder.encoder_state_store import ViewEncoderStateStore
from book_rec_features.genre_oof_encoder.oof_welford import GenreOofEncoderEngine


class GenreOofEncoderService:
    """Coordinates leak-free OOF target encoding bound to an active feature-view contract."""

    def __init__(
        self,
        config: OofEncoderConfig | None = None,
        db: ReadingWalDB | None = None,
    ) -> None:
        self.config = config or OofEncoderConfig()
        self._engine = GenreOofEncoderEngine(self.config)
        self._store = ViewEncoderStateStore(db) if db is not None else None
        self._last_summary: OofFitSummary | None = None

    def fit_for_view(
        self,
        raw_interactions: Sequence[TrainingInteraction | dict[str, Any]],
        active_view: ActiveViewState,
        cutoff_ts: str | float | None = None,
        persist: bool = True,
    ) -> tuple[dict[str, EncodedFeatureRow], OofFitSummary]:
        """Fit OOF encoders bound to active_view.active_view_id and schema_digest."""
        typed = [
            item if isinstance(item, TrainingInteraction) else TrainingInteraction.from_dict(item)
            for item in raw_interactions
        ]
        oof_rows, summary = self._engine.fit_oof(
            interactions=typed,
            view_id=active_view.active_view_id,
            schema_digest=active_view.schema_digest,
            cutoff_ts=cutoff_ts,
        )
        self._last_summary = summary
        if persist:
            self.persist_fit_state(active_view=active_view, summary=summary)
        return oof_rows, summary

    def is_fitted_for(self, active_view: ActiveViewState) -> bool:
        """Return True when the in-memory fit already serves the active view contract."""
        return self._engine.is_fitted_for(active_view.active_view_id, active_view.schema_digest)

    def persist_fit_state(
        self,
        active_view: ActiveViewState,
        summary: OofFitSummary | None = None,
    ) -> None:
        """Persist the in-memory fitted state for the active view in its own transaction."""
        if self._store is None:
            return
        effective = summary or self._last_summary
        self._store.save_state(
            view_id=active_view.active_view_id,
            schema_digest=active_view.schema_digest,
            encoder_digest=self._engine.encoder_digest,
            train_count=effective.train_count if effective is not None else 0,
            state=self._engine.export_state(),
        )

    def persist_fit_state_txn(
        self,
        conn: sqlite3.Connection,
        active_view: ActiveViewState,
        summary: OofFitSummary | None = None,
    ) -> None:
        """Persist the fitted state inside an external atomic batch transaction."""
        if self._store is None:
            return
        effective = summary or self._last_summary
        self._store.save_state_txn(
            conn,
            view_id=active_view.active_view_id,
            schema_digest=active_view.schema_digest,
            encoder_digest=self._engine.encoder_digest,
            train_count=effective.train_count if effective is not None else 0,
            state=self._engine.export_state(),
        )

    def restore_for_view(self, active_view: ActiveViewState) -> OofFitSummary | None:
        """Restore the persisted encoder state bound to the active view, if any.

        returns None when no snapshot exists, the snapshot belongs to another
        schema contract, or its encoder config no longer matches; the in-memory
        engine is left untouched in those cases.
        """
        if self._store is None:
            return None
        state = self._store.load_state(active_view.active_view_id)
        if state is None:
            return None
        if str(state.get("schema_digest", "")) != active_view.schema_digest:
            return None
        try:
            summary = self._engine.restore_state(state)
        except (KeyError, TypeError, ValueError):
            return None
        self._last_summary = summary
        return summary

    def encode_candidate(
        self,
        genre: str,
        subgenre: str,
        author_id: str,
        chapter_velocity: float,
        session_minutes: float,
    ) -> EncodedFeatureRow:
        """Encode one candidate book using the fitted causal tables and Welford scalers."""
        return self._engine.transform_candidate(
            genre=genre,
            subgenre=subgenre,
            author_id=author_id,
            chapter_velocity=chapter_velocity,
            session_minutes=session_minutes,
        )

    @property
    def encoder_digest(self) -> str:
        return self._engine.encoder_digest

    @property
    def last_summary(self) -> OofFitSummary | None:
        return self._last_summary

    def export_prior_counts(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Return historical positive/total counts per genre and author."""
        return self._engine.category_priors()
