"""Public service facade for cold-title prior fallback and OOD rejection."""

from __future__ import annotations

import sqlite3
from typing import Any, Sequence

from book_rec_features.catalog_version_shim.contracts import ActiveViewState
from book_rec_features.cold_title_fallback.calibration_store import ViewCalibrationStore
from book_rec_features.cold_title_fallback.contracts import (
    CalibrationPair,
    CalibrationSummary,
    ColdFallbackConfig,
    ColdTitleCandidate,
    FallbackDecision,
)
from book_rec_features.cold_title_fallback.prior_calibrator import ColdTitlePriorEngine
from book_rec_features.core.reading_wal_db import ReadingWalDB


class ColdTitleFallbackService:
    """Aligns cold-book priors and OOD anomaly rejection to the active feature view."""

    def __init__(
        self,
        config: ColdFallbackConfig | None = None,
        db: ReadingWalDB | None = None,
    ) -> None:
        self.config = config or ColdFallbackConfig()
        self._engine = ColdTitlePriorEngine(self.config)
        self._store = ViewCalibrationStore(db) if db is not None else None
        self._calibration_view_id: str | None = None

    def calibrate(
        self,
        raw_pairs: Sequence[CalibrationPair | dict[str, Any]],
        view_id: str | None = None,
        persist: bool = True,
    ) -> CalibrationSummary:
        """Fit temperature scaling on held-out logit/label pairs."""
        typed = [
            item if isinstance(item, CalibrationPair) else CalibrationPair.from_dict(item)
            for item in raw_pairs
        ]
        summary = self._engine.fit_calibration(typed)
        self._calibration_view_id = view_id
        if persist and view_id is not None:
            self.persist_calibration(view_id)
        return summary

    def is_calibrated_for(self, view_id: str) -> bool:
        """Return True when the in-memory calibration already serves view_id."""
        return (
            self._calibration_view_id == view_id
            and self._engine.calibration_summary is not None
        )

    def persist_calibration(self, view_id: str) -> None:
        """Persist the in-memory calibration state for view_id in its own transaction."""
        if self._store is None:
            return
        self._store.save_state(view_id=view_id, state=self._engine.export_calibration())
        self._calibration_view_id = view_id

    def persist_calibration_txn(self, conn: sqlite3.Connection, view_id: str) -> None:
        """Persist the calibration state inside an external atomic batch transaction."""
        if self._store is None:
            return
        self._store.save_state_txn(conn, view_id=view_id, state=self._engine.export_calibration())
        self._calibration_view_id = view_id

    def restore_calibration_for_view(self, view_id: str) -> CalibrationSummary | None:
        """Restore the persisted calibration state bound to view_id, if any."""
        if self._store is None:
            return None
        state = self._store.load_state(view_id)
        if state is None:
            return None
        try:
            summary = self._engine.restore_calibration(state)
        except (KeyError, TypeError, ValueError):
            return None
        self._calibration_view_id = view_id
        return summary

    def bind_priors(
        self,
        genre_counts: dict[str, tuple[int, int]],
        author_counts: dict[str, tuple[int, int]],
        global_prior: float,
    ) -> None:
        """Load historical empirical-Bayes prior counts for author and genre fallback tiers."""
        self._engine.load_priors(
            genre_counts=genre_counts,
            author_counts=author_counts,
            global_prior=global_prior,
        )

    def evaluate_candidate(
        self,
        candidate: ColdTitleCandidate | dict[str, Any],
        active_view: ActiveViewState,
        reader_has_history: bool = True,
    ) -> FallbackDecision:
        """Evaluate cold-start fallback tier and OOD gating aligned to active_view."""
        typed = (
            candidate
            if isinstance(candidate, ColdTitleCandidate)
            else ColdTitleCandidate.from_dict(candidate, reader_has_history=reader_has_history)
        )
        return self._engine.evaluate(
            candidate=typed,
            view_id=active_view.active_view_id,
            schema_digest=active_view.schema_digest,
            schema_version=active_view.schema_version,
        )

    @property
    def temperature(self) -> float:
        return self._engine.temperature

    @property
    def calibration_summary(self) -> CalibrationSummary | None:
        return self._engine.calibration_summary
