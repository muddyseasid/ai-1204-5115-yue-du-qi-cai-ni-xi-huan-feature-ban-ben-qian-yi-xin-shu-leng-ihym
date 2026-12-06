"""Out-of-Fold leak-free target encoding and Welford single-pass standardization."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

from book_rec_features.core.reading_wal_db import canonical_digest, parse_utc_timestamp
from book_rec_features.genre_oof_encoder.contracts import (
    EncodedFeatureRow,
    OofEncoderConfig,
    OofFitSummary,
    TrainingInteraction,
    WelfordStat,
)


class WelfordAccumulator:
    """Single-pass Welford online mean/variance estimator resistant to  cancellation."""

    def __init__(self, eps: float = 1e-8) -> None:
        self._eps = max(float(eps), 1e-15)
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0

    def update(self, value: float) -> None:
        """Ingest one finite scalar observation."""
        if not math.isfinite(value):
            return
        self._count += 1
        delta = value - self._mean
        self._mean += delta / float(self._count)
        delta2 = value - self._mean
        self._m2 += delta * delta2

    def update_many(self, values: Sequence[float]) -> None:
        """Ingest a sequence of scalar values."""
        for value in values:
            self.update(value)

    def finalize(self) -> WelfordStat:
        """Finalize population variance and safe stddev with eps strictly inside sqrt()."""
        if self._count <= 0:
            return WelfordStat(
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                stddev=math.sqrt(self._eps),
                zero_variance_flag=True,
            )
        variance = max(0.0, self._m2 / float(self._count))
        zero_var = variance <= 1e-15
        stddev = math.sqrt(variance + self._eps)
        return WelfordStat(
            count=self._count,
            mean=self._mean,
            m2=self._m2,
            variance=variance,
            stddev=stddev,
            zero_variance_flag=zero_var,
        )

    @staticmethod
    def standardize(value: float, stat: WelfordStat, eps: float = 1e-8) -> float:
        """Standardize scalar value using WelfordStat without zero-variance division blowup."""
        if not math.isfinite(value) or stat.count == 0 or stat.zero_variance_flag:
            return 0.0
        denom = math.sqrt(max(0.0, stat.variance) + max(eps, 1e-15))
        return round((value - stat.mean) / denom, 8)


def assign_deterministic_fold(interaction_id: str, n_folds: int, seed: int) -> int:
    """Map an interaction ID deterministically into [0, n_folds - 1]."""
    raw = f"{seed}:{interaction_id}".encode("utf-8")
    digest_int = int(hashlib.sha256(raw).hexdigest()[:12], 16)
    return digest_int % max(2, n_folds)


def _smoothed_rate(pos: int, cnt: int, prior: float, weight: float, min_support: int) -> float:
    """Compute M-estimate empirical Bayes smoothed target encoding."""
    if cnt < min_support:
        return round(prior, 8)
    safe_weight = max(0.0, weight)
    denom = float(cnt) + safe_weight
    if denom <= 0.0:
        return round(prior, 8)
    return round((float(pos) + safe_weight * prior) / denom, 8)


class GenreOofEncoderEngine:
    """Fits causal, leak-free Out-of-Fold target encoders and Welford numeric scalers."""

    def __init__(self, config: OofEncoderConfig | None = None) -> None:
        self.config = config or OofEncoderConfig()
        self._genre_counts: dict[str, tuple[int, int]] = {}
        self._author_counts: dict[str, tuple[int, int]] = {}
        self._sub_counts: dict[str, tuple[int, int]] = {}
        self._global_prior: float = self.config.default_global_ctr
        self._vel_stat: WelfordStat = WelfordAccumulator(self.config.welford_eps).finalize()
        self._min_stat: WelfordStat = WelfordAccumulator(self.config.welford_eps).finalize()
        self._view_id: str = "unassigned"
        self._schema_digest: str = ""
        self._encoder_digest: str = ""
        self._fitted: bool = False
        self._fit_meta: dict[str, Any] = {
            "train_count": 0,
            "excluded_future_count": 0,
            "cutoff_ts": None,
            "fold_counts": {},
            "zero_variance_columns": [],
        }

    @property
    def encoder_digest(self) -> str:
        return self._encoder_digest

    @property
    def fitted(self) -> bool:
        return self._fitted

    def is_fitted_for(self, view_id: str, schema_digest: str) -> bool:
        """Return True when in-memory fit already matches the requested view contract."""
        return (
            self._fitted
            and self._view_id == view_id
            and self._schema_digest == schema_digest
        )

    def fit_oof(
        self,
        interactions: Sequence[TrainingInteraction],
        view_id: str,
        schema_digest: str,
        cutoff_ts: str | float | None = None,
    ) -> tuple[dict[str, EncodedFeatureRow], OofFitSummary]:
        """Fit causal encoders on events <= cutoff_ts and emit strictly Out-of-Fold rows.

        future events (> cutoff_ts) are excluded before any statistic
        is computed, and each training interaction's encoding uses exclusively other folds.
        """
        cutoff_epoch = parse_utc_timestamp(cutoff_ts) if cutoff_ts is not None else None
        eligible: list[TrainingInteraction] = []
        excluded_future = 0
        for row in interactions:
            ev_epoch = parse_utc_timestamp(row.event_ts)
            if cutoff_epoch is not None and ev_epoch > cutoff_epoch:
                excluded_future += 1
                continue
            eligible.append(row)

        fold_buckets: dict[int, list[TrainingInteraction]] = {
            idx: [] for idx in range(self.config.n_folds)
        }
        for row in eligible:
            fold = assign_deterministic_fold(
                row.interaction_id, self.config.n_folds, self.config.random_seed
            )
            fold_buckets[fold].append(row)

        # Fit full causal inference tables on eligible historical rows only
        total_pos = sum(r.label for r in eligible)
        total_cnt = len(eligible)
        self._global_prior = (
            float(total_pos) / float(total_cnt) if total_cnt > 0 else self.config.default_global_ctr
        )

        self._genre_counts = {}
        self._author_counts = {}
        self._sub_counts = {}
        vel_acc = WelfordAccumulator(self.config.welford_eps)
        min_acc = WelfordAccumulator(self.config.welford_eps)

        for row in eligible:
            g_pos, g_cnt = self._genre_counts.get(row.genre, (0, 0))
            self._genre_counts[row.genre] = (g_pos + row.label, g_cnt + 1)

            a_pos, a_cnt = self._author_counts.get(row.author_id, (0, 0))
            self._author_counts[row.author_id] = (a_pos + row.label, a_cnt + 1)

            sub_key = f"{row.genre}:{row.subgenre}"
            s_pos, s_cnt = self._sub_counts.get(sub_key, (0, 0))
            self._sub_counts[sub_key] = (s_pos + row.label, s_cnt + 1)

            vel_acc.update(row.chapter_velocity)
            min_acc.update(row.session_minutes)

        self._vel_stat = vel_acc.finalize()
        self._min_stat = min_acc.finalize()
        self._view_id = view_id
        self._schema_digest = schema_digest
        self._encoder_digest = canonical_digest(
            {
                "view_id": view_id,
                "schema_digest": schema_digest,
                "config": self.config.to_dict(),
                "global_prior": round(self._global_prior, 8),
                "genre_counts": sorted(self._genre_counts.items()),
                "author_counts": sorted(self._author_counts.items()),
                "sub_counts": sorted(self._sub_counts.items()),
                "vel_stat": self._vel_stat.to_dict(),
                "min_stat": self._min_stat.to_dict(),
            }
        )
        self._fitted = True

        # Produce strictly Out-of-Fold encoded rows for each eligible training record
        oof_rows: dict[str, EncodedFeatureRow] = {}
        for fold_id, held_out_rows in fold_buckets.items():
            if not held_out_rows:
                continue
            train_other = [
                item
                for other_fold, bucket in fold_buckets.items()
                if other_fold != fold_id
                for item in bucket
            ]
            other_cnt = len(train_other)
            other_prior = (
                float(sum(item.label for item in train_other)) / float(other_cnt)
                if other_cnt > 0
                else self.config.default_global_ctr
            )
            f_genre: dict[str, tuple[int, int]] = {}
            f_author: dict[str, tuple[int, int]] = {}
            f_sub: dict[str, tuple[int, int]] = {}
            f_vel = WelfordAccumulator(self.config.welford_eps)
            f_min = WelfordAccumulator(self.config.welford_eps)
            for item in train_other:
                gp, gc = f_genre.get(item.genre, (0, 0))
                f_genre[item.genre] = (gp + item.label, gc + 1)
                ap, ac = f_author.get(item.author_id, (0, 0))
                f_author[item.author_id] = (ap + item.label, ac + 1)
                sk = f"{item.genre}:{item.subgenre}"
                sp, sc = f_sub.get(sk, (0, 0))
                f_sub[sk] = (sp + item.label, sc + 1)
                f_vel.update(item.chapter_velocity)
                f_min.update(item.session_minutes)

            f_vel_stat = f_vel.finalize()
            f_min_stat = f_min.finalize()
            for item in held_out_rows:
                gp, gc = f_genre.get(item.genre, (0, 0))
                ap, ac = f_author.get(item.author_id, (0, 0))
                sp, sc = f_sub.get(f"{item.genre}:{item.subgenre}", (0, 0))
                oof_rows[item.interaction_id] = EncodedFeatureRow(
                    genre_oof_ctr=_smoothed_rate(
                        gp, gc, other_prior, self.config.smoothing_prior_weight, self.config.min_category_support
                    ),
                    author_oof_ctr=_smoothed_rate(
                        ap, ac, other_prior, self.config.smoothing_prior_weight, self.config.min_category_support
                    ),
                    genre_sub_oof_ctr=_smoothed_rate(
                        sp, sc, other_prior, self.config.smoothing_prior_weight, self.config.min_category_support
                    ),
                    norm_chapter_velocity=WelfordAccumulator.standardize(
                        item.chapter_velocity, f_vel_stat, self.config.welford_eps
                    ),
                    norm_session_minutes=WelfordAccumulator.standardize(
                        item.session_minutes, f_min_stat, self.config.welford_eps
                    ),
                    view_id=view_id,
                    schema_digest=schema_digest,
                    encoder_digest=self._encoder_digest,
                )

        zero_var_cols = tuple(
            col
            for col, stat in (
                ("chapter_velocity", self._vel_stat),
                ("session_minutes", self._min_stat),
            )
            if stat.zero_variance_flag
        )
        fold_counts = {fid: len(rows) for fid, rows in fold_buckets.items()}
        self._fit_meta = {
            "train_count": total_cnt,
            "excluded_future_count": excluded_future,
            "cutoff_ts": cutoff_epoch,
            "fold_counts": dict(fold_counts),
            "zero_variance_columns": list(zero_var_cols),
        }
        summary = OofFitSummary(
            view_id=view_id,
            schema_digest=schema_digest,
            encoder_digest=self._encoder_digest,
            train_count=total_cnt,
            excluded_future_count=excluded_future,
            cutoff_ts=cutoff_epoch,
            global_prior=self._global_prior,
            fold_counts=fold_counts,
            numeric_stats={
                "chapter_velocity": self._vel_stat,
                "session_minutes": self._min_stat,
            },
            zero_variance_columns=zero_var_cols,
        )
        return oof_rows, summary

    def transform_candidate(
        self,
        genre: str,
        subgenre: str,
        author_id: str,
        chapter_velocity: float,
        session_minutes: float,
    ) -> EncodedFeatureRow:
        """Transform an online candidate book using causal historical statistics."""
        if not self._fitted:
            raise RuntimeError("GenreOofEncoderEngine must be fitted before transform_candidate")
        norm_genre = genre.strip().lower() or "unknown"
        norm_sub = subgenre.strip().lower() or "general"
        norm_author = author_id.strip() or "unknown"

        gp, gc = self._genre_counts.get(norm_genre, (0, 0))
        ap, ac = self._author_counts.get(norm_author, (0, 0))
        sp, sc = self._sub_counts.get(f"{norm_genre}:{norm_sub}", (0, 0))
        return EncodedFeatureRow(
            genre_oof_ctr=_smoothed_rate(
                gp, gc, self._global_prior, self.config.smoothing_prior_weight, self.config.min_category_support
            ),
            author_oof_ctr=_smoothed_rate(
                ap, ac, self._global_prior, self.config.smoothing_prior_weight, self.config.min_category_support
            ),
            genre_sub_oof_ctr=_smoothed_rate(
                sp, sc, self._global_prior, self.config.smoothing_prior_weight, self.config.min_category_support
            ),
            norm_chapter_velocity=WelfordAccumulator.standardize(
                chapter_velocity, self._vel_stat, self.config.welford_eps
            ),
            norm_session_minutes=WelfordAccumulator.standardize(
                session_minutes, self._min_stat, self.config.welford_eps
            ),
            view_id=self._view_id,
            schema_digest=self._schema_digest,
            encoder_digest=self._encoder_digest,
        )

    def category_priors(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Expose fitted positive/total counts for downstream empirical-Bayes priors."""
        return {
            "genre": dict(self._genre_counts),
            "author": dict(self._author_counts),
            "subgenre": dict(self._sub_counts),
        }

    @staticmethod
    def _stat_to_state(stat: WelfordStat) -> dict[str, Any]:
        """Serialize WelfordStat with exact floats (no rounding) for stable restore."""
        return {
            "count": stat.count,
            "mean": stat.mean,
            "m2": stat.m2,
            "variance": stat.variance,
            "stddev": stat.stddev,
            "zero_variance_flag": stat.zero_variance_flag,
        }

    @staticmethod
    def _stat_from_state(raw: dict[str, Any]) -> WelfordStat:
        return WelfordStat(
            count=int(raw["count"]),
            mean=float(raw["mean"]),
            m2=float(raw["m2"]),
            variance=float(raw["variance"]),
            stddev=float(raw["stddev"]),
            zero_variance_flag=bool(raw["zero_variance_flag"]),
        )

    def export_state(self) -> dict[str, Any]:
        """Export the exact fitted encoder state for per-view WAL persistence.

        all floats are serialized unrounded so that a restored engine reproduces
        bit-identical scores for identical inputs after a process restart.
        """
        if not self._fitted:
            raise RuntimeError("GenreOofEncoderEngine must be fitted before export_state")
        return {
            "view_id": self._view_id,
            "schema_digest": self._schema_digest,
            "encoder_digest": self._encoder_digest,
            "global_prior": self._global_prior,
            "genre_counts": [[k, p, c] for k, (p, c) in sorted(self._genre_counts.items())],
            "author_counts": [[k, p, c] for k, (p, c) in sorted(self._author_counts.items())],
            "sub_counts": [[k, p, c] for k, (p, c) in sorted(self._sub_counts.items())],
            "vel_stat": self._stat_to_state(self._vel_stat),
            "min_stat": self._stat_to_state(self._min_stat),
            "config": self.config.to_dict(),
            "fit_meta": {
                "train_count": int(self._fit_meta.get("train_count", 0)),
                "excluded_future_count": int(self._fit_meta.get("excluded_future_count", 0)),
                "cutoff_ts": self._fit_meta.get("cutoff_ts"),
                "fold_counts": {str(k): int(v) for k, v in self._fit_meta.get("fold_counts", {}).items()},
                "zero_variance_columns": list(self._fit_meta.get("zero_variance_columns", [])),
            },
        }

    def restore_state(self, state: dict[str, Any]) -> OofFitSummary:
        """Restore a previously exported encoder state and rebuild its fit summary.

        refuses states fitted under a different encoder config: mixing restored
        count tables with a new smoothing/fold config would silently shift scores.
        """
        stored_config = state.get("config") or {}
        if stored_config != self.config.to_dict():
            raise ValueError("Persisted encoder state config mismatch; refusing to restore")
        self._genre_counts = {
            str(k): (int(p), int(c)) for k, p, c in state.get("genre_counts", [])
        }
        self._author_counts = {
            str(k): (int(p), int(c)) for k, p, c in state.get("author_counts", [])
        }
        self._sub_counts = {
            str(k): (int(p), int(c)) for k, p, c in state.get("sub_counts", [])
        }
        self._global_prior = float(state["global_prior"])
        self._vel_stat = self._stat_from_state(state["vel_stat"])
        self._min_stat = self._stat_from_state(state["min_stat"])
        self._view_id = str(state["view_id"])
        self._schema_digest = str(state["schema_digest"])
        self._encoder_digest = str(state["encoder_digest"])
        meta = state.get("fit_meta") or {}
        self._fit_meta = {
            "train_count": int(meta.get("train_count", 0)),
            "excluded_future_count": int(meta.get("excluded_future_count", 0)),
            "cutoff_ts": meta.get("cutoff_ts"),
            "fold_counts": {int(k): int(v) for k, v in (meta.get("fold_counts") or {}).items()},
            "zero_variance_columns": [str(c) for c in (meta.get("zero_variance_columns") or [])],
        }
        self._fitted = True
        return OofFitSummary(
            view_id=self._view_id,
            schema_digest=self._schema_digest,
            encoder_digest=self._encoder_digest,
            train_count=self._fit_meta["train_count"],
            excluded_future_count=self._fit_meta["excluded_future_count"],
            cutoff_ts=self._fit_meta["cutoff_ts"],
            global_prior=self._global_prior,
            fold_counts=dict(self._fit_meta["fold_counts"]),
            numeric_stats={
                "chapter_velocity": self._vel_stat,
                "session_minutes": self._min_stat,
            },
            zero_variance_columns=tuple(self._fit_meta["zero_variance_columns"]),
        )
