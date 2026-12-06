"""Integration tests for per-view encoder state persistence, reuse, and atomic batch updates."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from book_rec_features.cli import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_NORMAL_DATA_PATH,
    ReaderFeaturePipeline,
)


class TestEncoderStatePersistence(unittest.TestCase):
    """Verify restart reuse, score stability, atomic batch commit, and failure retention."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_enc_state_")
        self.tmp_dir = Path(self._tmp.name)
        self.catalog_data = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        self.normal_data = json.loads(DEFAULT_NORMAL_DATA_PATH.read_text(encoding="utf-8"))
        self.db_path = self.tmp_dir / "state.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _boot_pipeline(self) -> ReaderFeaturePipeline:
        pipe = ReaderFeaturePipeline(db_path=self.db_path)
        pipe.bootstrap_catalog(self.catalog_data, default_view_id="fv_reader_rank_v2")
        return pipe

    def _payload_without_samples(self) -> dict:
        return {
            k: v
            for k, v in self.normal_data.items()
            if k not in ("training_interactions", "calibration_pairs")
        }

    def test_restart_without_new_samples_reuses_view_encoding_data(self) -> None:
        """After restart with no new samples, encoding data is reused per active view."""
        pipe1 = self._boot_pipeline()
        r1 = pipe1.pack_features(self.normal_data, batch_id="run_1")
        digest_v1 = r1["oof_summary"]["encoder_digest"]
        self.assertEqual(pipe1.db.table_counts()["view_encoder_states"], 1)
        self.assertEqual(pipe1.db.table_counts()["view_calibration_states"], 1)

        # simulate restart: brand-new pipeline objects over the same WAL db
        pipe2 = self._boot_pipeline()
        r2 = pipe2.pack_features(self._payload_without_samples(), batch_id="run_2")

        self.assertEqual(r2["oof_summary"]["encoder_digest"], digest_v1)
        self.assertEqual(r2["oof_summary"]["train_count"], r1["oof_summary"]["train_count"])
        self.assertEqual(
            r2["calibration_summary"]["optimal_temperature"],
            r1["calibration_summary"]["optimal_temperature"],
        )
        # identical inputs -> bit-identical scores and full cache reuse
        vec1 = {p["book_id"]: p["feature_vector"] for p in r1["packages"]}
        vec2 = {p["book_id"]: p["feature_vector"] for p in r2["packages"]}
        self.assertEqual(vec1, vec2)
        self.assertEqual(
            r2["ledger_summary"]["conservation_audit"]["cache_hits"],
            len(self.normal_data["candidates"]),
        )

    def test_evaluation_entry_replays_packaging_cold_start_scores(self) -> None:
        """The evaluation entry reads view encoding data and replays packaging scores."""
        pipe1 = self._boot_pipeline()
        r1 = pipe1.pack_features(self.normal_data, batch_id="run_1")
        pack_map = {p["book_id"]: p for p in r1["packages"]}

        # restart, then evaluate the same candidates through the serving state
        pipe2 = self._boot_pipeline()
        active, fit_summary, cal_summary = pipe2.ensure_serving_state()
        self.assertEqual(fit_summary.encoder_digest, r1["oof_summary"]["encoder_digest"])
        self.assertGreater(cal_summary.pair_count, 0)

        for cand in self.normal_data["candidates"]:
            decision = pipe2.fallback_svc.evaluate_candidate(
                cand, active_view=active, reader_has_history=True
            )
            pkg = pack_map[cand["book_id"]]
            self.assertEqual(pkg["fallback_tier"], decision.fallback_tier.value)
            self.assertAlmostEqual(
                pkg["feature_map"]["cold_prior_score"], decision.cold_prior_score, places=8
            )
            self.assertAlmostEqual(
                pkg["feature_map"]["calibrated_finish_prob"],
                decision.calibrated_finish_prob,
                places=8,
            )

    def test_new_samples_update_packaging_and_cache_in_same_batch(self) -> None:
        """New samples atomically update encoder state, pointer, and cache; old cache dropped."""
        pipe = self._boot_pipeline()
        r1 = pipe.pack_features(self.normal_data, batch_id="run_1")
        digest_v1 = r1["oof_summary"]["encoder_digest"]

        new_payload = dict(self.normal_data)
        extra = [
            dict(row, interaction_id=f"tr_extra_{k}", label=k % 2, genre="history", author_id="au_new")
            for k, row in enumerate(self.normal_data["training_interactions"][:4])
        ]
        new_payload["training_interactions"] = self.normal_data["training_interactions"] + extra
        r2 = pipe.pack_features(new_payload, batch_id="run_2")
        digest_v2 = r2["oof_summary"]["encoder_digest"]

        self.assertNotEqual(digest_v1, digest_v2)
        # old cache entries evicted in the same batch, then rebuilt under the new digest
        self.assertEqual(
            r2["cache_eviction"]["evicted_count"], len(self.normal_data["candidates"])
        )
        active = pipe.catalog_svc.get_active_view()
        assert active is not None
        self.assertEqual(active.encoder_digest, digest_v2)
        counts = pipe.db.table_counts()
        self.assertEqual(counts["feature_digest_entries"], len(self.normal_data["candidates"]))
        self.assertEqual(counts["view_encoder_states"], 1)

        # persisted snapshot now serves the new version after a restart
        pipe2 = self._boot_pipeline()
        r3 = pipe2.pack_features(self._payload_without_samples(), batch_id="run_3")
        self.assertEqual(r3["oof_summary"]["encoder_digest"], digest_v2)

    def test_failed_fit_retains_previous_persisted_version(self) -> None:
        """A failing batch keeps the previous encoder state, pointer, cache, and memory."""
        pipe = self._boot_pipeline()
        r1 = pipe.pack_features(self.normal_data, batch_id="run_1")
        digest_v1 = r1["oof_summary"]["encoder_digest"]
        cache_before = pipe.db.table_counts()["feature_digest_entries"]

        bad_payload = dict(self.normal_data)
        bad_payload["training_interactions"] = [
            dict(self.normal_data["training_interactions"][0], event_ts="not-a-timestamp")
        ]
        with self.assertRaises(ValueError):
            pipe.pack_features(bad_payload, batch_id="run_bad")

        active = pipe.catalog_svc.get_active_view()
        assert active is not None
        self.assertEqual(active.encoder_digest, digest_v1)
        self.assertEqual(pipe.db.table_counts()["feature_digest_entries"], cache_before)
        # in-memory encoder rolled back to the persisted previous version
        self.assertEqual(pipe.encoder_svc.encoder_digest, digest_v1)

        # next restart still reproduces the previous version's scores
        pipe2 = self._boot_pipeline()
        r2 = pipe2.pack_features(self._payload_without_samples(), batch_id="run_2")
        self.assertEqual(r2["oof_summary"]["encoder_digest"], digest_v1)
        vec1 = {p["book_id"]: p["feature_vector"] for p in r1["packages"]}
        vec2 = {p["book_id"]: p["feature_vector"] for p in r2["packages"]}
        self.assertEqual(vec1, vec2)

    def test_view_switch_restores_each_views_own_encoding_data(self) -> None:
        """Switching views restores each view's own persisted encoding data."""
        pipe = self._boot_pipeline()
        r_v2 = pipe.pack_features(self.normal_data, batch_id="run_v2")
        digest_v2 = r_v2["oof_summary"]["encoder_digest"]

        rev = r_v2["active_view"]["revision_no"]
        pipe.migrate_active_view("fv_reader_rank_v3", expected_revision=rev)
        payload_v3 = dict(self.normal_data)
        payload_v3["active_view_id"] = "fv_reader_rank_v3"
        r_v3 = pipe.pack_features(payload_v3, batch_id="run_v3")
        digest_v3 = r_v3["oof_summary"]["encoder_digest"]
        self.assertNotEqual(digest_v2, digest_v3)
        self.assertEqual(pipe.db.table_counts()["view_encoder_states"], 2)

        # restart and switch back to v2: its own encoding data is restored
        pipe2 = self._boot_pipeline()
        active = pipe2.catalog_svc.get_active_view()
        assert active is not None
        pipe2.migrate_active_view("fv_reader_rank_v2", expected_revision=active.revision_no)
        r_back = pipe2.pack_features(self._payload_without_samples(), batch_id="run_back")
        self.assertEqual(r_back["oof_summary"]["encoder_digest"], digest_v2)
        self.assertEqual(len(r_back["packages"][0]["feature_vector"]), 12)


if __name__ == "__main__":
    unittest.main()
