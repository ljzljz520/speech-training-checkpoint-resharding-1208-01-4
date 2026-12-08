"""Tests for the cross-version voice-over sign-off guarantees.

Run from the workspace root:
    python3 -m unittest tests.test_signoff -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox import config as C
from sandbox.audio import read_wav
from sandbox.signoff import (
    SignoffError,
    SignoffStore,
    format_timecode,
    parse_timecode,
    sample_to_timecode,
    timecode_to_sample,
)
from sandbox.signoff_protocol import (
    _percentile,
    _seed_store,
    _sign_all,
    run_signoff_acceptance,
)


class TestTimecode(unittest.TestCase):
    def test_parse_and_format_roundtrip(self):
        for tc in ("00:00:00:00", "00:01:02:13", "01:02:03:24"):
            self.assertEqual(format_timecode(parse_timecode(tc)), tc)

    def test_bad_timecode_rejected(self):
        for bad in ("1:2:3", "00:60:00:00", "00:00:00:25", "abc"):
            with self.assertRaises(SignoffError):
                parse_timecode(bad)

    def test_sample_roundtrip_within_one_frame(self):
        # At 7.5 ips the tape inch mapping is linear and reversible.
        for sample in (0, 800, 12345, 80000):
            tc = sample_to_timecode(sample, 7.5)
            back = timecode_to_sample(tc, 7.5)
            self.assertLessEqual(abs(back - sample), C.SAMPLE_RATE // 25 + 1)

    def test_unknown_speed_rejected(self):
        with self.assertRaises(SignoffError):
            timecode_to_sample("00:00:01:00", None)  # type: ignore[arg-type]
        with self.assertRaises(SignoffError):
            timecode_to_sample("00:00:01:00", "not-a-speed")


class TestSheetImport(unittest.TestCase):
    def setUp(self):
        self.store = _seed_store(tempfile.mkdtemp(prefix="signoff_t_"))

    def test_normal_sheets_convert_to_samples(self):
        rows = self.store.list_cues()
        converted = [r for r in rows if not r["pending"]]
        self.assertEqual(len(converted), C.SIGNOFF_TARGET)
        for r in converted:
            self.assertIsNotNone(r["in_sample"])
            self.assertGreater(r["out_sample"], r["in_sample"])

    def test_missing_speed_stays_pending_and_visible(self):
        pending = self.store.pending_cues()
        self.assertGreaterEqual(len(pending), 2)
        for p in pending:
            self.assertTrue(p["pending"])
            self.assertIsNone(p["in_sample"])
            self.assertIn("待核", p["reason"])
        # Pending sheet itself is flagged in the sheet listing.
        sheets = {s["sheet_id"]: s for s in self.store.list_sheets()}
        self.assertEqual(sheets["tape_sheet_pending"]["status"], "待核")

    def test_pending_cue_cannot_be_signed(self):
        p = self.store.pending_cues()[0]
        take = self.store.list_takes()[0]
        with self.assertRaises(SignoffError):
            self.store.add_marker("mk_x", take["take_id"], 0, 800)
            self.store.sign_off("so_x", p["sheet_id"], p["cue_id"],
                                take["take_id"], "mk_x")
        self.assertNotIn("so_x", self.store.signoffs)


class TestSignOff(unittest.TestCase):
    def setUp(self):
        self.store = _seed_store(tempfile.mkdtemp(prefix="signoff_t_"))
        self.records = _sign_all(self.store)

    def test_forty_eight_signoffs_mix_versions_and_speakers(self):
        self.assertEqual(len(self.records), C.SIGNOFF_TARGET)
        self.assertEqual(len({r["version"] for r in self.records}), C.N_VERSIONS)
        self.assertGreaterEqual(len({r["speaker"] for r in self.records}), 4)

    def test_reopen_restores_identity_and_segment(self):
        for rec in self.records:
            again = self.store.reopen(rec["signoff_id"])
            for key in ("version", "speaker", "take_id", "marker_id",
                        "start_sample", "end_sample", "sheet_id", "cue_id"):
                self.assertEqual(again[key], rec[key], f"{rec['signoff_id']}.{key}")

    def test_clip_edges_within_one_sample(self):
        for rec in self.records:
            verdict = self.store.verify_clip_edges(rec["signoff_id"])
            self.assertTrue(verdict["within_one_sample"], verdict)
            self.assertTrue(verdict["length_exact"])
            self.assertEqual(verdict["head_position_diff"], 0)
            self.assertEqual(verdict["tail_position_diff"], 0)

    def test_clip_is_audible_pcm_slice(self):
        rec = self.records[0]
        sr_src, src = read_wav(rec["source_wav"])
        sr_clip, clip = read_wav(rec["clip_wav"])
        self.assertEqual(sr_src, sr_clip)
        self.assertEqual(len(clip), rec["end_sample"] - rec["start_sample"])
        max_level = max(abs(a - b) for a, b in zip(
            clip, src[rec["start_sample"]:rec["end_sample"]])) * 32768.0
        self.assertLessEqual(max_level, C.SAMPLE_MATCH_TOL)

    def test_sealed_clip_cannot_rebind(self):
        rec = self.records[0]
        before, _ = self.store.clip_bytes(rec["signoff_id"])
        with self.assertRaises(SignoffError):
            self.store.sign_off(rec["signoff_id"], rec["sheet_id"],
                                rec["cue_id"], rec["take_id"], rec["marker_id"])
        after, _ = self.store.clip_bytes(rec["signoff_id"])
        self.assertEqual(before, after)
        # A newly added marker never moves the sealed segment.
        self.store.add_marker("mk_late", rec["take_id"],
                              rec["start_sample"] + 5, rec["end_sample"] + 5)
        again = self.store.reopen(rec["signoff_id"])
        self.assertEqual(again["marker_id"], rec["marker_id"])
        self.assertEqual(again["start_sample"], rec["start_sample"])
        self.assertEqual(again["end_sample"], rec["end_sample"])

    def test_marker_bounds_validated(self):
        take = self.store.list_takes()[0]
        with self.assertRaises(SignoffError):
            self.store.add_marker("bad", take["take_id"], 100, 50)
        _, samples = self.store.take_samples(take["take_id"])
        with self.assertRaises(SignoffError):
            self.store.add_marker("bad2", take["take_id"], 0, len(samples) + 10)


class TestFourLaneSwitch(unittest.TestCase):
    def setUp(self):
        self.store = _seed_store(tempfile.mkdtemp(prefix="signoff_t_"))

    def test_concurrent_switch_p95_under_budget(self):
        versions = self.store.versions()
        lanes = [f"L{i}" for i in range(4)]
        latencies: list[float] = []
        barrier = threading.Barrier(4)

        def worker(lane: str) -> None:
            barrier.wait()
            for r in range(32):
                t0 = __import__("time").perf_counter()
                out = self.store.switch_lane(lane, versions[r % C.N_VERSIONS])
                latencies.append((__import__("time").perf_counter() - t0) * 1000.0)
                self.assertEqual(out["version"], versions[r % C.N_VERSIONS])

        threads = [threading.Thread(target=worker, args=(ln,)) for ln in lanes]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(len(latencies), 128)
        self.assertLess(_percentile(latencies, 0.95), C.SIGNOFF_SWITCH_LIMIT_MS)

    def test_unknown_lane_and_version_rejected(self):
        with self.assertRaises(SignoffError):
            self.store.switch_lane("L9", "v0")
        with self.assertRaises(SignoffError):
            self.store.switch_lane("L0", "v99")


class TestPersistence(unittest.TestCase):
    def test_state_reloads_from_disk(self):
        d = tempfile.mkdtemp(prefix="signoff_p_")
        store = _seed_store(d)
        records = _sign_all(store)
        store.switch_lane("L0", "v3")
        store.flush()
        reloaded = SignoffStore(base_dir=d)
        self.assertEqual(len(reloaded.signoffs), len(records))
        self.assertEqual(reloaded.lane_state()["L0"], "v3")
        rec = records[0]
        again = reloaded.reopen(rec["signoff_id"])
        self.assertEqual(again["version"], rec["version"])
        self.assertEqual(again["speaker"], rec["speaker"])
        self.assertEqual(again["start_sample"], rec["start_sample"])
        self.assertTrue(os.path.isfile(again["clip_wav"]))
        self.assertEqual(len(reloaded.pending_cues()),
                         len(store.pending_cues()))


class TestFullAcceptance(unittest.TestCase):
    def test_acceptance_report_passes(self):
        report = run_signoff_acceptance(
            base_dir=tempfile.mkdtemp(prefix="signoff_acc_"))
        self.assertTrue(report["passed"],
                        [c["name"] for c in report["checks"] if not c["ok"]])
        self.assertEqual(report["signoff_count"], C.SIGNOFF_TARGET)
        self.assertLess(report["switch_p95_ms"], C.SIGNOFF_SWITCH_LIMIT_MS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
