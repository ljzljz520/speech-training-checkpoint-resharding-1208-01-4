"""Tests for the pronunciation sandbox guarantees.

Run from the workspace root:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox import config as C
from sandbox.audio import Lcg, render_sentence, write_wav, read_wav
from sandbox.checkpoint import read_checkpoint, write_checkpoint
from sandbox.corpus import Corpus, build_corpus
from sandbox.features import extract_features
from sandbox.model import MLP, predict, predict_proba
from sandbox.trainer import DualLaneTrainer


class TestModelGeometry(unittest.TestCase):
    def test_param_count_is_exactly_200000(self):
        model = MLP(seed=1)
        self.assertEqual(model.param_count(), 200_000)
        self.assertEqual(C.MODEL_PARAMS, 200_000)
        self.assertEqual(C.FEATURE_DIM, 195)

    def test_forward_shapes_and_softmax(self):
        model = MLP(seed=2)
        x = [0.01] * C.FEATURE_DIM
        probs = predict_proba(model, x)
        self.assertEqual(len(probs), C.N_CLASSES)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        idx, _ = predict(model, x)
        self.assertIn(idx, range(C.N_CLASSES))

    def test_initialization_is_deterministic(self):
        a = MLP(seed=42).flat_params()
        b = MLP(seed=42).flat_params()
        self.assertEqual(a, b)
        c = MLP(seed=43).flat_params()
        self.assertNotEqual(a, c)


class TestAudioFeatures(unittest.TestCase):
    def test_wav_roundtrip(self):
        samples = [0.1 * ((i % 7) - 3) / 3 for i in range(8000)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.wav")
            write_wav(path, samples)
            sr, back = read_wav(path)
            self.assertEqual(sr, C.SAMPLE_RATE)
            self.assertEqual(len(back), len(samples))
            self.assertLess(max(abs(a - b) for a, b in zip(samples, back)), 0.002)

    def test_vowel_formants_recovered(self):
        from sandbox.audio import FORMANTS
        for vowel in C.VOWELS:
            samples = render_sentence([(vowel, 0.7, 1.0)], seed=100 + C.VOWELS.index(vowel))
            feats = extract_features(samples)
            self.assertEqual(len(feats), C.FEATURE_DIM)
            f1 = feats[168] * 4000
            f2 = feats[169] * 4000
            t1, t2 = FORMANTS[vowel][0], FORMANTS[vowel][1]
            self.assertAlmostEqual(f1, t1, delta=max(120, t1 * 0.22),
                                   msg=f"{vowel} F1 {f1:.0f} vs {t1}")
            self.assertAlmostEqual(f2, t2, delta=max(180, t2 * 0.25),
                                   msg=f"{vowel} F2 {f2:.0f} vs {t2}")


class TestCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_corpus(force=False)
        cls.corpus = Corpus.load()

    def test_corpus_sizes_and_order(self):
        self.assertEqual(len(self.corpus.split_ids("train_short")), 80)
        self.assertEqual(len(self.corpus.split_ids("train_long")), 80)
        self.assertEqual(len(self.corpus.split_ids("eval")), 20)
        for split in ("train_short", "train_long"):
            rows = self.corpus.rows(split)
            self.assertEqual(len(rows), 80)
            # Every 8-recording chunk must mix at least four vowels.
            for k in range(10):
                labels = {y for _, _, y in rows[k * 8:(k + 1) * 8]}
                self.assertGreaterEqual(len(labels), 4, f"{split} chunk {k} too homogeneous")

    def test_features_finite_and_normalizable(self):
        for rid in self.corpus.split_ids("eval")[:5]:
            x = self.corpus.normalized(rid)
            self.assertEqual(len(x), C.FEATURE_DIM)
            self.assertTrue(all(v == v and abs(v) < 1e6 for v in x))


class TestCheckpointResumeEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_corpus(force=False)
        cls.corpus = Corpus.load()

    def _ckpt_dir(self):
        d = tempfile.mkdtemp(prefix="sandbox_ckpt_")
        return os.path.join(d, "step2")

    def test_plain_resume_is_bitwise_identical(self):
        ref = DualLaneTrainer(self.corpus)
        ref.run_updates(4)
        ref_params = ref.model.flat_params()

        staged = DualLaneTrainer(self.corpus)
        staged.run_updates(2)
        path = self._ckpt_dir()
        staged.save(path)

        resumed = DualLaneTrainer.load(self.corpus, path)
        self.assertEqual(resumed.step, 2)
        self.assertEqual(resumed.total_processed, 32)
        resumed.run_updates(2)
        diff = max(abs(a - b) for a, b in zip(ref_params, resumed.model.flat_params()))
        self.assertEqual(diff, 0.0)
        self.assertEqual(resumed.total_processed, ref.total_processed)

    def test_swap_resume_matches_within_tolerance(self):
        ref = DualLaneTrainer(self.corpus)
        ref.run_updates(4)
        ref_params = ref.model.flat_params()

        staged = DualLaneTrainer(self.corpus)
        staged.run_updates(2)
        path = self._ckpt_dir()
        staged.save(path)

        resumed = DualLaneTrainer.load(self.corpus, path)
        resumed.swap_assignment()
        self.assertEqual(resumed.assignment, {"A": "train_long", "B": "train_short"})
        resumed.run_updates(2)
        diff = max(abs(a - b) for a, b in zip(ref_params, resumed.model.flat_params()))
        self.assertLessEqual(diff, 1e-4)
        self.assertEqual(resumed.total_processed, ref.total_processed)
        # Coverage stays complete: each corpus consumed exactly 4 chunks x 8.
        self.assertEqual(resumed.cursors, {"A": 32, "B": 32})

    def test_repeated_recovery_does_not_advance_steps(self):
        trainer = DualLaneTrainer(self.corpus)
        trainer.run_updates(C.SAVE_AT_UPDATE)
        path = self._ckpt_dir()
        trainer.save(path)
        for _ in range(3):
            cp = read_checkpoint(path)
            self.assertEqual(cp.meta["step"], C.SAVE_AT_UPDATE)
            again = DualLaneTrainer.load(self.corpus, path)
            self.assertEqual(again.step, C.SAVE_AT_UPDATE)
            self.assertEqual(again.total_processed, 112)
        # Checkpoint files are intact and loadable for prediction.
        cp = read_checkpoint(path)
        model = MLP(seed=C.SEED)
        model.set_flat_params(cp.params)
        rid = self.corpus.split_ids("eval")[0]
        idx, probs = predict(model, self.corpus.normalized(rid))
        self.assertIn(idx, range(5))
        self.assertGreater(probs[idx], 0.0)

    def test_checkpoint_binary_roundtrip(self):
        model = MLP(seed=7)
        from sandbox.model import AdamState
        opt = AdamState.fresh()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ck")
            write_checkpoint(path, meta={"step": 1, "assignment": {"A": "train_short", "B": "train_long"},
                                        "cursors": {"A": 8, "B": 8}, "total_processed": 16,
                                        "curve": []}, model=model, opt=opt)
            cp = read_checkpoint(path)
            self.assertEqual(len(cp.params), C.MODEL_PARAMS)
            self.assertEqual(len(cp.adam_m), C.MODEL_PARAMS)
            self.assertEqual(len(cp.adam_v), C.MODEL_PARAMS)
            self.assertEqual(cp.params, model.flat_params())


if __name__ == "__main__":
    unittest.main(verbosity=2)
