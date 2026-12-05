"""Small CPU runs verify persistence, continuation, and packed-sequence behavior."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src import training_lstm as training


class Monitor:
    def __init__(self):
        self.events = []
        self.updates = []

    def update(self, **fields):
        self.updates.append(fields)

    def event(self, kind, **fields):
        self.events.append((kind, fields))


class LSTMTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.frames_path = self.root / "frames.npz"
        rng = np.random.default_rng(41)
        self.frames = {f"clip{i}": rng.normal(size=(5 + i, 40)).astype(np.float16) for i in range(8)}
        np.savez(self.frames_path, **self.frames)
        self.train_ids = np.array([f"clip{i}" for i in range(6)])
        self.val_ids = np.array(["clip6", "clip7"])
        self.train_y = np.array([0, 1, 0, 1, 0, 1])
        self.val_y = np.array([0, 1])
        self.config = {"device": "cpu", "cpu_threads": 1, "batch_size": 2, "hidden": 4,
                       "layers": 2, "dropout": .2, "max_epochs": 2, "patience": 5,
                       "crop_min_seconds": .03, "crop_max_seconds": .06}
        self.monitor = Monitor()

    def run_training(self, directory="run", config=None, resume=False, identity="fixture-v1"):
        return training.train_lstm(self.frames_path, self.train_ids, self.train_y,
                                   self.val_ids, self.val_y, 2, config or self.config,
                                   self.root / directory, identity, self.monitor, resume=resume)

    def test_training_persists_portable_best_last_and_reload_probabilities(self):
        result = self.run_training()
        self.assertEqual(result["completed_epochs"], 2)
        self.assertGreaterEqual(result["best_epoch"], 1)
        saved = torch.load(result["last_checkpoint"], map_location="cpu", weights_only=False)
        self.assertEqual(saved["identity"], "fixture-v1")
        self.assertTrue(all(t.device.type == "cpu" for t in saved["model_state"].values()))
        self.assertIn("optimizer_state", saved)
        self.assertEqual(len(saved["history"]), 2)
        self.assertTrue(all(np.isfinite(row["val_loss"]) for row in saved["history"]))
        probs = training.predict_lstm(result["checkpoint"], self.frames_path, self.val_ids,
                                      device="cpu", batch_size=1, monitor=self.monitor)
        self.assertEqual(probs.shape, (2, 2))
        self.assertTrue(np.isfinite(probs).all())
        np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)
        self.assertEqual(sum(kind == "lstm_epoch" for kind, _ in self.monitor.events), 2)
        self.assertTrue(any(row.get("stage") == "BiLSTM: prediction" for row in self.monitor.updates))
        self.assertFalse(list((self.root / "run").glob("*.tmp")))

    def test_epoch_boundary_resume_matches_uninterrupted_training_including_rng(self):
        complete = self.run_training("complete")
        self.run_training("split", {**self.config, "max_epochs": 1})
        resumed = self.run_training("split", resume=True)
        a = torch.load(complete["last_checkpoint"], map_location="cpu", weights_only=False)
        b = torch.load(resumed["last_checkpoint"], map_location="cpu", weights_only=False)
        for key in a["model_state"]:
            torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0, atol=0)
        self.assertEqual(resumed["completed_epochs"], 2)
        self.assertTrue(any(kind == "lstm_resume" for kind, _ in self.monitor.events))

    def test_interrupt_first_epoch_resumes_from_initial_checkpoint(self):
        original = training.make_batch
        with patch.object(training, "make_batch", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_training("interrupted")
        saved = torch.load(self.root / "interrupted/last_lstm.pt", map_location="cpu", weights_only=False)
        self.assertEqual(saved["epoch"], 0)
        self.assertFalse((self.root / "interrupted/best_lstm.pt").exists())
        with patch.object(training, "make_batch", wraps=original):
            result = self.run_training("interrupted", resume=True)
        self.assertEqual(result["completed_epochs"], 2)

    def test_identity_configuration_and_existing_run_are_guarded(self):
        self.run_training()
        with self.assertRaisesRegex(ValueError, "already exist"):
            self.run_training()
        with self.assertRaisesRegex(ValueError, "different data"):
            self.run_training(resume=True, identity="another-dataset")
        with self.assertRaisesRegex(ValueError, "different data"):
            self.run_training(resume=True, config={**self.config, "learning_rate": .1})
        with self.assertRaisesRegex(ValueError, "below"):
            self.run_training(resume=True, config={**self.config, "max_epochs": 1})

    def test_resume_repairs_missing_best_from_authoritative_last_checkpoint(self):
        first = self.run_training()
        best_path = Path(first["checkpoint"])
        before = torch.load(best_path, map_location="cpu", weights_only=False)
        best_path.unlink()
        result = self.run_training(resume=True)
        restored = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
        for key in before["model_state"]:
            torch.testing.assert_close(before["model_state"][key], restored["model_state"][key], rtol=0, atol=0)

    def test_preloaded_and_lazy_frames_produce_identical_normalized_batches(self):
        memory = training.FrameStore(self.frames_path, self.train_ids, "memory")
        lazy = training.FrameStore(self.frames_path, self.train_ids, "lazy")
        self.addCleanup(memory.close)
        self.addCleanup(lazy.close)
        config = training._configuration(self.config)
        a = training.make_batch(memory, self.train_ids[:2], self.train_y[:2], config, np.random.default_rng(4))
        b = training.make_batch(lazy, self.train_ids[:2], self.train_y[:2], config, np.random.default_rng(4))
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_packing_prevents_padding_from_changing_short_clip_logits(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        model = training.BiLSTM(hidden=4, n_classes=2).eval()
        small = torch.randn(4, 40)
        long = torch.randn(11, 40)
        with torch.inference_mode():
            alone = model(small[None], torch.tensor([4]))
            combined = model(pad_sequence([small, long], batch_first=True), torch.tensor([4, 11]))
        torch.testing.assert_close(alone[0], combined[0], atol=1e-6, rtol=1e-6)

    def test_invalid_frames_and_overlapping_ids_are_rejected(self):
        bad = self.frames.copy()
        bad["clip0"] = np.full((5, 40), np.nan, dtype=np.float16)
        np.savez(self.frames_path, **bad)
        with self.assertRaisesRegex(ValueError, "Invalid MFCC"):
            self.run_training()
        self.val_ids[0] = self.train_ids[0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.run_training("overlap")

    def test_zero_validation_accuracy_still_saves_a_best_model(self):
        with patch.object(training, "accuracy_score", return_value=0.):
            result = self.run_training()
        self.assertEqual(result["val_accuracy"], 0.)
        self.assertEqual(result["best_epoch"], 1)
        self.assertTrue(Path(result["checkpoint"]).is_file())


if __name__ == "__main__":
    unittest.main()
