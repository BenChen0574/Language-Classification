"""MFCC branch contracts and resumable extraction using synthetic waveforms."""

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data import extract_mfcc as pipeline
from src.features import extract_mfcc_features, mfcc_frames


def tone(seconds=1.0, frequency=220, amplitude=.2):
    samples = np.arange(int(seconds * 16000), dtype=np.float32) / 16000
    return (amplitude * np.sin(2 * np.pi * frequency * samples)).astype(np.float32)


class MFCCRepresentationTests(unittest.TestCase):
    def test_pooled_statistics_preserve_raw_sequence_information(self):
        wave = tone()
        pooled, stored_frames = extract_mfcc_features(wave)
        frames = mfcc_frames(wave)
        self.assertEqual(pooled.shape, (160,))
        self.assertEqual(pooled.dtype, np.float32)
        self.assertEqual(stored_frames.shape, (101, 40))
        self.assertEqual(stored_frames.dtype, np.float16)
        np.testing.assert_allclose(pooled[:40], frames.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(pooled[80:120], frames.std(axis=0), atol=1e-5)
        quieter, _ = extract_mfcc_features(wave * .1)
        self.assertGreater(abs(float(pooled[0] - quieter[0])), 10)
        self.assertGreater(abs(float(pooled[0])), 10)
        self.assertTrue(np.isfinite(pooled).all())
        self.assertTrue(np.isfinite(stored_frames).all())

    def test_rejects_invalid_or_unprepared_waveforms(self):
        for wave in (np.zeros((1000, 2), np.float32), np.zeros(399, np.float32),
                     np.zeros(1000, np.float64), np.full(1000, np.nan, np.float32)):
            with self.subTest(shape=wave.shape, dtype=wave.dtype):
                with self.assertRaises(ValueError):
                    extract_mfcc_features(wave)


class MFCCExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.output = self.root / "features"
        self.manifest = self.prepared / "manifest.csv"
        self.rows = []
        for i, clip_id in enumerate(("clip_b", "clip_a", "clip_c")):
            wave = tone(1 + i * .1, frequency=220 + 80 * i)
            path = self.prepared / f"{clip_id}.npy"
            np.save(path, wave)
            self.rows.append({"clip_id": clip_id, "path": str(path), "lang": "en",
                              "split": ("train", "val", "test")[i],
                              "preprocessing_id": "fixture-profile-v1", "sample_rate": "16000",
                              "prepared_samples": str(len(wave)),
                              "prepared_audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.write_manifest()

    def write_manifest(self):
        with self.manifest.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def extract(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return pipeline.extract_mfcc(self.manifest, self.output, workers=1, chunk_size=1, **kwargs)

    def test_complete_outputs_cover_manifest_order_and_variable_sequences(self):
        report = self.extract()
        self.assertTrue(report["complete"])
        self.assertEqual(report["clips"], 3)
        self.assertEqual(report["pooled_shape"], [3, 160])
        np.testing.assert_array_equal(np.load(self.output / "mfcc_ids.npy"), [r["clip_id"] for r in self.rows])
        pooled = np.load(self.output / "pooled_features.npy", mmap_mode="r")
        self.assertEqual(pooled.shape, (3, 160))
        self.assertEqual(pooled.dtype, np.float32)
        with np.load(self.output / "frame_features.npz") as frames:
            self.assertEqual(frames.files, [r["clip_id"] for r in self.rows])
            self.assertEqual([len(frames[r["clip_id"]]) for r in self.rows], [101, 111, 121])
        self.assertEqual((self.output / "manifest.csv").read_bytes(), self.manifest.read_bytes())

    def test_completed_chunks_and_artifacts_resume_without_reextracting(self):
        first = self.extract()
        with patch.object(pipeline, "_extract_row", side_effect=AssertionError("Should reuse completed cache")):
            second = self.extract()
        self.assertEqual(first["artifacts"], second["artifacts"])
        self.assertEqual(first["feature_identity"], second["feature_identity"])

    def test_interrupted_run_reuses_only_completed_chunks(self):
        original = pipeline._extract_row
        count = 0

        def interrupted(row):
            nonlocal count
            count += 1
            if count == 2:
                raise ValueError("fixture interruption")
            return original(row)

        with patch.object(pipeline, "_extract_row", side_effect=interrupted):
            with self.assertRaisesRegex(ValueError, "interruption"):
                self.extract()
        self.assertTrue((self.output / "mfcc_chunks/chunk_0000.json").is_file())
        self.assertFalse((self.output / "pooled_features.npy").exists())
        with patch.object(pipeline, "_extract_row", wraps=original) as recompute:
            report = self.extract()
        self.assertEqual([call.args[0]["clip_id"] for call in recompute.call_args_list], ["clip_a", "clip_c"])
        self.assertEqual(report["reused_chunks"], 1)

    def test_changed_prepared_waveform_is_not_hidden_by_completed_cache(self):
        self.extract()
        np.save(self.rows[0]["path"], tone(frequency=800))
        with self.assertRaisesRegex(ValueError, "waveform changed"):
            self.extract()

    def test_manifest_change_cannot_reuse_existing_feature_arrays(self):
        report = self.extract()
        self.rows.reverse()
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "another manifest"):
            self.extract()
        saved = json.loads((self.output / "mfcc_metadata.json").read_text())
        self.assertEqual(saved["feature_identity"], report["feature_identity"])

    def test_corrupt_chunk_is_rejected_instead_of_silently_merged(self):
        self.extract()
        chunk = self.output / "mfcc_chunks/chunk_0000.npz"
        data = bytearray(chunk.read_bytes())
        data[-12] ^= 1
        chunk.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "chunk is corrupt"):
            self.extract()

    def test_unexpected_old_chunks_are_not_merged(self):
        self.extract()
        (self.output / "mfcc_chunks/chunk_9999.npz").write_bytes(b"unrelated old artifact")
        with self.assertRaisesRegex(ValueError, "extra MFCC chunks"):
            self.extract()

    def test_original_mp3_manifest_is_not_accepted_as_prepared_input(self):
        self.manifest.write_text("clip_id,path,lang\nclip0,recording.mp3,en\n")
        with self.assertRaisesRegex(ValueError, "prepared audio manifest"):
            self.extract()


if __name__ == "__main__":
    unittest.main()
