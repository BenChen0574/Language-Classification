"""Waveform quality and resumable dataset preparation tests using synthetic audio."""

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import soundfile as sf

from data.prepare_audio import ManifestIntegrityError, prepare_dataset, representative_rows
from src.audio import AudioConfig, AudioRejected, SR, crop, load_audio, process_audio


def tone(seconds, sr=SR, frequency=270.0, amplitude=0.25):
    return (amplitude * np.sin(2 * np.pi * frequency * np.arange(round(seconds * sr)) / sr)).astype(np.float32)


class AudioProcessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, name, waveform, sr=SR):
        path = self.root / name
        sf.write(path, waveform, sr, subtype="FLOAT")
        return path

    def rejected(self, name, waveform, reason):
        with self.assertRaises(AudioRejected) as caught:
            process_audio(self.write(name, waveform))
        self.assertEqual(caught.exception.reason, reason)

    def test_downmixes_resamples_and_preserves_finite_float32(self):
        mono = tone(2, sr=22050)
        stereo = np.stack([mono, mono * .5], axis=1)
        path = self.write("stereo.wav", stereo, 22050)
        waveform, metrics = process_audio(path)
        self.assertEqual(waveform.dtype, np.float32)
        self.assertEqual(waveform.ndim, 1)
        self.assertEqual(len(waveform), 32000)
        self.assertEqual(metrics["decoded_channels"], 2)
        self.assertEqual(metrics["decoded_sample_rate"], 22050)
        self.assertEqual(metrics["sample_rate"], SR)
        self.assertTrue(np.isfinite(waveform).all())
        self.assertLess(abs(float(np.max(waveform)) - .1875), .005)

    def test_only_edge_silence_is_trimmed_with_context_and_internal_pause_retained(self):
        audio = np.concatenate([np.zeros(2 * SR), tone(1), np.zeros(SR // 2), tone(1), np.zeros(2 * SR)])
        waveform, metrics = process_audio(self.write("silence.wav", audio))
        self.assertGreater(metrics["trim_start_seconds"], 1.7)
        self.assertLess(metrics["trim_start_seconds"], 1.9)
        self.assertGreater(metrics["model_input_duration"], 2.7)
        self.assertLess(metrics["model_input_duration"], 2.9)
        # A half-second pause survives because trimming does not remove internal frames.
        self.assertGreater(np.count_nonzero(waveform == 0), SR // 2)

    def test_center_crop_is_deterministic_and_compatibility_entry_point_agrees(self):
        path = self.write("long.wav", tone(14))
        a, metrics = process_audio(path)
        b, _ = process_audio(path)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, load_audio(path))
        self.assertEqual(len(a), 10 * SR)
        self.assertAlmostEqual(metrics["crop_start_seconds"], 2.0, places=2)
        np.testing.assert_array_equal(crop(np.arange(12 * SR), max_seconds=10), np.arange(SR, 11 * SR))

    def test_silent_constant_nonfinite_and_short_audio_are_rejected(self):
        self.rejected("zero.wav", np.zeros(2 * SR), "near_silent_audio")
        self.rejected("dc.wav", np.ones(2 * SR) * .1, "constant_or_near_silent_audio")
        nonfinite = tone(2)
        nonfinite[100] = np.nan
        self.rejected("nan.wav", nonfinite, "nonfinite_audio")
        self.rejected("short.wav", np.concatenate([np.zeros(SR), tone(.3), np.zeros(SR)]), "too_short_after_trim")

    def test_clipping_is_flagged_without_amplitude_normalization(self):
        waveform, metrics = process_audio(self.write("clip.wav", tone(2, amplitude=1.2)))
        self.assertIn("clipping", metrics["warnings"])
        self.assertGreater(float(np.max(waveform)), 1.1)

    def test_silent_center_crop_cannot_be_accepted_based_on_sound_at_edges(self):
        raw = np.concatenate([tone(2), np.zeros(12 * SR), tone(2)])
        self.rejected("quiet-center.wav", raw, "no_usable_sound_in_crop")

    def test_decode_failure_and_invalid_configuration_are_explicit(self):
        path = self.root / "corrupt.wav"
        path.write_bytes(b"not an audio file")
        with self.assertRaises(AudioRejected) as caught:
            process_audio(path)
        self.assertEqual(caught.exception.reason, "decode_error")
        with self.assertRaises(ValueError):
            process_audio(path, AudioConfig(minimum_seconds=20))
        with self.assertRaises(ValueError):
            crop(tone(2), max_seconds=0)


class DatasetAudioPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.output = self.root / "prepared"
        self.rows = []
        for lang in ("en", "zh"):
            for split in ("train", "val", "test"):
                for number in range(2):
                    clip_id = f"{lang}_{split}_{number}"
                    path = self.root / f"{clip_id}.wav"
                    sf.write(path, tone(2, frequency=250 + len(self.rows) * 10), SR, subtype="FLOAT")
                    self.rows.append({"clip_id": clip_id, "path": str(path), "lang": lang,
                                      "speaker_id": clip_id, "split_group": clip_id, "split": split,
                                      "duration": "2", "audio_decode_checked": "False",
                                      "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.save_manifest()

    def save_manifest(self):
        with self.manifest.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def run_prepare(self, **options):
        with redirect_stdout(io.StringIO()):
            return prepare_dataset(self.manifest, self.output, workers=options.pop("workers", 2), **options)

    def prepared_rows(self, report):
        with Path(report["prepared_manifest"]).open(newline="") as source:
            return list(csv.DictReader(source))

    def test_outputs_shared_processed_manifest_and_preserves_original_assignments(self):
        original = self.manifest.read_bytes()
        report = self.run_prepare()
        prepared = self.prepared_rows(report)
        self.assertTrue(report["complete"])
        self.assertEqual(report["accepted_clips"], 12)
        self.assertEqual(self.manifest.read_bytes(), original)
        by_id = {row["clip_id"]: row for row in self.rows}
        for row in prepared:
            self.assertEqual(row["split"], by_id[row["clip_id"]]["split"])
            self.assertEqual(row["speaker_id"], by_id[row["clip_id"]]["speaker_id"])
            self.assertEqual(row["audio_decode_checked"], "True")
            self.assertEqual(row["sample_rate"], "16000")
            self.assertEqual(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest(), row["prepared_audio_sha256"])
            self.assertEqual(np.load(row["path"], allow_pickle=False).dtype, np.float32)
        self.assertEqual(report["split_report"]["speaker_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})

    def test_repeated_run_reuses_verified_caches_and_identical_manifest(self):
        first = self.run_prepare()
        before = Path(first["prepared_manifest"]).read_bytes()
        second = self.run_prepare()
        self.assertEqual(first["preprocessing_id"], second["preprocessing_id"])
        self.assertEqual(second["cache_counts"], {"reused": 12})
        self.assertEqual(Path(second["prepared_manifest"]).read_bytes(), before)

    def test_same_shape_waveform_tampering_is_rebuilt_not_reused(self):
        first = self.run_prepare()
        row = self.prepared_rows(first)[0]
        waveform = np.load(row["path"])
        np.save(row["path"], waveform * .5)
        second = self.run_prepare()
        self.assertEqual(second["cache_counts"]["rebuilt"], 1)
        self.assertEqual(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest(), row["prepared_audio_sha256"])

    def test_modified_source_audio_is_a_frozen_manifest_integrity_failure(self):
        self.run_prepare()
        path = Path(self.rows[0]["path"])
        sf.write(path, tone(2, frequency=999), SR, subtype="FLOAT")
        with self.assertRaises(ManifestIntegrityError):
            self.run_prepare()

    def test_quality_filter_keeps_surviving_split_assignments(self):
        silent = self.rows[0]
        path = Path(silent["path"])
        sf.write(path, np.zeros(2 * SR), SR, subtype="FLOAT")
        silent["audio_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.save_manifest()
        report = self.run_prepare()
        self.assertTrue(report["complete"])
        self.assertEqual(report["accepted_clips"], 11)
        self.assertEqual(report["rejection_reasons"], {"near_silent_audio": 1})
        for row in self.prepared_rows(report):
            self.assertEqual(row["split"], next(r["split"] for r in self.rows if r["clip_id"] == row["clip_id"]))

    def test_prepared_duplicate_audio_across_splits_is_reported_without_reshuffling(self):
        # A trailing container payload changes source bytes but not decoded samples.
        source = Path(self.rows[0]["path"])
        duplicate = Path(self.rows[2]["path"])
        duplicate.write_bytes(source.read_bytes() + b"different container payload")
        self.rows[2]["audio_sha256"] = hashlib.sha256(duplicate.read_bytes()).hexdigest()
        self.save_manifest()
        report = self.run_prepare()
        self.assertFalse(report["complete"])
        self.assertEqual(report["prepared_cross_split_duplicate_groups"], 1)
        self.assertEqual(report["prepared_cross_split_duplicate_clips"], 2)
        assigned = {row["clip_id"]: row["split"] for row in self.prepared_rows(report)}
        self.assertEqual(assigned[self.rows[0]["clip_id"]], "train")
        self.assertEqual(assigned[self.rows[2]["clip_id"]], "val")

    def test_empty_language_split_after_filtering_is_reported_incomplete(self):
        for row in self.rows:
            if row["lang"] == "en" and row["split"] == "test":
                path = Path(row["path"])
                sf.write(path, np.zeros(2 * SR), SR, subtype="FLOAT")
                row["audio_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.save_manifest()
        report = self.run_prepare()
        self.assertFalse(report["complete"])
        self.assertFalse(report["all_languages_in_all_splits"])
        self.assertEqual(report["rejected_clips"], 2)

    def test_smoke_selection_covers_all_cells_and_uses_a_separate_profile(self):
        selected = representative_rows(self.rows, 6)
        self.assertEqual({(r["lang"], r["split"]) for r in selected},
                         {(r["lang"], r["split"]) for r in self.rows})
        smoke = self.run_prepare(limit=6)
        full = self.run_prepare()
        self.assertNotEqual(smoke["preprocessing_id"], full["preprocessing_id"])
        self.assertEqual(smoke["accepted_clips"], 6)
        with self.assertRaises(ValueError):
            representative_rows(self.rows, 5)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed to generate a real MP3 fixture")
    def test_spawned_workers_decode_real_mp3_files_without_threaded_decoder_calls(self):
        for row in self.rows:
            source = Path(row["path"])
            destination = source.with_suffix(".mp3")
            subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(source), "-codec:a", "libmp3lame", "-b:a", "96k", str(destination)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            row["path"] = str(destination)
            row["audio_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
        self.save_manifest()
        report = self.run_prepare()
        self.assertTrue(report["complete"])
        self.assertEqual(report["accepted_clips"], 12)
        self.assertEqual(report["rejected_clips"], 0)
        self.assertTrue(all(row["raw_path"].endswith(".mp3") for row in self.prepared_rows(report)))

    def test_invalid_configuration_and_split_leakage_fail_before_outputs(self):
        with self.assertRaises(ValueError):
            self.run_prepare(workers=0)
        self.rows[0]["speaker_id"] = self.rows[2]["speaker_id"]
        self.save_manifest()
        with self.assertRaises(ValueError):
            self.run_prepare()


if __name__ == "__main__":
    unittest.main()
