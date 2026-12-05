"""Offline XLS-R tests: fake encoder, real tensor masks, no weight downloads."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data import extract_xlsr as xlsr


REVISION = "1" * 40


class FakeExtractor:
    def __call__(self, waves, **kwargs):
        if kwargs != {"sampling_rate": 16000, "return_tensors": "pt", "padding": True,
                      "return_attention_mask": True}:
            raise AssertionError("Expected explicit sampling and padding masks")
        maximum = max(len(wave) for wave in waves)
        values = torch.zeros((len(waves), maximum), dtype=torch.float32)
        mask = torch.zeros((len(waves), maximum), dtype=torch.int64)
        for i, wave in enumerate(waves):
            values[i, :len(wave)] = torch.from_numpy(wave)
            mask[i, :len(wave)] = 1
        return {"input_values": values, "attention_mask": mask}


class FakeModel:
    def __init__(self):
        self.calls = 0

    def _get_feature_vector_attention_mask(self, frames, attention_mask):
        lengths = attention_mask.sum(dim=1) // 8000
        return torch.arange(frames)[None, :] < lengths[:, None]

    def __call__(self, values, *, attention_mask, output_hidden_states, return_dict):
        self.calls += 1
        if not output_hidden_states or not return_dict:
            raise AssertionError("All hidden states are needed")
        batch, samples = values.shape
        frames = samples // 8000
        valid = self._get_feature_vector_attention_mask(frames, attention_mask)
        means = values.sum(dim=1) / attention_mask.sum(dim=1)
        hidden = []
        for layer in range(25):
            features = (means[:, None, None] + layer).expand(batch, frames, 1024).clone()
            features[~valid] = float("nan")
            hidden.append(features)
        return SimpleNamespace(hidden_states=tuple(hidden))


class XLSRExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.output = self.root / "features"
        self.rows = []
        for i in range(5):
            self.add_clip(f"clip_{i}", samples=16000 + i * 8000, value=(i + 1) / 10)
        self.write_manifest()
        self.model = FakeModel()
        self.backend = xlsr.Backend(torch, FakeExtractor(), self.model, "cpu", torch.float32)

    def add_clip(self, name, *, samples=16000, value=0.1, lang="en", split="train"):
        path = self.root / (name + ".npy")
        np.save(path, np.full(samples, value, dtype=np.float32), allow_pickle=False)
        self.rows.append({"clip_id": name, "path": str(path), "lang": lang, "split": split,
                          "preprocessing_id": "profile-fixture", "sample_rate": "16000",
                          "model_input_duration": str(samples / 16000),
                          "prepared_audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def write_manifest(self):
        with self.manifest.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def run_extract(self, **kwargs):
        options = {"device": "cpu", "batch_size": 3, "chunk_size": 2, **kwargs}
        with patch.object(xlsr, "_load_backend", return_value=self.backend), redirect_stdout(io.StringIO()):
            return xlsr.extract_xlsr(self.manifest, self.output, REVISION, **options)

    def metadata(self):
        return json.loads((self.output / "xlsr_metadata.json").read_text())

    def test_padding_is_masked_and_arrays_keep_manifest_order(self):
        report = self.run_extract()
        features = np.load(self.output / "xlsr_features.npy", mmap_mode="r")
        ids = np.load(self.output / "xlsr_ids.npy")
        self.assertEqual(features.shape, (5, 25, 1024))
        self.assertEqual(features.dtype, np.float16)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(ids.tolist(), [row["clip_id"] for row in self.rows])
        for i in range(5):
            self.assertAlmostEqual(float(features[i, 0, 0]), (i + 1) / 10, places=3)
            self.assertAlmostEqual(float(features[i, 12, 0]), 12 + (i + 1) / 10, places=2)
        self.assertEqual(report["clips"], 5)
        self.assertEqual(self.metadata()["status"], "complete")

    def test_duration_sorted_batches_restore_unsorted_manifest_positions(self):
        self.rows = [self.rows[i] for i in (4, 1, 3, 0, 2)]
        self.write_manifest()
        self.run_extract(batch_size=3, chunk_size=5, max_batch_seconds=4.0)
        features = np.load(self.output / "xlsr_features.npy")
        ids = np.load(self.output / "xlsr_ids.npy")
        self.assertEqual(ids.tolist(), [row["clip_id"] for row in self.rows])
        for position, row in enumerate(self.rows):
            original_index = int(row["clip_id"].rsplit("_", 1)[1])
            self.assertAlmostEqual(float(features[position, 0, 0]), (original_index + 1) / 10, places=3)
        batches = list(xlsr._batches(self.rows, batch_size=3, max_seconds=4.0))
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(5)))
        self.assertTrue(all(len(batch) <= 3 for batch in batches))

    def test_nonfinite_valid_hidden_frames_are_rejected(self):
        hidden = [torch.ones((1, 2, 1024)) for _ in range(25)]
        hidden[3][0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite pooled features"):
            xlsr.pool_hidden_states(tuple(hidden), torch.ones((1, 16000), dtype=torch.int64), FakeModel(), torch)

    def test_complete_resume_never_loads_encoder(self):
        self.run_extract()
        with patch.object(xlsr, "_load_backend", side_effect=AssertionError("Encoder was loaded")), \
                redirect_stdout(io.StringIO()):
            report = xlsr.extract_xlsr(self.manifest, self.output, REVISION,
                                       device="cpu", batch_size=3, chunk_size=2)
        self.assertTrue(report["resumed_completed_output"])

    def test_completed_chunks_are_reused_after_interrupted_run(self):
        self.run_extract()
        state = self.metadata()
        state["status"] = "running"
        (self.output / "xlsr_metadata.json").write_text(json.dumps(state))
        (self.output / "xlsr_features.npy").unlink()
        with patch.object(xlsr, "_load_backend", side_effect=AssertionError("Encoder was loaded")), \
                redirect_stdout(io.StringIO()):
            xlsr.extract_xlsr(self.manifest, self.output, REVISION, device="cpu", batch_size=3, chunk_size=2)
        self.assertTrue((self.output / "xlsr_features.npy").is_file())

    def test_same_size_prepared_waveform_tampering_is_rejected(self):
        self.run_extract()
        path = Path(self.rows[0]["path"])
        before = path.stat().st_size
        np.save(path, np.zeros(16000, dtype=np.float32))
        self.assertEqual(path.stat().st_size, before)
        with self.assertRaisesRegex(ValueError, "Prepared waveform changed"):
            self.run_extract()

    def test_chunk_corruption_is_detected_on_complete_resume(self):
        self.run_extract()
        path = self.output / "xlsr_chunks" / "chunk_0000.npz"
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_extract()

    def test_wrong_chunk_ids_are_rejected_even_with_updated_checksum(self):
        self.run_extract()
        path = self.output / "xlsr_chunks" / "chunk_0000.npz"
        with np.load(path) as source:
            arrays = {key: source[key] for key in source.files}
        arrays["ids"] = np.array(["wrong", "ids"])
        np.savez_compressed(path, **arrays)
        state = self.metadata()
        state["chunks"][path.name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.output / "xlsr_metadata.json").write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_extract()

    def test_changed_manifest_or_revision_cannot_reuse_output(self):
        self.run_extract()
        with self.assertRaisesRegex(ValueError, "another manifest/configuration"):
            with redirect_stdout(io.StringIO()):
                xlsr.extract_xlsr(self.manifest, self.output, "2" * 40, device="cpu", batch_size=3, chunk_size=2)
        self.rows[0]["split"] = "test"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "another manifest/configuration"):
            self.run_extract()

    def test_completed_array_tampering_is_detected(self):
        self.run_extract()
        path = self.output / "xlsr_features.npy"
        data = np.load(path)
        data[0, 0, 0] += 1
        np.save(path, data)
        with self.assertRaisesRegex(ValueError, "Completed XLS-R output"):
            self.run_extract()

    def test_unknown_chunks_and_unprovenanced_artifacts_are_rejected(self):
        self.output.mkdir()
        (self.output / "xlsr_features.npy").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "no matching provenance"):
            self.run_extract()
        (self.output / "xlsr_features.npy").unlink()
        self.run_extract()
        (self.output / "xlsr_chunks" / "chunk_9999.npz").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "Unexpected XLS-R chunks"):
            self.run_extract()

    def test_smoke_subset_covers_each_language_and_split_in_original_order(self):
        self.rows = []
        for lang in ("en", "de"):
            for split in ("train", "val", "test"):
                for i in range(3):
                    self.add_clip(f"{lang}_{split}_{i}", lang=lang, split=split)
        self.write_manifest()
        selected = xlsr._load_rows(self.manifest, 7)
        self.assertEqual(len(selected), 7)
        self.assertEqual({(row["lang"], row["split"]) for row in selected},
                         {(lang, split) for lang in ("en", "de") for split in ("train", "val", "test")})
        positions = {row["clip_id"]: i for i, row in enumerate(self.rows)}
        self.assertEqual([positions[row["clip_id"]] for row in selected],
                         sorted(positions[row["clip_id"]] for row in selected))
        with self.assertRaisesRegex(ValueError, "at least 6"):
            xlsr._load_rows(self.manifest, 5)

    def test_bad_waveforms_and_mixed_preprocessing_profiles_are_rejected(self):
        self.rows[1]["preprocessing_id"] = "different-profile"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.run_extract()
        self.rows[1]["preprocessing_id"] = "profile-fixture"
        path = Path(self.rows[0]["path"])
        np.save(path, np.full(16000, np.nan, dtype=np.float32))
        self.rows[0]["prepared_audio_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Invalid prepared waveform"):
            self.run_extract()

    def test_revision_and_sizes_must_be_explicit_and_valid(self):
        for revision in ("main", "", "z" * 40):
            with self.assertRaisesRegex(ValueError, "pinned"):
                xlsr.extract_xlsr(self.manifest, self.output, revision)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.run_extract(batch_size=0)
        self.assertEqual(xlsr.select_dtype("auto", "mps"), "float32")
        self.assertEqual(xlsr.select_dtype("auto", "cuda"), "float16")
        self.assertEqual(xlsr.select_dtype("float16", "mps"), "float16")
        with self.assertRaisesRegex(ValueError, "CPU"):
            xlsr.select_dtype("float16", "cpu")

    def test_hidden_shape_and_empty_frame_masks_are_rejected(self):
        hidden = tuple(torch.ones((1, 2, 1024)) for _ in range(25))
        mask = torch.zeros((1, 16000), dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "no valid encoder frames"):
            xlsr.pool_hidden_states(hidden, mask, FakeModel(), torch)
        with self.assertRaisesRegex(ValueError, "hidden-state slots"):
            xlsr.pool_hidden_states(hidden[:24], mask, FakeModel(), torch)

    def test_cli_uses_pinned_configuration_without_network_in_tests(self):
        with patch.object(xlsr, "_load_backend", return_value=self.backend), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = xlsr.main(["--manifest", str(self.manifest), "--output-dir", str(self.output),
                              "--revision", REVISION, "--device", "cpu", "--batch-size", "3", "--chunk-size", "2"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
