"""Complete-bundle publication and loading checks using small synthetic arrays."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.dataset_splits import split_report
from src.preprocessing_bundle import load_bundle, publish_bundle


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PreprocessingBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.prepared = self.data / "prepared"
        self.prepared.mkdir()
        self.features = self.root / "features" / "fixture-profile"
        self.features.mkdir(parents=True)
        self.source_manifest = self.data / "manifest.csv"
        self.prepared_manifest = self.prepared / "manifest.csv"
        self.profile = "fixture-profile"
        self.rows = []
        for i in range(6):
            self.rows.append({"clip_id": f"clip_{i}", "lang": "de" if i < 3 else "en",
                              "speaker_id": f"speaker_{i}", "split_group": f"group_{i}",
                              "split": ("train", "val", "test")[i % 3],
                              "audio_sha256": hashlib.sha256(f"raw{i}".encode()).hexdigest()})
        write_csv(self.source_manifest, self.rows)
        self.prepared_rows = [{**row, "preprocessing_id": self.profile,
                               "prepared_audio_sha256": hashlib.sha256(f"prepared{i}".encode()).hexdigest(),
                               "sample_rate": "16000", "prepared_samples": "16000",
                               "audio_decode_checked": "True"} for i, row in enumerate(self.rows)]
        write_csv(self.prepared_manifest, self.prepared_rows)
        (self.features / "manifest.csv").write_bytes(self.prepared_manifest.read_bytes())
        self.ids = np.array([row["clip_id"] for row in self.rows])
        np.save(self.features / "pooled_features.npy", np.zeros((6, 160), dtype=np.float32))
        np.save(self.features / "mfcc_ids.npy", self.ids)
        np.save(self.features / "xlsr_features.npy", np.zeros((6, 25, 1024), dtype=np.float16))
        np.save(self.features / "xlsr_ids.npy", self.ids)
        self.frames = {clip: np.zeros((101, 40), dtype=np.float16) for clip in self.ids}
        np.savez(self.features / "frame_features.npz", **self.frames)
        self.report = {
            "complete": True, "scope": "full", "preprocessing_id": self.profile,
            "source_manifest": str(self.source_manifest), "source_manifest_sha256": sha(self.source_manifest),
            "prepared_manifest": str(self.prepared_manifest), "prepared_manifest_sha256": sha(self.prepared_manifest),
            "input_clips": 6, "source_clips": 6, "accepted_clips": 6, "rejected_clips": 0,
            "rejection_reasons": {}, "warning_counts": {}, "config": {"sample_rate": 16000},
            "audio_decode_checked": True, "split_assignments_preserved": True,
            "all_languages_in_all_splits": True, "prepared_duplicate_groups": 0,
            "prepared_cross_split_duplicate_groups": 0, "prepared_cross_split_duplicate_clips": 0,
            "personal_recordings_included": False, "split_report": split_report(self.prepared_rows, "split_group"),
            "quality_definition": "Fixture quality checks only.",
        }
        self.refresh_metadata()

    def refresh_metadata(self):
        self.mfcc = {"complete": True, "feature_identity": {
            "manifest_sha256": self.report["prepared_manifest_sha256"], "preprocessing_id": self.profile,
        }, "artifacts": {}}
        for logical, filename in (("pooled_features", "pooled_features.npy"), ("mfcc_ids", "mfcc_ids.npy"),
                                  ("frame_features", "frame_features.npz")):
            path = self.features / filename
            self.mfcc["artifacts"][logical] = {"path": str(path), "sha256": sha(path), "size_bytes": path.stat().st_size}
        self.xlsr = {"status": "complete", "identity": {
            "manifest_sha256": self.report["prepared_manifest_sha256"], "preprocessing_ids": [self.profile],
            "clip_ids": self.ids.tolist(), "model": "facebook/wav2vec2-xls-r-300m", "revision": "a" * 40,
        }, "outputs": {name: {"sha256": sha(self.features / name)} for name in ("xlsr_features.npy", "xlsr_ids.npy")}}
        write_json(self.features / "mfcc_metadata.json", self.mfcc)
        write_json(self.features / "xlsr_metadata.json", self.xlsr)

    def refresh_prepared(self):
        write_csv(self.prepared_manifest, self.prepared_rows)
        (self.features / "manifest.csv").write_bytes(self.prepared_manifest.read_bytes())
        self.report["prepared_manifest_sha256"] = sha(self.prepared_manifest)
        self.refresh_metadata()

    def publish(self):
        return publish_bundle(self.report, self.features, self.root)

    def test_publish_and_fast_or_full_load_agree_with_class_mapping(self):
        pointer = self.publish()
        self.assertEqual(pointer, load_bundle(self.root))
        self.assertEqual(pointer, load_bundle(self.root, verify_hashes=True))
        self.assertEqual(len(pointer["artifacts"]), 5)
        self.assertEqual(pointer["status"], "complete")
        mapping = json.loads(Path(pointer["class_mapping"]).read_text())
        self.assertEqual(mapping["languages"], ["de", "en"])
        self.assertEqual(mapping["lang_to_index"], {"de": 0, "en": 1})
        self.assertEqual(mapping["index_to_lang"], ["de", "en"])
        self.assertEqual(mapping["manifest_sha256"], self.report["prepared_manifest_sha256"])
        summary = json.loads(Path(pointer["preprocessing_report"]).read_text())
        self.assertEqual(summary["total_accepted_clips"], 6)
        self.assertEqual(summary["total_excluded_clips"], 0)

    def test_no_pointer_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "preprocess_dataset.py"):
            load_bundle(self.root)

    def test_smoke_or_failed_preparation_cannot_replace_completed_pointer(self):
        self.publish()
        path = self.data / "preprocessing_current.json"
        original = path.read_bytes()
        for change in ({"scope": "smoke"}, {"complete": False}, {"all_languages_in_all_splits": False},
                       {"split_assignments_preserved": False}, {"prepared_cross_split_duplicate_groups": 1}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    publish_bundle({**self.report, **change}, self.features, self.root)
                self.assertEqual(path.read_bytes(), original)

    def test_incomplete_feature_branch_cannot_be_published(self):
        self.xlsr["status"] = "running"
        write_json(self.features / "xlsr_metadata.json", self.xlsr)
        with self.assertRaisesRegex(ValueError, "must be complete"):
            self.publish()
        self.assertFalse((self.data / "preprocessing_current.json").exists())

    def test_changed_source_and_feature_manifests_are_rejected(self):
        self.publish()
        original = self.source_manifest.read_bytes()
        self.source_manifest.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "source manifest changed"):
            load_bundle(self.root)
        self.source_manifest.write_bytes(original)
        feature_manifest = self.features / "manifest.csv"
        feature_manifest.write_bytes(feature_manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Feature manifest"):
            load_bundle(self.root)

    def test_prepared_identity_cannot_change_while_preserving_only_report_flags(self):
        self.prepared_rows[0]["speaker_id"] = "new-speaker"
        self.prepared_rows[0]["split_group"] = "new-group"
        self.refresh_prepared()
        with self.assertRaisesRegex(ValueError, "frozen source identities"):
            self.publish()

    def test_actual_prepared_duplicate_overlap_is_checked_independently(self):
        self.prepared_rows[1]["prepared_audio_sha256"] = self.prepared_rows[0]["prepared_audio_sha256"]
        self.refresh_prepared()
        with self.assertRaisesRegex(ValueError, "waveforms cross"):
            self.publish()

    def test_wrong_feature_ids_or_frame_keys_are_not_published(self):
        np.save(self.features / "mfcc_ids.npy", self.ids[::-1])
        self.refresh_metadata()
        with self.assertRaisesRegex(ValueError, "ID arrays"):
            self.publish()
        np.save(self.features / "mfcc_ids.npy", self.ids)
        np.savez(self.features / "frame_features.npz", **{key: value for key, value in self.frames.items() if key != "clip_0"})
        self.refresh_metadata()
        with self.assertRaisesRegex(ValueError, "archive keys"):
            self.publish()

    def test_publication_checks_all_frame_shapes_and_finite_embeddings(self):
        self.frames["clip_5"] = np.zeros((101, 41), dtype=np.float16)
        np.savez(self.features / "frame_features.npz", **self.frames)
        self.refresh_metadata()
        with self.assertRaisesRegex(ValueError, "Invalid MFCC frame"):
            self.publish()
        self.frames["clip_5"] = np.zeros((101, 40), dtype=np.float16)
        np.savez(self.features / "frame_features.npz", **self.frames)
        xlsr = np.load(self.features / "xlsr_features.npy")
        xlsr[5, 24, 1023] = np.nan
        np.save(self.features / "xlsr_features.npy", xlsr)
        self.refresh_metadata()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.publish()

    def test_feature_metadata_revision_change_invalidates_current_pointer(self):
        self.publish()
        self.xlsr["identity"]["revision"] = "b" * 40
        write_json(self.features / "xlsr_metadata.json", self.xlsr)
        with self.assertRaisesRegex(ValueError, "metadata or pinned revision"):
            load_bundle(self.root)

    def test_class_mapping_changes_are_rejected_without_full_feature_scan(self):
        pointer = self.publish()
        mapping = json.loads(Path(pointer["class_mapping"]).read_text())
        mapping["lang_to_index"] = {"de": 1, "en": 0}
        write_json(Path(pointer["class_mapping"]), mapping)
        with self.assertRaisesRegex(ValueError, "class mapping changed"):
            load_bundle(self.root)

    def test_full_verification_catches_same_shape_feature_tampering(self):
        self.publish()
        path = self.features / "pooled_features.npy"
        values = np.load(path)
        values[0, 0] = 99
        np.save(path, values)
        # Fast mode checks shape/order/provenance; full mode must read file bytes.
        self.assertEqual(load_bundle(self.root)["status"], "complete")
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            load_bundle(self.root, verify_hashes=True)


if __name__ == "__main__":
    unittest.main()
