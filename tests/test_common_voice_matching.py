"""Offline metadata matching checks; fixtures contain no real dataset content."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from data.common_voice_matching import match_clips


class MetadataMatchingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.locale = "en"
        self.dataset = {"id": "fixture", "locale": "en", "release": "27.0", "name": "Fixture English"}
        self.clips = self.root / "english" / "clips"
        self.clips.mkdir(parents=True)
        self.metadata = self.root / "metadata" / "en" / "fixture"
        self.metadata.mkdir(parents=True)
        self.provenance()

    def provenance(self, **changes):
        value = {"dataset_id": self.dataset["id"], "locale": self.locale, "release": "27.0"}
        value.update(changes)
        (self.metadata / "provenance.json").write_text(json.dumps(value), encoding="utf-8")

    def clip(self, name):
        (self.clips / name).write_bytes(b"fixture audio remains untouched")

    def tsv(self, name, rows, fields=None):
        fields = fields or ["client_id", "path", "sentence", "locale", "accents"]
        with (self.metadata / name).open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    def row(self, name, speaker="speaker-a", **extra):
        return {"client_id": speaker, "path": name, "sentence": "Hello, world", "locale": "en", **extra}

    def run_match(self):
        return match_clips(self.dataset, self.locale, self.root, self.metadata)

    def output(self, name="matched_clips.csv"):
        with (self.metadata / name).open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    def test_matches_subset_and_merges_official_split_rows_preserving_metadata(self):
        self.clip("one.mp3")
        self.clip("._ignored.mp3")
        before = (self.clips / "one.mp3").read_bytes()
        self.tsv("validated.tsv", [self.row("clips/one.mp3", accents="regional"), self.row("extra.mp3")])
        self.tsv("train.tsv", [self.row("one.mp3", accents="regional")])
        self.tsv("clip_durations.tsv", [{"clip": "one.mp3", "duration[ms]": "2345"}],
                 fields=["clip", "duration[ms]"])
        report = self.run_match()
        self.assertEqual(report["existing_clips"], 1)
        self.assertEqual(report["metadata_matches"], 1)
        self.assertEqual(report["extra_metadata_rows"], 1)
        self.assertTrue(report["all_clips_ready"])
        self.assertFalse(report["audio_download_state_verified"])
        self.assertEqual(report["missing_durations"], 0)
        row = self.output()[0]
        self.assertEqual(row["status"], "matched_validated")
        self.assertEqual(row["speaker_id"], "speaker-a")
        self.assertEqual(row["metadata_sentence"], "Hello, world")
        self.assertEqual(row["metadata_accents"], "regional")
        self.assertEqual(row["official_splits"], "train")
        self.assertEqual(row["duration_s"], "2.345")
        self.assertEqual(self.output("unmatched_clips.csv"), [])
        self.assertEqual((self.clips / "one.mp3").read_bytes(), before)

    def test_reports_missing_metadata_speaker_invalidated_and_unvalidated_separately(self):
        for name in ["missing.mp3", "speakerless.mp3", "bad.mp3", "pending.mp3"]:
            self.clip(name)
        self.tsv("validated.tsv", [self.row("speakerless.mp3", speaker="")])
        self.tsv("invalidated.tsv", [self.row("bad.mp3")])
        self.tsv("other.tsv", [self.row("pending.mp3")])
        report = self.run_match()
        self.assertEqual(report["missing_metadata"], 1)
        self.assertEqual(report["missing_speaker_ids"], 1)
        self.assertEqual(report["invalidated_clips"], 1)
        self.assertEqual(report["unvalidated_clips"], 1)
        self.assertEqual(report["matched_with_speaker"], 2)
        self.assertEqual(report["training_ready_clips"], 0)
        self.assertFalse(report["all_clips_matched"])
        self.assertFalse(report["all_clips_ready"])
        self.assertEqual(len(self.output("unmatched_clips.csv")), 2)

    def test_uppercase_mp3_extension_is_included_in_complete_clip_inventory(self):
        self.clip("one.MP3")
        self.tsv("validated.tsv", [self.row("one.MP3")])
        report = self.run_match()
        self.assertEqual(report["existing_clips"], 1)
        self.assertTrue(report["all_clips_matched"])
        self.assertEqual(self.output()[0]["clip_file"], "one.MP3")

    def test_conflicting_speaker_and_locale_are_not_silently_accepted(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        self.tsv("train.tsv", [self.row("one.mp3", speaker="other-person", locale="fr")])
        report = self.run_match()
        row = self.output()[0]
        self.assertEqual(report["conflicting_clips"], 1)
        self.assertEqual(row["speaker_id"], "")
        self.assertEqual(row["conflict_fields"], "client_id;locale")
        self.assertFalse(report["all_clips_matched"])
        self.assertEqual(json.loads(row["metadata_client_id"]), ["other-person", "speaker-a"])

    def test_blank_optional_fields_and_missing_speaker_can_be_enriched(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3", speaker="", accents="")])
        self.tsv("test.tsv", [self.row("one.mp3", accents="some accent")])
        report = self.run_match()
        self.assertTrue(report["all_clips_ready"])
        self.assertEqual(self.output()[0]["speaker_id"], "speaker-a")
        self.assertEqual(self.output()[0]["metadata_accents"], "some accent")

    def test_multiple_official_split_membership_is_a_conflict(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        self.tsv("train.tsv", [self.row("one.mp3")])
        self.tsv("test.tsv", [self.row("one.mp3")])
        report = self.run_match()
        self.assertEqual(report["conflicting_clips"], 1)
        self.assertFalse(report["all_clips_ready"])
        row = self.output()[0]
        self.assertEqual(row["status"], "conflicting_metadata")
        self.assertEqual(row["official_splits"], "train;test")
        self.assertEqual(row["conflict_fields"], "official_splits")

    def test_summary_preserves_audio_state_verification_from_provenance(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        self.provenance(audio_download_state_verified=True)
        report = self.run_match()
        self.assertTrue(report["audio_download_state_verified"])
        self.assertIn("audio quality is not checked", report["training_ready_definition"])

    def test_different_sentence_identity_and_validation_categories_are_conflicts(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        self.tsv("invalidated.tsv", [self.row("one.mp3", sentence="Different sentence")])
        self.run_match()
        self.assertEqual(self.output()[0]["conflict_fields"], "sentence;validation_status")
        self.assertEqual(self.output()[0]["validation_status"], "conflicting")

    def test_rejects_provenance_mismatch_before_creating_reports(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        for changed in [{"dataset_id": "another"}, {"release": "26.0"}, {"locale": "es"}]:
            with self.subTest(changed=changed):
                self.provenance(**changed)
                with self.assertRaisesRegex(RuntimeError, "provenance does not match"):
                    self.run_match()
        self.assertFalse((self.metadata / "summary.json").exists())

    def test_rejects_absent_provenance_empty_clips_and_missing_clip_tsv(self):
        with self.assertRaisesRegex(RuntimeError, "No existing MP3"):
            self.run_match()
        self.clip("one.mp3")
        with self.assertRaisesRegex(RuntimeError, "No clip metadata"):
            self.run_match()
        (self.metadata / "provenance.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "provenance.json is required"):
            self.run_match()

    def test_rejects_invalid_headers_and_unsafe_metadata_paths(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [{"path": "one.mp3"}], fields=["path"])
        with self.assertRaisesRegex(RuntimeError, "Invalid headers"):
            self.run_match()
        for path in ["../one.mp3", "/one.mp3", "clips\\one.mp3", "C:/one.mp3", "one.wav"]:
            with self.subTest(path=path):
                self.tsv("validated.tsv", [self.row(path)])
                with self.assertRaisesRegex(RuntimeError, "Unsafe or invalid clip path"):
                    self.run_match()

    def test_duration_conflicts_reported_and_nonfinite_values_rejected(self):
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3")])
        fields = ["clip", "duration[ms]"]
        self.tsv("clip_durations.tsv", [
            {"clip": "one.mp3", "duration[ms]": "2000"},
            {"clip": "one.mp3", "duration[ms]": "3000"},
        ], fields=fields)
        report = self.run_match()
        self.assertEqual(report["conflicting_clips"], 1)
        self.assertEqual(self.output()[0]["duration_s"], "")
        for invalid in ["nan", "inf", "-1", "bad"]:
            with self.subTest(invalid=invalid):
                self.tsv("clip_durations.tsv", [{"clip": "one.mp3", "duration[ms]": invalid}], fields=fields)
                with self.assertRaisesRegex(RuntimeError, "Invalid duration"):
                    self.run_match()

    def test_chinese_label_mapping_preserves_original_locale(self):
        self.locale = "zh-CN"
        self.dataset = {**self.dataset, "locale": self.locale}
        self.clips = self.root / "chinese_china" / "clips"
        self.clips.mkdir(parents=True)
        self.provenance()
        self.clip("one.mp3")
        self.tsv("validated.tsv", [self.row("one.mp3", locale="zh-CN", sentence="你好")])
        self.run_match()
        row = self.output()[0]
        self.assertEqual(row["lang"], "zh")
        self.assertEqual(row["locale"], "zh-CN")
        self.assertEqual(row["metadata_sentence"], "你好")


if __name__ == "__main__":
    unittest.main()
