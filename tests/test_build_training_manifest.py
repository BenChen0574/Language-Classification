"""Offline end-to-end manifest checks using unique fake MP3 file bytes."""

from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from data.build_training_manifest import PROJECT_ROOT, build_manifest, main
from data.common_voice_matching import match_clips


class ManifestPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.datasets = {}
        self.metadata_rows = {}
        self.manifest = self.root / "datasets.json"
        for locale, folder in (("en", "english"), ("de", "german"), ("fr", "french")):
            item = {"id": "fixture" + locale, "locale": locale, "release": "27.0",
                    "name": "Common Voice Scripted Speech 27.0 - " + locale,
                    "filename": "archive.tar.gz"}
            self.datasets[locale] = item
            clips = self.root / folder / "clips"
            clips.mkdir(parents=True)
            rows = []
            for speaker in range(12):
                for number in range(3):
                    name = f"{locale}_{speaker}_{number}.mp3"
                    (clips / name).write_bytes(f"unique fixture bytes: {locale}/{name}".encode())
                    rows.append({"client_id": f"{locale}-speaker-{speaker}", "path": name,
                                 "sentence_id": f"{locale}-sentence-{speaker}-{number}",
                                 "sentence": "A fixture sentence.", "locale": locale})
            self.metadata_rows[locale] = rows
        self.manifest.write_text(json.dumps(self.datasets), encoding="utf-8")
        for locale in self.datasets:
            self.refresh_metadata(locale)

    def clips(self, locale):
        folder = {"en": "english", "de": "german", "fr": "french"}[locale]
        return self.root / folder / "clips"

    def metadata(self, locale):
        return self.root / "metadata" / locale / self.datasets[locale]["id"]

    def refresh_metadata(self, locale):
        """Use the real matcher to produce its public CSV contract for fixtures."""
        destination = self.metadata(locale)
        destination.mkdir(parents=True, exist_ok=True)
        rows = self.metadata_rows[locale]
        fields = ["client_id", "path", "sentence_id", "sentence", "locale"]
        with (destination / "validated.tsv").open("w", encoding="utf-8", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        with (destination / "clip_durations.tsv").open("w", encoding="utf-8", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=["clip", "duration[ms]"], delimiter="\t")
            writer.writeheader()
            writer.writerows({"clip": row["path"], "duration[ms]": "2500"} for row in rows)
        provenance = {"dataset_id": self.datasets[locale]["id"], "locale": locale,
                      "release": "27.0", "audio_download_state_verified": True, "files": {}}
        for name in ("validated.tsv", "clip_durations.tsv"):
            path = destination / name
            provenance["files"][name] = {"size_bytes": path.stat().st_size,
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (destination / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
        state_dir = self.root / ".common_voice"
        state_dir.mkdir(exist_ok=True)
        (state_dir / f"{locale}.json").write_text(json.dumps({"dataset_id": self.datasets[locale]["id"]}))
        match_clips(self.datasets[locale], locale, self.root, destination)

    def read_csv(self, path):
        with Path(path).open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    def edit_matching(self, locale, change):
        path = self.metadata(locale) / "matched_clips.csv"
        rows = self.read_csv(path)
        change(rows)
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def build(self, **options):
        with redirect_stdout(io.StringIO()):
            return build_manifest(self.manifest, self.root, **options)

    def rows(self):
        return self.read_csv(self.root / "manifest.csv")

    def exclusions(self):
        return self.read_csv(self.root / "preparation" / "excluded_clips.csv")

    def test_builds_complete_notebook_compatible_manifest_and_audited_splits(self):
        report = self.build()
        rows = self.rows()
        self.assertEqual(report["total_input_clips"], 108)
        self.assertEqual(report["total_selected_clips"], 108)
        self.assertEqual(report["total_excluded_clips"], 0)
        self.assertFalse(report["audio_decode_checked"])
        self.assertTrue(report["exact_duplicate_check"])
        self.assertEqual(len({row["clip_id"] for row in rows}), 108)
        self.assertEqual({row["split"] for row in rows}, {"train", "val", "test"})
        self.assertEqual({row["lang"] for row in rows}, {"en", "de", "fr"})
        speaker_splits = defaultdict(set)
        for row in rows:
            speaker_splits[row["speaker_id"]].add(row["split"])
            self.assertEqual(row["metadata_status"], "matched_validated")
            self.assertEqual(row["window_s"], "")
            self.assertEqual(row["audio_decode_checked"], "False")
            self.assertEqual(len(row["audio_sha256"]), 64)
            self.assertTrue((PROJECT_ROOT / "notebooks" / row["path"]).is_file())
        self.assertTrue(all(len(splits) == 1 for splits in speaker_splits.values()))
        for lang in {row["lang"] for row in rows}:
            self.assertEqual({row["split"] for row in rows if row["lang"] == lang}, {"train", "val", "test"})
        for name in ("report.json", "speaker_splits.csv", "excluded_clips.csv"):
            self.assertTrue((self.root / "preparation" / name).is_file())
        self.assertEqual(len(self.read_csv(self.root / "preparation" / "speaker_splits.csv")), 36)

    def test_identical_rerun_keeps_frozen_manifest_and_version(self):
        first = self.build()
        contents = (self.root / "manifest.csv").read_bytes()
        second = self.build()
        self.assertEqual(first["manifest_id"], second["manifest_id"])
        self.assertEqual(contents, (self.root / "manifest.csv").read_bytes())

    def test_row_reordering_preserves_clip_ids_and_assignments(self):
        self.build()
        before = {row["clip_file"]: (row["clip_id"], row["split"]) for row in self.rows()}
        for locale in self.datasets:
            self.edit_matching(locale, lambda rows: rows.reverse())
        self.build(overwrite=True)
        after = {row["clip_file"]: (row["clip_id"], row["split"]) for row in self.rows()}
        self.assertEqual(before, after)

    def test_real_speaker_shared_across_languages_stays_together(self):
        for locale in ("de", "fr"):
            for row in self.metadata_rows[locale]:
                if row["client_id"] == f"{locale}-speaker-0":
                    row["client_id"] = "shared-multilingual-speaker"
            self.refresh_metadata(locale)
        report = self.build()
        shared = [row for row in self.rows() if row["speaker_id"] == "shared-multilingual-speaker"]
        self.assertEqual(len(shared), 6)
        self.assertEqual(len({row["split"] for row in shared}), 1)
        self.assertEqual(len({row["split_group"] for row in shared}), 1)
        self.assertEqual(report["cross_language_speakers"], 1)

    def test_same_language_exact_duplicates_link_speakers_before_deduplication(self):
        first = self.clips("en") / "en_0_0.mp3"
        second = self.clips("en") / "en_1_0.mp3"
        second.write_bytes(first.read_bytes())
        report = self.build()
        self.assertEqual(report["exclusion_counts"]["duplicate_audio"], 1)
        self.assertEqual(report["total_selected_clips"], 107)
        related = [row for row in self.rows() if row["speaker_id"] in {"en-speaker-0", "en-speaker-1"}]
        self.assertEqual(len({row["split_group"] for row in related}), 1)
        self.assertEqual(len({row["split"] for row in related}), 1)
        self.assertEqual(len(related), 5)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_cross_language_exact_duplicates_are_quarantined_and_link_related_speakers(self):
        first = self.clips("en") / "en_0_0.mp3"
        second = self.clips("fr") / "fr_0_0.mp3"
        second.write_bytes(first.read_bytes())
        report = self.build()
        self.assertEqual(report["exclusion_counts"]["conflicting_language_duplicate"], 2)
        selected = self.rows()
        self.assertNotIn("en_0_0.mp3", {row["clip_file"] for row in selected})
        self.assertNotIn("fr_0_0.mp3", {row["clip_file"] for row in selected})
        related = [row for row in selected if row["speaker_id"] in {"en-speaker-0", "fr-speaker-0"}]
        self.assertEqual(len(related), 4)
        self.assertEqual(len({row["split_group"] for row in related}), 1)
        self.assertEqual(len({row["split"] for row in related}), 1)

    def test_filters_invalidated_short_and_empty_files_without_deleting_originals(self):
        def alter(rows):
            by_name = {row["clip_file"]: row for row in rows}
            by_name["en_0_0.mp3"].update(training_ready="False", validation_status="invalidated",
                                       status="matched_invalidated")
            by_name["en_0_1.mp3"]["duration_s"] = "0.75"
        self.edit_matching("en", alter)
        (self.clips("en") / "en_0_2.mp3").write_bytes(b"")
        report = self.build()
        self.assertEqual(report["total_selected_clips"], 105)
        self.assertEqual(report["exclusion_counts"], {
            "audio_empty": 1, "duration_below_minimum": 1, "metadata_invalidated": 1,
        })
        self.assertEqual(len(self.exclusions()), 3)
        self.assertTrue(all((self.clips("en") / f"en_0_{i}.mp3").exists() for i in range(3)))

    def test_rejects_stale_inventory_before_publishing(self):
        (self.clips("en") / "newly_downloaded.mp3").write_bytes(b"new clip absent from metadata report")
        with self.assertRaisesRegex(ValueError, "Stale matching inventory"):
            self.build()
        self.assertFalse((self.root / "manifest.csv").exists())

    def test_rejects_missing_inventory_file_before_publishing(self):
        (self.clips("en") / "en_0_0.mp3").unlink()
        with self.assertRaisesRegex(ValueError, "Stale matching inventory"):
            self.build()
        self.assertFalse((self.root / "manifest.csv").exists())

    def test_rejects_forged_ready_claim_and_non_boolean_flag(self):
        original = (self.metadata("en") / "matched_clips.csv").read_bytes()
        for change, expected in (
            ({"validation_status": "invalidated"}, "training_ready claim"),
            ({"status": "matched_unvalidated"}, "training_ready claim"),
            ({"speaker_id": ""}, "training_ready claim"),
            ({"conflict_fields": "client_id"}, "training_ready claim"),
            ({"training_ready": "yes"}, "training_ready must"),
        ):
            with self.subTest(change=change):
                (self.metadata("en") / "matched_clips.csv").write_bytes(original)
                self.edit_matching("en", lambda rows: rows[0].update(change))
                with self.assertRaisesRegex(ValueError, expected):
                    self.build()
        self.assertFalse((self.root / "manifest.csv").exists())

    def test_rejects_wrong_provenance_source_fields_and_speaker_identity(self):
        original = (self.metadata("en") / "matched_clips.csv").read_bytes()
        for change, expected in (
            ({"dataset_id": "anotherdataset"}, "inconsistent dataset_id"),
            ({"release": "26.0"}, "inconsistent release"),
            ({"locale": "fr"}, "inconsistent locale"),
            ({"lang": "fr"}, "inconsistent lang"),
            ({"metadata_client_id": "different-speaker"}, "Speaker identity"),
        ):
            with self.subTest(change=change):
                (self.metadata("en") / "matched_clips.csv").write_bytes(original)
                self.edit_matching("en", lambda rows: rows[0].update(change))
                with self.assertRaisesRegex(ValueError, expected):
                    self.build()
        (self.metadata("en") / "matched_clips.csv").write_bytes(original)
        path = self.metadata("en") / "provenance.json"
        provenance = json.loads(path.read_text())
        provenance["release"] = "26.0"
        path.write_text(json.dumps(provenance))
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            self.build()

    def test_changed_configuration_requires_explicit_overwrite(self):
        first = self.build()
        original = (self.root / "manifest.csv").read_bytes()
        with self.assertRaisesRegex(ValueError, "different inputs/configuration"):
            self.build(seed=19)
        self.assertEqual((self.root / "manifest.csv").read_bytes(), original)
        changed = self.build(seed=19, overwrite=True)
        self.assertNotEqual(first["manifest_id"], changed["manifest_id"])
        self.assertTrue(Path(first["artifacts"]["version_directory"]).is_dir())
        self.assertTrue(Path(changed["artifacts"]["version_directory"]).is_dir())

    def test_tampered_published_manifest_is_not_silently_replaced(self):
        self.build()
        path = self.root / "manifest.csv"
        with path.open("a") as target:
            target.write("tampered\n")
        with self.assertRaisesRegex(ValueError, "manifest was modified"):
            self.build()
        self.assertTrue(path.read_text().endswith("tampered\n"))

    def test_cli_can_prepare_an_offline_fixture_without_dependencies(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            code = main(["--dataset-manifest", str(self.manifest), "--data-dir", str(self.root)])
        self.assertEqual(code, 0, errors.getvalue())
        self.assertTrue((self.root / "manifest.csv").is_file())


if __name__ == "__main__":
    unittest.main()
