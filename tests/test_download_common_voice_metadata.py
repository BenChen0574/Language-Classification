"""Offline archive, resumption, and CLI checks for metadata recovery."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import base64
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from data import download_common_voice as audio_downloader
from data import download_common_voice_metadata as metadata


CLIP_TSV = b"client_id\tpath\tlocale\tsentence\nspk1\tone.mp3\ten\tA sentence.\n"
DURATION_TSV = b"clip\tduration[ms]\none.mp3\t2400\n"


def dataset(locale="en"):
    return {
        "id": "exampledataset" if locale == "en" else "exampledatasetes",
        "locale": locale,
        "release": "27.0",
        "name": "Common Voice Scripted Speech 27.0 - " + locale,
        "filename": "archive.tar.gz",
        "datasetUrl": "https://mozilladatacollective.com/datasets/exampledataset",
    }


def archive_bytes(entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, content in entries:
            member = tarfile.TarInfo(name)
            if isinstance(content, tuple):
                member.type = tarfile.SYMTYPE
                member.linkname = content[0]
                archive.addfile(member)
            else:
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
    return output.getvalue()


class Response(io.BytesIO):
    def __init__(self, contents, *, status=206, headers=None):
        super().__init__(contents)
        self.status = status
        self.headers = headers or {}


class RangeServer:
    """A deterministic storage fixture that enforces bounded HTTP ranges."""

    def __init__(self, contents):
        self.contents = contents
        self.requests = []

    @contextmanager
    def __call__(self, request):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        if match is None:
            raise AssertionError("Expected a bounded Range request")
        start, end = map(int, match.groups())
        self.requests.append((start, end))
        end = min(end, len(self.contents) - 1)
        headers = {
            "Content-Range": f"bytes {start}-{end}/{len(self.contents)}",
            "Content-Length": str(end - start + 1),
            "ETag": '"metadata-archive-v1"',
        }
        with Response(self.contents[start:end + 1], headers=headers) as response:
            yield response


class MetadataRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.clips = self.root / "english" / "clips"
        self.clips.mkdir(parents=True)
        self.clip = self.clips / "one.mp3"
        self.clip.write_bytes(b"existing MP3 bytes must remain untouched")
        self.original_audio = self.clip.read_bytes()
        self.item = dataset()
        self.output = metadata.prepare_output(self.item, "en", self.root)

    def provenance(self):
        return json.loads((self.output / "provenance.json").read_text())

    def extract(self, contents, files=("validated.tsv",), limit=1_000_000):
        reader = audio_downloader.LimitedReader(io.BytesIO(contents), limit)
        return metadata.extract_tsvs(reader, self.output, files, self.provenance())

    def test_saves_only_requested_tsvs_and_preserves_existing_audio(self):
        contents = archive_bytes([
            ("release/en/clips/one.mp3", b"would overwrite the existing clip"),
            ("release/en/clips/two.mp3", b"must never create a new audio file"),
            ("release/en/validated.tsv", CLIP_TSV),
            ("release/en/README.md", b"not requested metadata"),
        ])
        result = self.extract(contents)
        self.assertTrue(result["complete"])
        self.assertEqual((self.output / "validated.tsv").read_bytes(), CLIP_TSV)
        self.assertEqual(self.clip.read_bytes(), self.original_audio)
        self.assertFalse((self.clips / "two.mp3").exists())
        self.assertEqual(list(self.output.rglob("*.mp3")), [])
        self.assertFalse((self.output / "README.md").exists())
        recorded = self.provenance()["files"]["validated.tsv"]
        self.assertEqual(recorded["sha256"], hashlib.sha256(CLIP_TSV).hexdigest())

    def test_completes_requested_files_without_requiring_every_canonical_tsv(self):
        result = self.extract(archive_bytes([("release/en/validated.tsv", CLIP_TSV)]))
        self.assertTrue(result["complete"])
        self.assertEqual(result["missing_files"], [])

    def test_archive_end_reports_missing_requested_files(self):
        result = self.extract(
            archive_bytes([("release/en/validated.tsv", CLIP_TSV)]),
            files=("validated.tsv", "clip_durations.tsv"),
        )
        self.assertFalse(result["complete"])
        self.assertIn("clip_durations.tsv", result["missing_files"])
        self.assertEqual((self.output / "validated.tsv").read_bytes(), CLIP_TSV)

    def test_partial_tsv_is_not_published_or_recorded_complete(self):
        random_text = base64.b64encode(random.Random(4).randbytes(150_000))
        large_tsv = b"client_id\tpath\tlocale\tsentence\nspk1\tone.mp3\ten\t" + random_text + b"\n"
        result = self.extract(
            archive_bytes([("release/en/validated.tsv", large_tsv)]), limit=8_192,
        )
        self.assertFalse(result["complete"])
        self.assertFalse((self.output / "validated.tsv").exists())
        self.assertNotIn("validated.tsv", self.provenance().get("files", {}))
        self.assertEqual(self.clip.read_bytes(), self.original_audio)

    def test_unsafe_archive_paths_are_rejected(self):
        for name in ("../validated.tsv", "/validated.tsv", "release\\en\\validated.tsv"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.extract(archive_bytes([(name, CLIP_TSV)]))

    def test_metadata_from_another_locale_is_not_accepted(self):
        with self.assertRaises(ValueError):
            self.extract(archive_bytes([("release/es/validated.tsv", CLIP_TSV)]))
        self.assertFalse((self.output / "validated.tsv").exists())

    def test_archive_links_do_not_publish_metadata(self):
        with self.assertRaises(ValueError):
            self.extract(archive_bytes([
                ("release/en/validated.tsv", ("../../outside.tsv",)),
            ]))
        self.assertFalse((self.output / "validated.tsv").exists())

    def test_existing_audio_provenance_must_match_the_pinned_dataset(self):
        state_dir = self.root / ".common_voice"
        state_dir.mkdir()
        (state_dir / "en.json").write_text(json.dumps({"dataset_id": "anotherdataset"}))
        with self.assertRaises(ValueError):
            metadata.prepare_output(self.item, "en", self.root)
        self.assertEqual(self.clip.read_bytes(), self.original_audio)

    def test_existing_metadata_provenance_cannot_be_relabelled(self):
        provenance = self.provenance()
        provenance["dataset_id"] = "anotherdataset"
        (self.output / "provenance.json").write_text(json.dumps(provenance))
        with self.assertRaises(ValueError):
            metadata.prepare_output(self.item, "en", self.root)

    def test_changed_completed_tsv_is_detected_even_when_size_is_unchanged(self):
        self.extract(archive_bytes([("release/en/validated.tsv", CLIP_TSV)]))
        altered = CLIP_TSV.replace(b"spk1", b"spk2")
        self.assertEqual(len(altered), len(CLIP_TSV))
        (self.output / "validated.tsv").write_bytes(altered)
        with patch.object(audio_downloader, "get_download_session", side_effect=AssertionError("Unexpected session")):
            with self.assertRaisesRegex(ValueError, "changed"):
                metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 100)

    def test_requested_file_changes_do_not_reuse_stale_completion(self):
        contents = archive_bytes([
            ("release/en/validated.tsv", CLIP_TSV),
            ("release/en/clip_durations.tsv", DURATION_TSV),
        ])
        self.extract(contents)
        result = self.extract(contents, files=("validated.tsv", "clip_durations.tsv"))
        self.assertTrue(result["complete"])
        self.assertEqual((self.output / "clip_durations.tsv").read_bytes(), DURATION_TSV)

    def test_malformed_tsv_header_is_not_published(self):
        with self.assertRaisesRegex(ValueError, "required columns"):
            self.extract(archive_bytes([("release/en/validated.tsv", b"sentence\nwords only\n")]))
        self.assertFalse((self.output / "validated.tsv").exists())
        self.assertNotIn("validated.tsv", self.provenance().get("files", {}))

    def test_resume_fetches_only_uncached_bytes_and_publishes_complete_tsv(self):
        noise = random.Random(8).randbytes(70_000)
        contents = archive_bytes([
            ("release/en/clips/unwanted.mp3", noise),
            ("release/en/validated.tsv", CLIP_TSV),
        ])
        server = RangeServer(contents)
        session = {"downloadUrl": "https://storage.test/archive.tar.gz", "filename": "archive.tar.gz",
                   "sizeBytes": len(contents), "checksum": "fixture-checksum"}
        with patch.object(audio_downloader, "get_download_session", return_value=session), \
                patch.object(audio_downloader, "open_http", side_effect=server), \
                redirect_stdout(io.StringIO()):
            first = metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 8_192)
            self.assertFalse(first["complete"])
            self.assertFalse((self.output / "validated.tsv").exists())
            result = first
            for _ in range(20):
                if result["complete"]:
                    break
                result = metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 8_192)
        self.assertTrue(result["complete"])
        self.assertEqual((self.output / "validated.tsv").read_bytes(), CLIP_TSV)
        self.assertGreater(len(server.requests), 1)
        self.assertEqual(server.requests[0][0], 0)
        for previous, current in zip(server.requests, server.requests[1:]):
            self.assertEqual(current[0], previous[1] + 1)
        self.assertEqual(self.clip.read_bytes(), self.original_audio)
        self.assertFalse((self.clips / "unwanted.mp3").exists())

    def test_completed_metadata_needs_no_download_session_or_storage_request(self):
        self.extract(archive_bytes([("release/en/validated.tsv", CLIP_TSV)]))
        with patch.object(audio_downloader, "get_download_session", side_effect=AssertionError("Unexpected session")), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")), \
                redirect_stdout(io.StringIO()):
            result = metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 100)
        self.assertTrue(result["complete"])

    def test_fresh_data_root_persists_the_real_download_session_helper(self):
        contents = archive_bytes([("release/en/validated.tsv", CLIP_TSV)])
        session = {"downloadUrl": "https://storage.test/archive.tar.gz", "filename": "archive.tar.gz",
                   "expiresAt": "2099-01-01T00:00:00Z", "sizeBytes": len(contents)}
        server = RangeServer(contents)
        self.assertFalse((self.root / ".common_voice").exists())
        with patch.object(audio_downloader, "api_request", return_value=session), \
                patch.object(audio_downloader, "open_http", side_effect=server), \
                redirect_stdout(io.StringIO()):
            result = metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 100_000)
        self.assertTrue(result["complete"])
        self.assertTrue((self.root / ".common_voice" / "en.session.json").is_file())
        self.assertEqual(self.clip.read_bytes(), self.original_audio)

    def test_changed_archive_checksum_rejects_resume_without_touching_cached_prefix(self):
        contents = archive_bytes([
            ("release/en/clips/unwanted.mp3", random.Random(12).randbytes(40_000)),
            ("release/en/validated.tsv", CLIP_TSV),
        ])
        server = RangeServer(contents)
        session = {"downloadUrl": "https://storage.test/archive.tar.gz", "filename": "archive.tar.gz",
                   "sizeBytes": len(contents), "checksum": "original-checksum"}
        with patch.object(audio_downloader, "get_download_session", return_value=session), \
                patch.object(audio_downloader, "open_http", side_effect=server), \
                redirect_stdout(io.StringIO()):
            first = metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 8_192)
        self.assertFalse(first["complete"])
        cache = self.output / ".archive.tar.gz.part"
        prefix = cache.read_bytes()
        changed_session = {**session, "checksum": "replacement-checksum"}
        with patch.object(audio_downloader, "get_download_session", return_value=changed_session), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")):
            with self.assertRaisesRegex(ValueError, "archive changed"):
                metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 8_192)
        self.assertEqual(cache.read_bytes(), prefix)
        self.assertEqual(self.clip.read_bytes(), self.original_audio)

    def test_download_session_filename_must_match_manifest(self):
        session = {"downloadUrl": "https://storage.test/other.tar.gz", "filename": "other.tar.gz"}
        with patch.object(audio_downloader, "get_download_session", return_value=session), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")):
            with self.assertRaisesRegex(ValueError, "filename"):
                metadata.download_batch(self.item, "en", self.root, "test-key", ("validated.tsv",), 100)


class MetadataCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "datasets.json"
        self.manifest.write_text(json.dumps({"en": dataset()}))

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            code = metadata.main(list(args))
        return code, stdout.getvalue() + stderr.getvalue()

    def test_default_dry_run_lists_exact_six_manifest_locales_without_auth_or_http(self):
        with patch.object(audio_downloader, "load_api_key", side_effect=AssertionError("Unexpected key read")), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")):
            code, output = self.run_cli("--dry-run", "--data-dir", str(self.root))
        self.assertEqual(code, 0)
        for locale in ("zh-CN", "en", "es", "de", "it", "fr"):
            self.assertIn(f"[{locale}]", output)
        for locale in ("hi", "ar", "bn", "pt"):
            self.assertNotIn(f"[{locale}]", output)

    def test_local_archive_can_extract_and_match_without_credentials_or_network(self):
        clips = self.root / "english" / "clips"
        clips.mkdir(parents=True)
        (clips / "one.mp3").write_bytes(b"original audio")
        local_archive = self.root / "archive.tar.gz"
        local_archive.write_bytes(archive_bytes([
            ("release/en/validated.tsv", CLIP_TSV),
            ("release/en/clip_durations.tsv", DURATION_TSV),
            ("release/en/clips/one.mp3", b"must not replace original audio"),
        ]))
        with patch.object(audio_downloader, "load_api_key", side_effect=AssertionError("Unexpected key read")), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")):
            code, output = self.run_cli(
                "--dataset-manifest", str(self.manifest), "--languages", "en",
                "--data-dir", str(self.root), "--local-archive", str(local_archive),
                "--files", "validated.tsv", "clip_durations.tsv",
            )
        self.assertEqual(code, 0, output)
        destination = self.root / "metadata" / "en" / "exampledataset"
        self.assertEqual((destination / "validated.tsv").read_bytes(), CLIP_TSV)
        self.assertTrue((destination / "matched_clips.csv").is_file())
        self.assertTrue((destination / "summary.json").is_file())
        self.assertEqual((clips / "one.mp3").read_bytes(), b"original audio")
        # Matching can be repeated after recovery without touching credentials or HTTP.
        with patch.object(audio_downloader, "load_api_key", side_effect=AssertionError("Unexpected key read")), \
                patch.object(audio_downloader, "open_http", side_effect=AssertionError("Unexpected HTTP")):
            match_code, match_output = self.run_cli(
                "--dataset-manifest", str(self.manifest), "--languages", "en",
                "--data-dir", str(self.root), "--match-only",
            )
        self.assertEqual(match_code, 0, match_output)
        self.assertIn("Matched 1/1", match_output)


if __name__ == "__main__":
    unittest.main()
