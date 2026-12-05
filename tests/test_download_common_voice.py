"""Offline checks for Common Voice subset limits and safe streaming extraction."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError


SCRIPT = Path(__file__).resolve().parents[1] / "data" / "download_common_voice.py"
SPEC = importlib.util.spec_from_file_location("download_common_voice", SCRIPT)
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


def archive_bytes(entries):
    """Build a real compressed archive; entries may be bytes or link targets."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, contents in entries:
            member = tarfile.TarInfo(name)
            if isinstance(contents, str):
                member.type = tarfile.SYMTYPE
                member.linkname = contents
                archive.addfile(member)
            else:
                member.size = len(contents)
                archive.addfile(member, io.BytesIO(contents))
    return buffer.getvalue()


def dataset(identifier, version="27.0", locale="en", organization="Mozilla Common Voice", **extra):
    item = {
        "id": identifier,
        "name": f"Common Voice Scripted Speech {version} - English",
        "locale": locale,
        "organization": {"name": organization},
        "datasetUrl": f"https://mozilladatacollective.com/datasets/{identifier}",
        "filename": "dataset.tar.gz",
    }
    item.update(extra)
    return item


class TrackingResponse(io.BytesIO):
    def __init__(self, contents):
        super().__init__(contents)
        self.requests = []

    def read(self, size=-1):
        self.requests.append(size)
        return super().read(size)


def http_error(status, body):
    if not isinstance(body, bytes):
        body = json.dumps(body).encode("utf-8")
    response = TrackingResponse(body)
    return HTTPError("https://mozilladatacollective.com/api/datasets/example/download", status,
                     "request denied", {}, response), response


class APIErrorTests(unittest.TestCase):
    def error(self, status, body):
        error, response = http_error(status, body)
        self.addCleanup(error.close)
        return error, response

    def test_api_preserves_specific_access_denial_message(self):
        error, response = self.error(403, {"message": "Your access request is awaiting approval."})
        with patch.object(downloader, "urlopen", side_effect=error):
            with self.assertRaises(downloader.APIError) as raised:
                downloader.api_request("/datasets/example/download", "test-api-key")
        self.assertEqual(raised.exception.status, 403)
        self.assertIn("403", str(raised.exception))
        self.assertIn("Your access request is awaiting approval.", str(raised.exception))
        self.assertTrue(response.closed)

    def test_error_detail_redacts_credentials_urls_and_control_characters(self):
        message = (
            "Terms not accepted.\n\x1b[31m secret-api-key "
            "Authorization: Bearer another-secret "
            "https://storage.example.test/archive?token=private-token"
        )
        error, _ = self.error(403, {"error": message})
        detail = downloader.read_api_error(error, "secret-api-key")
        self.assertIn("Terms not accepted.", detail)
        for sensitive in ("secret-api-key", "another-secret", "storage.example.test", "private-token"):
            self.assertNotIn(sensitive, detail)
        self.assertFalse(any(ord(character) < 32 or ord(character) == 127 for character in detail))

    def test_error_body_reads_are_bounded_and_long_details_are_capped(self):
        error, response = self.error(403, {"message": "x" * 2_000})
        detail = downloader.read_api_error(error, None)
        self.assertTrue(detail)
        self.assertLessEqual(len(detail), 500)
        self.assertTrue(response.requests)
        self.assertTrue(all(0 <= size <= 8_192 for size in response.requests))

    def test_non_json_and_non_string_errors_have_no_detail(self):
        for body in (b"<html>Access denied</html>", b"", ["unexpected"], {"message": {"token": "secret"}}):
            with self.subTest(body=body):
                error, _ = self.error(403, body)
                self.assertEqual(downloader.read_api_error(error, None), "")

    def test_missing_server_detail_keeps_actionable_403_fallback(self):
        error, _ = self.error(403, b"not JSON")
        with patch.object(downloader, "urlopen", side_effect=error):
            with self.assertRaises(downloader.APIError) as raised:
                downloader.api_request("/datasets/example/download", "test-api-key")
        message = str(raised.exception).lower()
        self.assertIn("403", message)
        self.assertIn("profile", message)
        self.assertIn("terms", message)
        self.assertIn("approv", message)

    def test_denied_download_includes_exact_page_and_never_calls_storage(self):
        item = dataset("exact-dataset-page")
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(downloader, "api_request", side_effect=downloader.APIError(403, "Access pending")), \
                    patch.object(downloader, "urlopen") as storage, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(downloader.APIError) as raised:
                    downloader.download_language(item, "en", Path(directory), "test-api-key", 1_000)
        self.assertEqual(raised.exception.status, 403)
        self.assertIn(item["datasetUrl"], str(raised.exception))
        self.assertIn("account used to create MDC_API_KEY", str(raised.exception))
        storage.assert_not_called()

    def test_denied_dataset_pages_are_summarized_after_all_languages(self):
        items = [dataset("english-page", locale="en"), dataset("spanish-page", locale="es")]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"MDC_API_KEY": "test-api-key"}), \
                patch.object(downloader, "find_dataset", side_effect=items), \
                patch.object(downloader, "download_language", side_effect=downloader.APIError(403, "Terms required")), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = downloader.main(["--languages", "en", "es"])
        output = stdout.getvalue() + stderr.getvalue()
        self.assertEqual(result, 1)
        for item in items:
            self.assertIn(item["datasetUrl"], output)


class StreamExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.language_dir = self.root / "english"
        self.work_dir = self.root / "work"
        self.work_dir.mkdir()

    def extract(self, contents, *, transfer_limit=1_000_000, audio_limit=1_000_000):
        response = TrackingResponse(contents)
        reader = downloader.LimitedReader(response, transfer_limit)
        result = downloader.extract_subset(reader, self.language_dir, audio_limit, self.work_dir)
        return result, response

    def test_reader_never_reads_beyond_transfer_limit(self):
        response = TrackingResponse(b"0123456789" * 10)
        reader = downloader.LimitedReader(response, 17)
        self.assertEqual(reader.read(12), b"012345678901")
        self.assertEqual(reader.read(100), b"23456")
        with self.assertRaises(downloader.DownloadLimitReached):
            reader.read(1)
        self.assertEqual(reader.bytes_read, 17)
        self.assertEqual(response.tell(), 17)
        self.assertEqual(response.requests, [12, 5])

    def test_audio_cap_keeps_complete_mp3s_only(self):
        contents = archive_bytes([
            ("release/en/validated.tsv", b"metadata"),
            ("release/en/clips/one.mp3", b"a" * 60),
            ("release/en/clips/two.mp3", b"b" * 60),
        ])
        result, _ = self.extract(contents, audio_limit=100)
        self.assertEqual(result["stop_reason"], "audio_limit")
        self.assertEqual(result["audio_bytes"], 60)
        self.assertEqual(result["new_clips"], 1)
        self.assertEqual((self.language_dir / "clips/one.mp3").read_bytes(), b"a" * 60)
        self.assertEqual([path.name for path in self.language_dir.rglob("*") if path.is_file()], ["one.mp3"])
        self.assertEqual(list(self.work_dir.iterdir()), [])

    def test_transfer_cap_mid_clip_discards_incomplete_clip(self):
        random_bytes = random.Random(42).randbytes(200_000)
        contents = archive_bytes([
            ("en/clips/one.mp3", b"a" * 1_000),
            ("en/clips/two.mp3", random_bytes),
        ])
        result, response = self.extract(contents, transfer_limit=8_192)
        self.assertEqual(result["stop_reason"], "download_limit")
        self.assertEqual(result["archive_bytes_read"], 8_192)
        self.assertEqual(response.tell(), 8_192)
        self.assertEqual(result["audio_bytes"], 1_000)
        self.assertEqual((self.language_dir / "clips/one.mp3").read_bytes(), b"a" * 1_000)
        self.assertFalse((self.language_dir / "clips/two.mp3").exists())
        self.assertEqual(list(self.work_dir.iterdir()), [])

    def test_damaged_archive_is_an_error_and_keeps_no_partial_clip(self):
        contents = archive_bytes([
            ("en/clips/one.mp3", b"a" * 1_000),
            ("en/clips/two.mp3", random.Random(7).randbytes(200_000)),
        ])
        with self.assertRaises((tarfile.TarError, EOFError)):
            self.extract(contents[:8_192], transfer_limit=1_000_000)
        self.assertEqual((self.language_dir / "clips/one.mp3").stat().st_size, 1_000)
        self.assertFalse((self.language_dir / "clips/two.mp3").exists())
        self.assertEqual(list(self.work_dir.iterdir()), [])

    def test_interruption_keeps_completed_clips_and_removes_partial_clip(self):
        class InterruptedResponse(TrackingResponse):
            def read(self, size=-1):
                if self.tell() >= 10_240:
                    raise KeyboardInterrupt
                return super().read(size)

        contents = archive_bytes([
            ("en/clips/one.mp3", b"a" * 1_000),
            ("en/clips/two.mp3", random.Random(12).randbytes(200_000)),
        ])
        reader = downloader.LimitedReader(InterruptedResponse(contents), 1_000_000)
        with self.assertRaises(KeyboardInterrupt):
            downloader.extract_subset(reader, self.language_dir, 1_000_000, self.work_dir)
        self.assertEqual((self.language_dir / "clips/one.mp3").read_bytes(), b"a" * 1_000)
        self.assertFalse((self.language_dir / "clips/two.mp3").exists())
        self.assertEqual(list(self.work_dir.iterdir()), [])

    def test_rerun_counts_and_skips_existing_clips(self):
        contents = archive_bytes([
            ("en/clips/one.mp3", b"a" * 60),
            ("en/clips/two.mp3", b"b" * 60),
        ])
        first, _ = self.extract(contents, audio_limit=100)
        second, _ = self.extract(contents, audio_limit=100)
        self.assertEqual(first["audio_bytes"], 60)
        self.assertEqual(second["audio_bytes"], 60)
        self.assertEqual(second["new_clips"], 0)
        self.assertEqual(downloader.directory_size(self.language_dir), 60)

    def test_archive_links_are_ignored(self):
        contents = archive_bytes([
            ("en/clips/link.mp3", "../../outside.mp3"),
            ("en/clips/one.mp3", b"valid audio"),
        ])
        result, _ = self.extract(contents)
        self.assertEqual(result["new_clips"], 1)
        self.assertFalse((self.language_dir / "clips/link.mp3").exists())

    def test_unsafe_member_paths_are_rejected(self):
        for name in ("../../outside.mp3", "/absolute.mp3", "en\\outside.mp3"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, "unsafe path"):
                    self.extract(archive_bytes([(name, b"unsafe")]))
        self.assertFalse((self.root / "outside.mp3").exists())

    def test_existing_target_symlink_is_rejected(self):
        clips = self.language_dir / "clips"
        clips.mkdir(parents=True)
        outside = self.root / "outside.mp3"
        outside.write_bytes(b"original")
        (clips / "one.mp3").symlink_to(outside)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.extract(archive_bytes([("en/clips/one.mp3", b"replacement")]))
        self.assertEqual(outside.read_bytes(), b"original")

    def test_output_directory_symlinks_are_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.language_dir.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.extract(archive_bytes([("en/clips/one.mp3", b"audio")]))
        self.language_dir.unlink()
        self.language_dir.mkdir()
        (self.language_dir / "clips").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.extract(archive_bytes([("en/clips/one.mp3", b"audio")]))
        self.assertEqual(list(outside.iterdir()), [])


class CatalogAndCLITests(unittest.TestCase):
    def test_latest_numeric_release_and_exact_official_locale(self):
        items = [
            dataset("older", "9.0"),
            dataset("current", "27.0"),
            dataset("wrong-locale", "99.0", locale="es"),
            dataset("third-party", "99.0", organization="Someone else"),
            dataset("paid", "99.0", pricing={"isPaid": True}),
            dataset("spontaneous", name="Common Voice Spontaneous Speech 99.0 - English"),
        ]
        with patch.object(downloader, "api_request", return_value={"items": items, "total": len(items)}) as request:
            self.assertEqual(downloader.find_dataset("en")["id"], "current")
        self.assertIn("locale=en", request.call_args.args[0])

    def test_catalog_pagination_and_explicit_release(self):
        pages = [
            {"items": [dataset("current", "27.0")], "total": 2},
            {"items": [dataset("older", "26.0")], "total": 2},
        ]
        with patch.object(downloader, "api_request", side_effect=pages) as request:
            self.assertEqual(downloader.find_dataset("en", "26.0")["id"], "older")
        self.assertEqual(request.call_count, 2)
        self.assertIn("page=2", request.call_args.args[0])

    def test_missing_locale_does_not_fall_back_to_another_language(self):
        with patch.object(downloader, "api_request", return_value={"items": [], "total": 0}):
            with self.assertRaisesRegex(RuntimeError, "zh-CN"):
                downloader.find_dataset("zh-CN")

    def test_cli_rejects_limits_over_500_before_any_request(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(downloader, "api_request") as request:
            with self.assertRaises(SystemExit) as error:
                downloader.main(["--dry-run", "--max-mb", "501"])
        self.assertEqual(error.exception.code, 2)
        request.assert_not_called()

    def test_completed_download_is_skipped_and_storage_request_has_no_api_key(self):
        contents = archive_bytes([("en/clips/one.mp3", b"a" * 60)])
        session = {"downloadUrl": "https://storage.example.test/archive.tar.gz", "filename": "archive.tar.gz"}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(downloader, "api_request", return_value=session) as api, patch.object(
                downloader, "urlopen", return_value=io.BytesIO(contents)
            ) as storage, contextlib.redirect_stdout(io.StringIO()):
                downloader.download_language(dataset("current"), "en", Path(directory), "secret-key", 2_000)
                downloader.download_language(dataset("current"), "en", Path(directory), "secret-key", 2_000)
            self.assertEqual(api.call_count, 1)
            self.assertEqual(storage.call_count, 1)
            request = storage.call_args.args[0]
            self.assertIsNone(request.get_header("Authorization"))
            self.assertEqual(request.get_header("Range"), "bytes=0-1999")
            self.assertEqual((Path(directory) / "english/clips/one.mp3").stat().st_size, 60)


if __name__ == "__main__":
    unittest.main()
