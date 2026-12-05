"""Offline checks for persistent Common Voice archive resumption."""

from contextlib import contextmanager, redirect_stdout
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import random
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from data import download_common_voice as downloader
from data.resumable_archive import CachedArchiveReader, DownloadLimitReached


def compressed_archive(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, contents in entries:
            member = tarfile.TarInfo(name)
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))
    return buffer.getvalue()


class Response(io.BytesIO):
    def __init__(self, contents, *, status=206, headers=None):
        super().__init__(contents)
        self.status = status
        self.headers = headers or {}

    def getcode(self):
        return self.status


class RangeServer:
    """An in-memory storage server which records only bounded range requests."""

    def __init__(self, contents):
        self.contents = contents
        self.requests = []
        self.responses = []

    @contextmanager
    def __call__(self, request):
        self.requests.append(request)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        if match is None:
            raise AssertionError("Expected a bounded Range header")
        start, end = (int(value) for value in match.groups())
        end = min(end, len(self.contents) - 1)
        response = Response(
            self.contents[start:end + 1],
            headers={
                "Content-Range": f"bytes {start}-{end}/{len(self.contents)}",
                "Content-Length": str(end - start + 1),
                "ETag": '"archive-v1"',
            },
        )
        self.responses.append(response)
        with response:
            yield response


def example_dataset():
    return {
        "id": "example-dataset",
        "name": "Common Voice Scripted Speech 27.0 - English",
        "locale": "en",
        "datasetUrl": "https://mozilladatacollective.com/datasets/example-dataset",
        "filename": "archive.tar.gz",
    }


class PersistentArchiveReaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "archive.tar.gz.part"

    def consume(self, reader, size=4):
        data = bytearray()
        while True:
            try:
                chunk = reader.read(size)
            except DownloadLimitReached:
                break
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def test_next_run_replays_cache_for_free_and_requests_only_missing_bytes(self):
        contents = b"abcdefghijklmnopqrstuvwxyz"
        server = RangeServer(contents)
        with CachedArchiveReader(self.cache, "https://storage.test/archive", 7, server,
                                 size_bytes=len(contents)) as first:
            self.assertEqual(self.consume(first), contents[:7])
            self.assertEqual(first.bytes_read, 7)
        self.assertEqual(self.cache.read_bytes(), contents[:7])
        with CachedArchiveReader(self.cache, "https://storage.test/archive", 5, server,
                                 size_bytes=len(contents)) as second:
            self.assertEqual(self.consume(second), contents[:12])
            self.assertEqual(second.bytes_read, 5)
            self.assertEqual(second.cached_bytes, 12)
        self.assertEqual(self.cache.read_bytes(), contents[:12])
        self.assertEqual([request.get_header("Range") for request in server.requests],
                         ["bytes=0-6", "bytes=7-11"])
        self.assertTrue(all(response.closed for response in server.responses))

    def test_full_local_archive_needs_no_storage_request(self):
        contents = b"a complete cached archive"
        self.cache.write_bytes(contents)
        server = RangeServer(contents)
        with CachedArchiveReader(self.cache, "https://storage.test/archive", 5, server,
                                 size_bytes=len(contents)) as reader:
            self.assertEqual(self.consume(reader), contents)
            self.assertEqual(reader.bytes_read, 0)
        self.assertEqual(server.requests, [])

    def test_ignored_resume_range_keeps_cache_unchanged(self):
        self.cache.write_bytes(b"prefix")

        @contextmanager
        def ignored_range(request):
            with Response(b"a replacement archive", status=200) as response:
                yield response

        with self.assertRaises(RuntimeError):
            with CachedArchiveReader(self.cache, "https://storage.test/archive", 20,
                                     ignored_range, size_bytes=30) as reader:
                self.consume(reader)
        self.assertEqual(self.cache.read_bytes(), b"prefix")

    def test_wrong_content_range_keeps_cache_unchanged(self):
        self.cache.write_bytes(b"prefix")

        @contextmanager
        def wrong_range(request):
            with Response(b"data", headers={"Content-Range": "bytes 0-3/30"}) as response:
                yield response

        with self.assertRaises(RuntimeError):
            with CachedArchiveReader(self.cache, "https://storage.test/archive", 20,
                                     wrong_range, size_bytes=30) as reader:
                self.consume(reader)
        self.assertEqual(self.cache.read_bytes(), b"prefix")

    def test_changed_archive_size_does_not_append_to_saved_prefix(self):
        self.cache.write_bytes(b"prefix")

        @contextmanager
        def changed_archive(request):
            with Response(b"data", headers={"Content-Range": "bytes 6-9/31"}) as response:
                yield response

        with self.assertRaises(RuntimeError):
            with CachedArchiveReader(self.cache, "https://storage.test/archive", 4,
                                     changed_archive, size_bytes=30) as reader:
                self.consume(reader)
        self.assertEqual(self.cache.read_bytes(), b"prefix")

    def test_resume_sends_saved_etag_as_if_range(self):
        contents = b"abcdefghijklmnopqrstuvwxyz"
        self.cache.write_bytes(contents[:6])
        server = RangeServer(contents)
        with CachedArchiveReader(self.cache, "https://storage.test/archive", 4, server,
                                 size_bytes=len(contents), etag='"archive-v1"') as reader:
            self.assertEqual(self.consume(reader), contents[:10])
        headers = {key.lower(): value for key, value in server.requests[0].header_items()}
        self.assertEqual(headers.get("if-range"), '"archive-v1"')

    def test_incomplete_read_partial_bytes_are_retained_for_next_range(self):
        class BrokenResponse(Response):
            def read(self, size=-1):
                raise IncompleteRead(b"abc", 4)

        @contextmanager
        def broken(request):
            with BrokenResponse(b"", headers={"Content-Range": "bytes 0-6/10"}) as response:
                yield response

        with CachedArchiveReader(self.cache, "https://storage.test/archive", 7, broken,
                                 size_bytes=10) as reader:
            with self.assertRaises(IncompleteRead):
                reader.read(7)
            self.assertEqual(reader.bytes_read, 3)
        self.assertEqual(self.cache.read_bytes(), b"abc")

    def test_keyboard_interrupt_keeps_received_prefix_and_closes_response(self):
        class InterruptedResponse(Response):
            calls = 0

            def read(self, size=-1):
                self.calls += 1
                if self.calls == 2:
                    raise KeyboardInterrupt
                return super().read(min(4, size))

        response = InterruptedResponse(b"abcdefgh", headers={"Content-Range": "bytes 0-7/10"})

        @contextmanager
        def interrupted(request):
            with response:
                yield response

        with self.assertRaises(KeyboardInterrupt):
            with CachedArchiveReader(self.cache, "https://storage.test/archive", 8, interrupted,
                                     size_bytes=10) as reader:
                self.consume(reader)
        self.assertEqual(self.cache.read_bytes(), b"abcd")
        self.assertTrue(response.closed)


class ResumableDownloadIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.state_path = self.root / ".common_voice/en.json"
        self.cache_path = self.root / ".common_voice/en.tar.gz.part"
        self.entries = [
            ("release/en/clips/one.mp3", b"a" * 1_000),
            ("release/en/clips/two.mp3", random.Random(3).randbytes(20_000)),
            ("release/en/clips/three.mp3", random.Random(4).randbytes(20_000)),
        ]
        self.archive = compressed_archive(self.entries)
        self.server = RangeServer(self.archive)
        self.session = {
            "downloadUrl": "https://storage.test/archive.tar.gz",
            "filename": "archive.tar.gz",
            "sizeBytes": len(self.archive),
            "checksum": "same-archive-identity",
        }

    def download(self, *, limit=50_000, transfer_limit=9_000):
        with patch.object(downloader, "api_request", return_value=self.session), \
                patch.object(downloader, "open_http", side_effect=self.server), \
                redirect_stdout(io.StringIO()):
            downloader.download_language(example_dataset(), "en", self.root, "secret", limit,
                                         transfer_limit=transfer_limit)

    def test_two_invocations_resume_mid_clip_without_duplicate_or_partial_audio(self):
        self.download()
        first_state = json.loads(self.state_path.read_text())
        self.assertFalse(first_state["complete"])
        self.assertEqual(first_state["stop_reason"], "download_limit")
        self.assertEqual(self.cache_path.stat().st_size, 9_000)
        self.assertEqual((self.root / "english/clips/one.mp3").read_bytes(), b"a" * 1_000)
        self.assertFalse((self.root / "english/clips/two.mp3").exists())
        self.download(transfer_limit=50_000)
        state = json.loads(self.state_path.read_text())
        self.assertTrue(state["complete"])
        self.assertEqual(state["stop_reason"], "archive_finished")
        clips = self.root / "english/clips"
        for name, contents in self.entries:
            self.assertEqual((clips / Path(name).name).read_bytes(), contents)
        self.assertEqual(len(list(clips.iterdir())), 3)
        self.assertEqual(self.server.requests[1].get_header("Range").split("-")[0], "bytes=9000")
        self.assertFalse(self.cache_path.exists())
        self.assertEqual(list((self.root / "english").rglob("*.part")), [])

    def test_legacy_download_limit_complete_flag_does_not_skip_underfilled_language(self):
        clips = self.root / "english/clips"
        clips.mkdir(parents=True)
        (clips / "one.mp3").write_bytes(b"a" * 1_000)
        self.state_path.parent.mkdir(parents=True)
        self.state_path.write_text(json.dumps({
            "dataset_id": example_dataset()["id"],
            "complete": True,
            "audio_bytes": 1_000,
            "limit_bytes": 50_000,
            "stop_reason": "download_limit",
        }))
        self.download(transfer_limit=50_000)
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(len(list(clips.glob("*.mp3"))), 3)
        self.assertTrue(json.loads(self.state_path.read_text())["complete"])

    def test_saved_audio_cap_remains_fixed_while_transfer_budget_changes(self):
        self.download(limit=30_000)
        self.download(limit=30_000, transfer_limit=50_000)
        state = json.loads(self.state_path.read_text())
        self.assertTrue(state["complete"])
        self.assertEqual(state["stop_reason"], "audio_limit")
        clips = list((self.root / "english/clips").glob("*.mp3"))
        self.assertEqual(len(clips), 2)
        self.assertEqual(sum(clip.stat().st_size for clip in clips), 21_000)
        self.assertLessEqual(state["audio_bytes"], 30_000)
        self.assertFalse(self.cache_path.exists())

    def test_keyboard_interrupt_persists_cache_offset_and_complete_clips_for_resume(self):
        class InterruptedResponse(Response):
            calls = 0

            def read(self, size=-1):
                self.calls += 1
                if self.calls > 1:
                    raise KeyboardInterrupt
                return super().read(min(size, 9_000))

        response = InterruptedResponse(self.archive, headers={
            "Content-Range": f"bytes 0-{len(self.archive) - 1}/{len(self.archive)}",
            "ETag": '"archive-v1"',
        })

        @contextmanager
        def interrupted(request):
            with response:
                yield response

        with patch.object(downloader, "api_request", return_value=self.session), \
                patch.object(downloader, "open_http", side_effect=interrupted), \
                redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            downloader.download_language(example_dataset(), "en", self.root, "secret", 50_000,
                                         transfer_limit=50_000)
        state = json.loads(self.state_path.read_text())
        self.assertFalse(state["complete"])
        self.assertEqual(state["archive_cached_bytes"], 9_000)
        self.assertEqual(state["archive_bytes_read"], 9_000)
        self.assertEqual(state["audio_bytes"], 1_000)
        self.assertEqual(self.cache_path.stat().st_size, 9_000)
        self.assertTrue(response.closed)
        self.assertFalse((self.root / "english/clips/two.mp3").exists())
        self.download(transfer_limit=50_000)
        self.assertTrue(self.server.requests[0].get_header("Range").startswith("bytes=9000-"))
        self.assertEqual(len(list((self.root / "english/clips").glob("*.mp3"))), 3)

    def test_orphan_cache_is_preserved_without_requesting_download_access(self):
        self.cache_path.parent.mkdir(parents=True)
        self.cache_path.write_bytes(self.archive[:100])
        with patch.object(downloader, "api_request") as api, \
                patch.object(downloader, "open_http") as storage, \
                self.assertRaisesRegex(RuntimeError, "resume metadata"):
            downloader.download_language(example_dataset(), "en", self.root, "secret", 50_000)
        self.assertEqual(self.cache_path.read_bytes(), self.archive[:100])
        api.assert_not_called()
        storage.assert_not_called()

    def test_changed_checksum_rejects_append_and_keeps_cached_prefix_and_clips(self):
        self.download()
        saved_prefix = self.cache_path.read_bytes()
        self.session["checksum"] = "a-different-archive"
        with self.assertRaisesRegex(RuntimeError, "checksum changed"):
            self.download(transfer_limit=50_000)
        self.assertEqual(self.cache_path.read_bytes(), saved_prefix)
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual((self.root / "english/clips/one.mp3").read_bytes(), b"a" * 1_000)

    def test_session_url_is_reused_until_expired_then_refreshed(self):
        state_dir = self.state_path.parent
        state_dir.mkdir()
        session_path = state_dir / "en.session.json"
        reusable = dict(self.session, expiresAt="2099-01-01T00:00:00Z")
        session_path.write_text(json.dumps({"dataset_id": example_dataset()["id"], "session": reusable}))
        with patch.object(downloader, "api_request", return_value=self.session) as api, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(downloader.get_download_session(example_dataset(), "en", state_dir, "secret"), reusable)
            api.assert_not_called()
            reusable["expiresAt"] = "2000-01-01T00:00:00Z"
            session_path.write_text(json.dumps({"dataset_id": example_dataset()["id"], "session": reusable}))
            self.assertEqual(downloader.get_download_session(example_dataset(), "en", state_dir, "secret"), self.session)
            api.assert_called_once()


if __name__ == "__main__":
    unittest.main()
