"""Offline checks for automatic bounded batches and retry cooldowns."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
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
from data.request_pacing import RequestPacer


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.wall = 1_800_000_000.0
        self.sleeps = []

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration
        self.wall += duration

    def pacer(self, state_path=None):
        return RequestPacer(state_path=state_path, clock=lambda: self.now,
                            wall_clock=lambda: self.wall, sleeper=self.sleep)


def dataset():
    return {"id": "test-dataset", "locale": "es", "name": "Common Voice Scripted Speech 27.0 - Spanish",
            "filename": "archive.tar.gz", "datasetUrl": "https://mozilladatacollective.com/datasets/test-dataset"}


def batch(*, complete=False, read=100, cached=100, audio=50, new_clips=0):
    return {"complete": complete, "stop_reason": "audio_limit" if complete else "download_limit",
            "audio_bytes": audio, "archive_bytes_read": read, "archive_cached_bytes": cached,
            "new_clips": new_clips}


class AutoDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = io.StringIO()
        redirect = redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        error_redirect = redirect_stderr(io.StringIO())
        error_redirect.__enter__()
        self.addCleanup(error_redirect.__exit__, None, None, None)

    def run_download(self, **options):
        return downloader.download_until_complete(dataset(), "es", self.root, "test-key", 500,
                                                   transfer_limit=100, **options)

    def test_incomplete_batches_continue_until_complete_without_manual_restart(self):
        results = [batch(cached=100), batch(cached=200), batch(complete=True, cached=0, audio=490)]
        with patch.object(downloader, "download_language", side_effect=results) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            self.run_download()
        self.assertEqual(download.call_count, 3)
        self.assertEqual(wait.call_count, 2)
        self.assertTrue(all(call.kwargs.get("transfer_limit") == 100 for call in download.call_args_list))

    def test_zero_new_clips_is_still_progress_when_archive_cache_grows(self):
        with patch.object(downloader, "download_language", side_effect=[
            batch(read=100, cached=200, audio=248, new_clips=0), batch(complete=True, audio=490)
        ]) as download, patch.object(downloader, "wait_for_resume") as wait:
            self.run_download()
        self.assertEqual(download.call_count, 2)
        wait.assert_called_once()

    def test_once_processes_only_one_incomplete_batch(self):
        with patch.object(downloader, "download_language", return_value=batch()) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            self.run_download(once=True)
        download.assert_called_once()
        wait.assert_not_called()

    def test_finished_language_does_not_wait_or_request_another_batch(self):
        with patch.object(downloader, "download_language", return_value=batch(complete=True, read=0)) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            self.run_download()
        download.assert_called_once()
        wait.assert_not_called()

    def test_quota_error_retries_and_passes_longer_server_delay(self):
        error = downloader.APIError(429, "Try later", retry_after=900)
        with patch.object(downloader, "download_language", side_effect=[error, batch(complete=True)]) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            self.run_download()
        self.assertEqual(download.call_count, 2)
        passed_delay = wait.call_args.args[0] if wait.call_args.args else wait.call_args.kwargs.get("retry_after")
        self.assertEqual(passed_delay, 900)

    def test_transient_connection_failure_retries_from_saved_progress(self):
        error = downloader.RetryableDownloadError("Connection lost")
        with patch.object(downloader, "download_language", side_effect=[error, batch(complete=True)]) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            self.run_download()
        self.assertEqual(download.call_count, 2)
        wait.assert_called_once()

    def test_permission_integrity_and_filesystem_errors_are_not_retried(self):
        errors = [downloader.APIError(403, "Terms required"), downloader.APIError(401, "Invalid key"),
                  RuntimeError("Archive checksum changed"), PermissionError("No disk access")]
        for error in errors:
            with self.subTest(error=error), patch.object(downloader, "download_language", side_effect=error) as download, \
                    patch.object(downloader, "wait_for_resume") as wait:
                with self.assertRaises(type(error)):
                    self.run_download()
                download.assert_called_once()
                wait.assert_not_called()

    def test_repeated_storage_auth_failures_do_not_refresh_forever(self):
        errors = [downloader.RetryableDownloadError("Expired storage URL", status=403),
                  downloader.RetryableDownloadError("Fresh storage URL denied", status=403)]
        with patch.object(downloader, "download_language", side_effect=errors) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            with self.assertRaises(RuntimeError):
                self.run_download()
        self.assertEqual(download.call_count, 2)
        wait.assert_called_once()

    def test_successful_incomplete_batch_without_received_bytes_stops(self):
        with patch.object(downloader, "download_language", return_value=batch(read=0)) as download, \
                patch.object(downloader, "wait_for_resume") as wait:
            with self.assertRaises(RuntimeError):
                self.run_download()
        download.assert_called_once()
        wait.assert_not_called()

    def test_ctrl_c_during_automatic_cooldown_exits_without_next_request(self):
        with patch.object(downloader, "download_language", return_value=batch()) as download, \
                patch.object(downloader, "wait_for_resume", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_download()
        download.assert_called_once()

    def test_cli_defaults_to_automatic_completion_and_once_opts_out(self):
        for flags, expected_once in (([], False), (["--once"], True)):
            with self.subTest(flags=flags), patch.object(downloader, "load_api_key", return_value="test-key"), \
                    patch.object(downloader, "resolve_dataset", return_value=dataset()), \
                    patch.object(downloader, "download_until_complete", return_value=batch(complete=True)) as download:
                result = downloader.main(["--languages", "es", "--data-dir", str(self.root), *flags])
                self.assertEqual(result, 0)
                self.assertEqual(download.call_args.kwargs["once"], expected_once)


class AutoCooldownTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.output = io.StringIO()
        redirect = redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_resume_wait_is_between_two_and_five_minutes(self):
        for delay in (120, 210, 300):
            with self.subTest(delay=delay):
                clock = FakeClock()
                with downloader.paced_requests(clock.pacer()), \
                        patch.object(downloader.random, "randint", return_value=delay) as choose:
                    downloader.wait_for_resume()
                choose.assert_called_once_with(120, 300)
                self.assertEqual(sum(clock.sleeps), delay)
                self.assertTrue(all(duration <= 30 for duration in clock.sleeps))

    def test_server_retry_after_can_extend_resume_wait_past_five_minutes(self):
        with downloader.paced_requests(self.clock.pacer()), \
                patch.object(downloader.random, "randint", return_value=180):
            downloader.wait_for_resume(retry_after=900)
        self.assertEqual(sum(self.clock.sleeps), 900)

    def test_scheduling_resume_never_shortens_existing_server_cooldown(self):
        pacer = self.clock.pacer()
        pacer.finish(failed=True, retry_after=900)
        with downloader.paced_requests(pacer), patch.object(downloader.random, "randint", return_value=120):
            downloader.wait_for_resume()
        self.assertEqual(sum(self.clock.sleeps), 900)

    def test_deferred_automatic_wait_is_preserved_across_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pacing.json"
            pacer = self.clock.pacer(path)
            pacer.defer(240)
            self.clock.sleep(40)
            self.clock.sleeps.clear()
            restarted = self.clock.pacer(path)
            restarted.wait()
        self.assertEqual(sum(self.clock.sleeps), 200)


class AutoRangeIntegrationTests(unittest.TestCase):
    def test_real_archive_continues_nonzero_ranges_until_audio_is_complete(self):
        entries = [("es/clips/first.mp3", b"a" * 1_000),
                   ("es/clips/second.mp3", random.Random(3).randbytes(20_000)),
                   ("es/clips/third.mp3", random.Random(4).randbytes(20_000))]
        compressed = io.BytesIO()
        with tarfile.open(fileobj=compressed, mode="w:gz") as archive:
            for name, content in entries:
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
        archive_bytes = compressed.getvalue()
        ranges = []

        class Response(io.BytesIO):
            status = 206

        @contextmanager
        def storage(request):
            start, end = (int(value) for value in re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
            end = min(end, len(archive_bytes) - 1)
            ranges.append((start, end))
            response = Response(archive_bytes[start:end + 1])
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(archive_bytes)}", "ETag": '"same"'}
            with response:
                yield response

        session = {"downloadUrl": "https://storage.test/archive.tar.gz", "filename": "archive.tar.gz",
                   "sizeBytes": len(archive_bytes), "checksum": "fixed-archive"}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(downloader, "get_download_session", return_value=session), \
                patch.object(downloader, "open_http", side_effect=storage), \
                patch.object(downloader, "wait_for_resume") as wait, redirect_stdout(io.StringIO()):
            root = Path(directory)
            downloader.download_until_complete(dataset(), "es", root, "test-key", 50_000, transfer_limit=9_000)
            state = json.loads((root / ".common_voice/es.json").read_text())
            self.assertTrue(state["complete"])
            self.assertFalse((root / ".common_voice/es.tar.gz.part").exists())
            clips = root / "spanish/clips"
            self.assertEqual(len(list(clips.iterdir())), 3)
            for name, content in entries:
                self.assertEqual((clips / Path(name).name).read_bytes(), content)
            self.assertEqual(wait.call_count, len(ranges) - 1)
        self.assertGreater(len(ranges), 1)
        for previous, current in zip(ranges, ranges[1:]):
            self.assertEqual(current[0], previous[1] + 1)
        self.assertTrue(all(end - start + 1 <= 9_000 for start, end in ranges))


if __name__ == "__main__":
    unittest.main()
