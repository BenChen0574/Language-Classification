"""Offline timing checks; no real sleeps or network requests."""

import contextlib
from email.utils import formatdate
import importlib.util
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from data import download_common_voice as downloader


MODULE = Path(__file__).resolve().parents[1] / "data" / "request_pacing.py"
SPEC = importlib.util.spec_from_file_location("request_pacing", MODULE)
pacing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pacing)


class FakeClock:
    def __init__(self, monotonic=100.0, wall=1_800_000_000.0):
        self.monotonic = monotonic
        self.wall = wall
        self.sleeps = []

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.monotonic += duration
        self.wall += duration

    def make_pacer(self, state_path=None):
        return pacing.RequestPacer(
            state_path,
            clock=lambda: self.monotonic,
            wall_clock=lambda: self.wall,
            sleeper=self.sleep,
        )


class RequestPacerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.pacer = self.clock.make_pacer()
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def test_first_request_is_immediate(self):
        self.pacer.wait()
        self.assertEqual(self.clock.sleeps, [])

    def test_success_waits_sixty_seconds_after_completion(self):
        self.clock.sleep(25)  # Time spent downloading does not consume the cooldown.
        self.clock.sleeps.clear()
        completed_at = self.clock.monotonic
        self.pacer.finish()
        self.pacer.wait()
        self.assertGreaterEqual(self.clock.monotonic - completed_at, 60)
        self.assertTrue(all(duration <= 30 for duration in self.clock.sleeps))
        self.assertEqual(self.output.getvalue().count("Waiting"), 1)

    def test_failure_waits_two_minutes(self):
        completed_at = self.clock.monotonic
        self.pacer.finish(failed=True)
        self.pacer.wait()
        self.assertGreaterEqual(self.clock.monotonic - completed_at, 120)
        self.assertTrue(all(duration <= 30 for duration in self.clock.sleeps))

    def test_long_retry_after_takes_precedence(self):
        self.pacer.finish(failed=True, retry_after=245)
        self.pacer.wait()
        self.assertEqual(sum(self.clock.sleeps), 245)
        self.assertTrue(all(duration <= 30 for duration in self.clock.sleeps))

    def test_short_retry_after_does_not_shorten_failure_cooldown(self):
        self.pacer.finish(failed=True, retry_after=10)
        self.pacer.wait()
        self.assertEqual(sum(self.clock.sleeps), 120)

    def test_elapsed_time_is_subtracted_from_wait(self):
        self.pacer.finish()
        self.clock.sleep(25)
        self.clock.sleeps.clear()
        self.pacer.wait()
        self.assertEqual(sum(self.clock.sleeps), 35)

    def test_restart_preserves_remaining_cooldown_with_new_monotonic_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "nested" / "pacing.json"
            first = self.clock.make_pacer(state_path)
            first.finish(failed=True)
            state = json.loads(state_path.read_text())
            self.assertEqual(state["next_request_at"], self.clock.wall + 120)
            self.assertFalse(state_path.with_name("pacing.json.tmp").exists())
            restarted_clock = FakeClock(monotonic=10_000, wall=self.clock.wall + 35)
            restarted = restarted_clock.make_pacer(state_path)
            restarted.wait()
            self.assertEqual(sum(restarted_clock.sleeps), 85)

    def test_expired_restart_deadline_does_not_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "pacing.json"
            state_path.write_text(json.dumps({"next_request_at": self.clock.wall - 1}))
            pacer = self.clock.make_pacer(state_path)
            pacer.wait()
            self.assertEqual(self.clock.sleeps, [])

    def test_corrupted_state_keeps_conservative_failure_cooldown(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "pacing.json"
            state_path.write_text("not JSON")
            pacer = self.clock.make_pacer(state_path)
            pacer.wait()
            self.assertEqual(sum(self.clock.sleeps), 120)


class RetryAfterTests(unittest.TestCase):
    def test_numeric_and_lowercase_headers(self):
        self.assertEqual(pacing.retry_after_seconds({"Retry-After": "180"}), 180)
        self.assertEqual(pacing.retry_after_seconds({"retry-after": "2.5"}), 2.5)

    def test_http_date_uses_seconds_until_deadline(self):
        now = 1_800_000_000.0
        with patch.object(pacing.time, "time", return_value=now):
            self.assertEqual(pacing.retry_after_seconds({"Retry-After": formatdate(now + 240, usegmt=True)}), 240)
            self.assertEqual(pacing.retry_after_seconds({"Retry-After": formatdate(now - 60, usegmt=True)}), 0)

    def test_missing_or_invalid_values_are_ignored(self):
        for headers in (None, {}, {"Retry-After": "invalid"}, {"Retry-After": "-5"},
                        {"Retry-After": "nan"}, {"Retry-After": "inf"}):
            with self.subTest(headers=headers):
                self.assertIsNone(pacing.retry_after_seconds(headers))


class DownloaderPacingIntegrationTests(unittest.TestCase):
    def test_key_file_accepts_raw_and_labelled_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            key_file = Path(directory) / "key.txt"
            for contents in ("local-test-key\n", "API key: local-test-key\n"):
                with self.subTest(contents=contents):
                    key_file.write_text(contents)
                    self.assertEqual(downloader.load_key_file(key_file), "local-test-key")

    def test_key_file_rejects_empty_or_whitespace_separated_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            key_file = Path(directory) / "key.txt"
            for contents in ("", " \n", "API key: ", "first second", "first\nsecond", "API key: first\tsecond"):
                with self.subTest(contents=contents):
                    key_file.write_text(contents)
                    with self.assertRaisesRegex(RuntimeError, "single key with no whitespace"):
                        downloader.load_key_file(key_file)

    def test_env_file_accepts_quotes_comments_and_export_without_executing_text(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            env_file = Path(directory) / ".env"
            for assignment in ("MDC_API_KEY=local-test-key", "export MDC_API_KEY='local-test-key' # note"):
                with self.subTest(assignment=assignment):
                    env_file.write_text(assignment + "\nOTHER=$(do-not-execute)\n")
                    self.assertEqual(downloader.load_api_key(env_file), "local-test-key")
                    self.assertNotIn("MDC_API_KEY", os.environ)

    def test_exported_key_takes_precedence_over_env_file(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"MDC_API_KEY": "exported-key"}):
            env_file = Path(directory) / ".env"
            env_file.write_text("MDC_API_KEY=local-key\n")
            self.assertEqual(downloader.load_api_key(env_file), "exported-key")

    def test_manifest_preview_uses_pinned_ids_without_network_or_api_key(self):
        manifest = MODULE.parent / "common_voice_27.json"
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), \
                patch.object(downloader, "find_dataset") as catalog, \
                patch.object(downloader, "urlopen") as network, \
                patch.object(downloader, "load_api_key") as credential_loader, \
                contextlib.redirect_stdout(output):
            result = downloader.main([
                "--dry-run", "--dataset-manifest", str(manifest),
                "--languages", "zh-CN", "en", "--data-dir", directory,
            ])
        self.assertEqual(result, 0)
        self.assertIn("cmu5lcunh00qimh078sdd5so8", output.getvalue())
        self.assertIn("cmu5jplf300nwmh07iqvk9leo", output.getvalue())
        catalog.assert_not_called()
        network.assert_not_called()
        credential_loader.assert_not_called()
        self.assertIsNone(downloader.REQUEST_PACER)

    def test_transient_api_failure_waits_two_minutes_before_retry(self):
        clock = FakeClock()
        pacer = clock.make_pacer()
        call_times = []
        error = HTTPError("https://mozilladatacollective.com/api/datasets/example/download", 503,
                          "Service unavailable", {}, io.BytesIO(b'{"message":"Try later"}'))
        self.addCleanup(error.close)

        def response(request, timeout):
            call_times.append(clock.monotonic)
            if len(call_times) == 1:
                raise error
            return io.BytesIO(b'{"downloadUrl":"https://storage.example.test/archive.tar.gz"}')

        with downloader.paced_requests(pacer), patch.object(downloader, "urlopen", side_effect=response), \
                contextlib.redirect_stdout(io.StringIO()):
            result = downloader.api_request("/datasets/example/download", "test-key")
        self.assertIn("downloadUrl", result)
        self.assertEqual(len(call_times), 2)
        self.assertGreaterEqual(call_times[1] - call_times[0], 120)
        self.assertTrue(all(duration <= 30 for duration in clock.sleeps))

    def test_storage_get_waits_sixty_seconds_after_session_post(self):
        clock = FakeClock()
        pacer = clock.make_pacer()
        calls = []
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            member = tarfile.TarInfo("release/en/clips/one.mp3")
            member.size = 5
            archive.addfile(member, io.BytesIO(b"audio"))
        session = json.dumps({
            "downloadUrl": "https://storage.example.test/archive.tar.gz",
            "filename": "archive.tar.gz",
        }).encode()

        def response(request, timeout):
            calls.append((clock.monotonic, request))
            return io.BytesIO(session if len(calls) == 1 else buffer.getvalue())

        dataset = {
            "id": "example", "name": "Common Voice Scripted Speech 27.0 - English",
            "datasetUrl": "https://mozilladatacollective.com/datasets/example",
            "filename": "archive.tar.gz",
        }
        with tempfile.TemporaryDirectory() as directory, downloader.paced_requests(pacer), \
                patch.object(downloader, "urlopen", side_effect=response), \
                contextlib.redirect_stdout(io.StringIO()):
            downloader.download_language(dataset, "en", Path(directory), "test-key", 2_000)
            self.assertEqual((Path(directory) / "english/clips/one.mp3").read_bytes(), b"audio")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1].get_method(), "POST")
        self.assertEqual(calls[1][1].get_method(), "GET")
        self.assertGreaterEqual(calls[1][0] - calls[0][0], 60)
        self.assertIsNone(calls[1][1].get_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
