#!/usr/bin/env python3
"""Download bounded Common Voice MP3 subsets using a Mozilla Data Collective key.

Python 3.10+, standard library only. See data/README.md for setup and limits.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from http.client import HTTPException, IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import random
import shlex
import sys
import tarfile
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

try:
    from data.request_pacing import RequestPacer, retry_after_seconds
    from data.resumable_archive import CachedArchiveReader, DownloadLimitReached
except ImportError:
    from request_pacing import RequestPacer, retry_after_seconds
    from resumable_archive import CachedArchiveReader, DownloadLimitReached


API_URL = "https://mozilladatacollective.com/api"
MAX_BYTES = 500_000_000  # Decimal MB, not MiB.
CHUNK_SIZE = 64 * 1024
LANGUAGES = {
    "zh-CN": "chinese_china",
    "en": "english",
    "es": "spanish",
    "de": "german",
    "it": "italian",
    "fr": "french",
    "hi": "hindi",
    "ar": "arabic",
    "bn": "bengali",
    "pt": "portuguese",
}
RELEASE_PATTERN = re.compile(r"^Common Voice Scripted Speech (\d+(?:\.\d+)*)\s*-", re.I)
REQUEST_PACER = None


class APIError(RuntimeError):
    def __init__(self, status: int, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class RetryableDownloadError(RuntimeError):
    """A temporary transfer failure with resumable progress already saved."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class LimitedReader:
    """Never ask the HTTP response for more than the remaining byte budget."""

    def __init__(self, response, limit: int):
        self.response = response
        self.limit = limit
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.bytes_read
        if remaining <= 0:
            raise DownloadLimitReached
        try:
            data = self.response.read(min(remaining, size) if size >= 0 else remaining)
        except IncompleteRead as exc:
            self.bytes_read += len(exc.partial)
            raise
        self.bytes_read += len(data)
        return data


@contextmanager
def open_http(request: Request):
    """Space every HTTP call, including the presigned storage download."""
    if REQUEST_PACER is not None:
        REQUEST_PACER.wait()
    try:
        with urlopen(request, timeout=60) as response:
            yield response
    except BaseException as exc:
        if REQUEST_PACER is not None:
            delay = retry_after_seconds(exc.headers) if isinstance(exc, HTTPError) else None
            REQUEST_PACER.finish(failed=True, retry_after=delay)
        raise
    else:
        if REQUEST_PACER is not None:
            REQUEST_PACER.finish()


def load_api_key(env_file: Path) -> str:
    """Read only MDC_API_KEY; never execute a .env file or print its contents."""
    exported = os.environ.get("MDC_API_KEY", "").strip()
    if exported:
        return exported
    if not env_file.is_file():
        return ""
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"^\s*(?:export\s+)?MDC_API_KEY\s*=\s*(.*)$", line)
        if match:
            try:
                values = shlex.split(match.group(1), comments=True)
            except ValueError:
                raise RuntimeError("Invalid MDC_API_KEY assignment in the local .env file.") from None
            if len(values) > 1:
                raise RuntimeError("MDC_API_KEY must be a single value in the local .env file.")
            return values[0].strip() if values else ""
    return ""


def load_key_file(path: Path) -> str:
    """Read a raw or labelled API key, without printing its contents."""
    key = path.read_text(encoding="utf-8-sig").strip()
    label, separator, value = key.partition(":")
    if separator and re.sub(r"[^a-z]", "", label.lower()) in {"mdcapikey", "apikey", "key", "api", "authorization"}:
        key = value.strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
        key = key[1:-1]
    if not key or any(character.isspace() for character in key):
        raise RuntimeError("The API key file must contain a single key with no whitespace.")
    return key


@contextmanager
def paced_requests(pacer: RequestPacer):
    global REQUEST_PACER
    previous = REQUEST_PACER
    REQUEST_PACER = pacer
    try:
        yield
    finally:
        REQUEST_PACER = previous


def load_manifest(path: Path, locales: list[str], release: str | None) -> dict:
    datasets = json.loads(path.read_text(encoding="utf-8"))
    for locale in locales:
        dataset = datasets.get(locale) if isinstance(datasets, dict) else None
        if not isinstance(dataset, dict) or not re.fullmatch(r"[a-z0-9]+", dataset.get("id", "")):
            raise RuntimeError(f"The dataset manifest has no valid entry for {locale}.")
        if dataset.get("locale") != locale or not isinstance(dataset.get("name"), str):
            raise RuntimeError(f"The dataset manifest has invalid language metadata for {locale}.")
        if release is not None and dataset.get("release") != release:
            raise RuntimeError(f"The manifest entry for {locale} is not release {release}.")
        dataset["datasetUrl"] = f"https://mozilladatacollective.com/datasets/{dataset['id']}"
    return datasets


def read_api_error(error: HTTPError, api_key: str | None = None) -> str:
    """Read Mozilla's error message without logging credentials or response dumps."""
    try:
        payload = json.loads(error.read(8192))
    except (ValueError, OSError, HTTPException):
        return ""
    if not isinstance(payload, dict):
        return ""
    detail = next(
        (payload[field] for field in ("message", "error")
         if isinstance(payload.get(field), str) and payload[field].strip()),
        "",
    )
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    detail = "".join(character if character.isprintable() else " " for character in detail)
    detail = re.sub(r"(?i)\bBearer\s+[^\s,;\"']+", "Bearer [redacted]", detail)
    detail = re.sub(r"https?://[^\s<>\"']+", "[URL omitted]", detail, flags=re.I)
    return " ".join(detail.split())[:500]


def api_request(path: str, api_key: str | None = None) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "language-classification/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
    request = Request(API_URL + path, headers=headers, method="POST" if api_key else "GET")
    for attempt in range(3):
        try:
            with open_http(request) as response:
                payload = json.load(response)
                if not isinstance(payload, dict):
                    raise RuntimeError("Mozilla returned an unexpected JSON response.")
            return payload
        except HTTPError as exc:
            status = exc.code
            retry_after = retry_after_seconds(exc.headers)
            try:
                detail = read_api_error(exc, api_key)
            finally:
                exc.close()
            messages = {
                401: "Invalid MDC_API_KEY. Create or check your Mozilla Data Collective API key.",
                402: "This dataset requires payment; choose a free Common Voice release.",
                403: "HTTP 403: Download access denied. Complete your Mozilla profile, accept this release's terms, and check any pending access approval on the website.",
                404: "The dataset or API endpoint was not found.",
                410: "This dataset is no longer available.",
                429: "Mozilla's rate/download quota was reached. Rerun later to finish remaining languages.",
            }
            # Retry transient API failures only. Permission errors need account action.
            if (status == 429 or status >= 500) and attempt < 2 and (retry_after or 0) <= 600:
                print(f"    API HTTP {status}; retrying after the cooldown (attempt {attempt + 2}/3).", flush=True)
                if REQUEST_PACER is None:
                    time.sleep(max(120, retry_after or 0))
                continue
            message = f"HTTP {status}: {detail}" if detail else messages.get(status, f"Mozilla API returned HTTP {status}.")
            raise APIError(status, message, retry_after=retry_after) from None
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            if attempt < 2:
                print(f"    API connection failed; retrying after the cooldown (attempt {attempt + 2}/3).", flush=True)
                if REQUEST_PACER is None:
                    time.sleep(120)
                continue
            raise RetryableDownloadError("Cannot reach Mozilla Data Collective; saved progress will be resumed.") from exc
    raise RuntimeError("Mozilla API request failed.")


def find_dataset(locale: str, release: str | None = None) -> dict:
    """Resolve the latest official Scripted Speech release for this exact locale."""
    candidates = []
    page = 1
    seen = set()
    while True:
        query = urlencode({"q": "Common Voice", "locale": locale, "limit": 100, "page": page})
        payload = api_request("/datasets?" + query)
        items = payload.get("items")
        if not isinstance(items, list):
            raise RuntimeError("Mozilla catalog response has no items list.")
        if not items:
            break
        new_items = [item for item in items if item["id"] not in seen]
        if not new_items:
            raise RuntimeError("Mozilla catalog pagination repeated a page.")
        for item in new_items:
            seen.add(item["id"])
            match = RELEASE_PATTERN.match(item.get("name", ""))
            organization = item.get("organization") or {}
            if (
                match
                and item.get("locale") == locale
                and organization.get("name") == "Mozilla Common Voice"
                and not item.get("isPaid", False)
                and not (item.get("pricing") or {}).get("isPaid", False)
                and (release is None or match.group(1) == release)
            ):
                version = tuple(int(part) for part in match.group(1).split("."))
                candidates.append((version, item))
        if len(seen) >= int(payload["total"]):
            break
        page += 1
    if not candidates:
        suffix = f" release {release}" if release else ""
        raise RuntimeError(f"No official Common Voice Scripted Speech{suffix} dataset for {locale}.")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def directory_size(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def extract_subset(reader: LimitedReader | CachedArchiveReader, language_dir: Path, max_bytes: int, work_dir: Path) -> dict:
    """Stream a tar.gz and atomically save complete MP3s, within both budgets."""
    audio_bytes = directory_size(language_dir)
    if audio_bytes > max_bytes:
        raise RuntimeError(f"{language_dir} already exceeds the requested size limit.")
    clips_dir = language_dir / "clips"
    if language_dir.is_symlink() or clips_dir.is_symlink():
        raise RuntimeError("The language output directory must not be a symlink.")
    clips_dir.mkdir(parents=True, exist_ok=True)
    new_clips = 0
    reason = "archive_finished"
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                source_path = PurePosixPath(member.name)
                if source_path.is_absolute() or ".." in source_path.parts or "\\" in member.name:
                    raise RuntimeError("The archive contains an unsafe path.")
                # Never extract archive links, directories, metadata, or arbitrary files.
                if not member.isfile() or source_path.suffix.lower() != ".mp3":
                    continue
                if member.size <= 0:
                    continue
                target = clips_dir / source_path.name
                if target.is_symlink():
                    raise RuntimeError(f"Refusing to overwrite a symlink: {target}")
                if target.exists():
                    if target.stat().st_size != member.size:
                        raise RuntimeError(f"Existing clip has a different size: {target}")
                    continue
                if member.size > max_bytes - audio_bytes:
                    reason = "audio_limit"
                    break
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError("Cannot read an audio member in the archive.")
                # Keep temporary files outside the language folder and never keep a partial MP3.
                with tempfile.TemporaryDirectory(dir=work_dir) as clip_work:
                    partial_path = Path(clip_work) / "clip.part"
                    with source, partial_path.open("wb") as partial:
                        remaining = member.size
                        while remaining:
                            chunk = source.read(min(CHUNK_SIZE, remaining))
                            if not chunk:
                                raise tarfile.ReadError("Unexpected end of an audio clip.")
                            partial.write(chunk)
                            remaining -= len(chunk)
                    partial_path.replace(target)
                audio_bytes += member.size
                new_clips += 1
                if new_clips % 100 == 0:
                    print(f"    {new_clips} new clips; {audio_bytes / 1_000_000:.1f} MB saved", flush=True)
                if audio_bytes >= max_bytes:
                    reason = "audio_limit"
                    break
    except DownloadLimitReached:
        reason = "download_limit"
    except (tarfile.ReadError, EOFError):
        if reader.bytes_read < reader.limit:
            raise
        reason = "download_limit"
    return {
        "audio_bytes": audio_bytes,
        "archive_bytes_read": reader.bytes_read,
        "new_clips": new_clips,
        "stop_reason": reason,
    }


def write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.touch(mode=0o600, exist_ok=True)
    temporary.chmod(0o600)
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_download_session(dataset: dict, locale: str, state_dir: Path, api_key: str) -> dict:
    """Reuse an unexpired signed URL to avoid another API download-session call."""
    path = state_dir / f"{locale}.session.json"
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            session = saved["session"]
            expires = datetime.fromisoformat(session["expiresAt"].replace("Z", "+00:00"))
            if (saved["dataset_id"] == dataset["id"] and expires.tzinfo is not None
                    and expires.timestamp() - time.time() > 60
                    and urlsplit(session["downloadUrl"]).scheme == "https"):
                print("    Reusing an unexpired download session.", flush=True)
                return session
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    session = api_request(f"/datasets/{dataset['id']}/download", api_key)
    if session.get("expiresAt") and urlsplit(session.get("downloadUrl", "")).scheme == "https":
        write_state(path, {"dataset_id": dataset["id"], "session": session})
    return session


def download_language(dataset: dict, locale: str, data_dir: Path, api_key: str, limit: int,
                      transfer_limit: int | None = None) -> dict:
    language_dir = data_dir / LANGUAGES[locale]
    state_dir = data_dir / ".common_voice"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / f"{locale}.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    cache_path = state_dir / f"{locale}.tar.gz.part"
    if cache_path.is_symlink():
        raise RuntimeError("The archive cache must not be a symlink.")
    if cache_path.exists() and cache_path.stat().st_size and (
        state.get("dataset_id") != dataset["id"] or state.get("resume_version") != 1
    ):
        raise RuntimeError("The archive cache has no matching resume metadata. It was kept; use a new --data-dir.")
    saved_bytes = directory_size(language_dir)
    if saved_bytes > limit:
        raise RuntimeError(f"Existing files in {language_dir} exceed the limit; choose another --data-dir.")
    if state and state.get("dataset_id") != dataset["id"]:
        raise RuntimeError("This folder contains another release. Use --release or a different --data-dir.")
    # Older versions marked any nonempty subset complete, including transfer-cap
    # stops. Reopen those automatically when the saved audio is below the target.
    if (state.get("complete") and state.get("stop_reason") in ("audio_limit", "archive_finished")
            and state.get("audio_bytes") == saved_bytes and state.get("limit_bytes") == limit):
        print(f"    Already downloaded: {saved_bytes / 1_000_000:.1f} MB; skipping.")
        return {**state, "complete": True, "audio_bytes": saved_bytes, "archive_bytes_read": 0}
    if saved_bytes >= limit:
        print("    Existing files have reached the size limit; skipping.")
        return {**state, "complete": True, "stop_reason": "audio_limit", "audio_bytes": saved_bytes,
                "archive_bytes_read": 0}
    print(f"    Dataset page: {dataset['datasetUrl']}", flush=True)
    try:
        session = get_download_session(dataset, locale, state_dir, api_key)
    except APIError as exc:
        if exc.status != 403:
            raise
        raise APIError(
            403,
            f"{exc}\n    Dataset access page: {dataset['datasetUrl']}\n"
            "    Sign in with the account used to create MDC_API_KEY. Complete any profile, "
            "terms, or access-request steps shown on that page; these cannot be completed through the download API.",
        ) from None
    download_url = session.get("downloadUrl", "")
    if urlsplit(download_url).scheme != "https":
        raise RuntimeError("Mozilla did not return an HTTPS download URL.")
    filename = session.get("filename") or dataset.get("filename", "")
    if not filename.endswith((".tar.gz", ".tgz")):
        raise RuntimeError(f"Expected a tar.gz archive, received {filename!r}.")
    checksum = session.get("checksum") or dataset.get("checksum")
    archive_size = session.get("sizeBytes") or dataset.get("sizeBytes") or state.get("archive_size")
    archive_size = int(archive_size) if archive_size is not None else None
    if archive_size is not None and archive_size <= 0:
        raise RuntimeError("Mozilla returned an invalid archive size.")
    if cache_path.exists():
        if checksum and state.get("archive_checksum") and checksum != state["archive_checksum"]:
            raise RuntimeError("The archive checksum changed. The existing cache and clips were kept; use a new --data-dir.")
        if archive_size and state.get("archive_size") and archive_size != state["archive_size"]:
            raise RuntimeError("The archive size changed. The existing cache and clips were kept; use a new --data-dir.")
    elif saved_bytes:
        print(f"    Keeping {saved_bytes / 1_000_000:.1f} MB of existing audio; "
              "rebuilding the missing archive cache once before new bytes can be resumed.", flush=True)
    previous_transfer = state.get("archive_bytes_total", 0)
    state.update({
        "dataset_id": dataset["id"],
        "dataset_name": dataset["name"],
        "dataset_url": dataset["datasetUrl"],
        "locale": locale,
        "limit_bytes": limit,
        "complete": False,
        "resume_version": 1,
        "archive_checksum": checksum,
        "archive_size": archive_size,
    })
    write_state(state_path, state)
    reader = CachedArchiveReader(cache_path, download_url, transfer_limit or limit, open_http,
                                 size_bytes=archive_size, etag=state.get("archive_etag"))
    result = None
    try:
        with reader, tempfile.TemporaryDirectory(dir=state_dir) as work:
            result = extract_subset(reader, language_dir, limit, Path(work))
    except HTTPError as exc:
        code = exc.code
        retry_after = retry_after_seconds(exc.headers)
        exc.close()
        if code in (401, 403):
            (state_dir / f"{locale}.session.json").unlink(missing_ok=True)
        if code in (401, 403, 408, 429) or code >= 500:
            raise RetryableDownloadError(f"Storage returned HTTP {code}; cached bytes and complete clips were kept.",
                                         status=code, retry_after=retry_after) from None
        raise RuntimeError(f"Storage returned HTTP {code}; cached bytes and complete clips were kept.") from None
    except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
        raise RetryableDownloadError("Storage connection failed; cached bytes and complete clips were kept.") from exc
    finally:
        state.update(audio_bytes=directory_size(language_dir), archive_bytes_read=reader.bytes_read,
                     archive_bytes_total=previous_transfer + reader.bytes_read,
                     archive_cached_bytes=reader.cached_bytes, archive_etag=reader.etag,
                     archive_size=reader.size_bytes, complete=False)
        if result is not None:
            state.update(result)
            state["complete"] = result["stop_reason"] in ("audio_limit", "archive_finished")
        write_state(state_path, state)
    if state["complete"]:
        cache_path.unlink(missing_ok=True)
        state["archive_cached_bytes"] = 0
        write_state(state_path, state)
    print(
        f"    Saved {result['audio_bytes'] / 1_000_000:.1f} MB total "
        f"({result['new_clips']} new clips); read {reader.bytes_read / 1_000_000:.1f} MB "
        f"of new archive data; {state['archive_cached_bytes'] / 1_000_000:.1f} MB cached; {result['stop_reason']}.",
        flush=True,
    )
    return state


def is_retryable(exc: Exception) -> bool:
    return isinstance(exc, RetryableDownloadError) or (
        isinstance(exc, APIError) and (exc.status in (408, 429) or exc.status >= 500)
    )


def wait_for_resume(retry_after: float | None = None) -> None:
    """Pause 2–5 minutes, honoring any longer server or persisted cooldown."""
    delay = max(random.randint(120, 300), retry_after or 0)
    print(f"    Automatically resuming after a cooldown of at least {delay:.0f} seconds. Ctrl+C pauses safely.", flush=True)
    if REQUEST_PACER is not None:
        REQUEST_PACER.defer(delay)
        REQUEST_PACER.wait()
    else:
        deadline = time.monotonic() + delay
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(30, remaining))


def download_until_complete(dataset: dict, locale: str, data_dir: Path, api_key: str, limit: int,
                            transfer_limit: int | None = None, once: bool = False) -> dict:
    """Continue cached batches until this language reaches its audio target."""
    batch = 0
    auth_failures = 0
    while True:
        batch += 1
        print(f"    Batch {batch}: checking for missing audio (target {limit / 1_000_000:.1f} MB).", flush=True)
        try:
            result = download_language(dataset, locale, data_dir, api_key, limit, transfer_limit=transfer_limit)
        except (APIError, RetryableDownloadError) as exc:
            if once or not is_retryable(exc):
                raise
            if isinstance(exc, RetryableDownloadError) and exc.status in (401, 403):
                auth_failures += 1
                if auth_failures >= 2:
                    raise RuntimeError("Storage denied refreshed download links repeatedly. Check dataset access; the cache was kept.") from None
            print(f"    Temporary download failure: {exc}", file=sys.stderr, flush=True)
            wait_for_resume(exc.retry_after)
            continue
        if result["complete"]:
            return result
        if once:
            print("    Below the audio target; --once stops after this batch. Rerun to continue.", flush=True)
            return result
        # Zero new clips is normal while rebuilding the old archive prefix.
        # Zero new archive bytes is not progress and should not retry forever.
        if result.get("archive_bytes_read", 0) <= 0:
            raise RuntimeError("No new archive bytes were received. The cache was kept; check the storage response before retrying.")
        auth_failures = 0
        print("    Batch transfer limit reached; audio is below the target. Keeping the cache for the next batch.", flush=True)
        wait_for_resume()


def resolve_dataset(locale: str, release: str | None, once: bool) -> dict:
    while True:
        try:
            return find_dataset(locale, release)
        except (APIError, RetryableDownloadError) as exc:
            if once or not is_retryable(exc):
                raise
            print(f"    Temporary catalog failure: {exc}", file=sys.stderr, flush=True)
            wait_for_resume(exc.retry_after)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Output directory (default: the directory containing this script).")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES),
                        help="Locale codes to download (default: all ten requested languages).")
    parser.add_argument("--max-mb", type=int, default=500, metavar="1..500",
                        help="Saved-audio target per language in decimal MB (default: 500).")
    parser.add_argument("--download-mb", type=int, metavar="1..500",
                        help="Maximum NEW archive bytes per batch, in MB (default: --max-mb).")
    parser.add_argument("--once", action="store_true", help="Download only one batch per language instead of automatically continuing.")
    parser.add_argument("--release", help="Use a specific release, for example 27.0 (default: latest per language).")
    parser.add_argument("--dataset-manifest", type=Path, help="Use exact dataset IDs from a JSON manifest instead of searching the catalog.")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parent.parent / ".env",
                        help="Read MDC_API_KEY here if not exported (default: project-root .env).")
    parser.add_argument("--api-key-file", type=Path, help="Read a file containing just the API key instead of a KEY=value assignment.")
    parser.add_argument("--dry-run", action="store_true", help="List matching datasets without downloading audio or requiring a key.")
    args = parser.parse_args(argv)
    if not 1 <= args.max_mb <= 500:
        parser.error("--max-mb must be between 1 and 500.")
    if args.download_mb is not None and not 1 <= args.download_mb <= 500:
        parser.error("--download-mb must be between 1 and 500.")
    try:
        api_key = "" if args.dry_run else (load_key_file(args.api_key_file) if args.api_key_file else load_api_key(args.env_file))
        datasets = load_manifest(args.dataset_manifest, args.languages, args.release) if args.dataset_manifest else None
    except (RuntimeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.dry_run and not api_key:
        parser.error("Set your Mozilla Data Collective key first: export MDC_API_KEY='your-key'")
    failed = False
    denied_pages = []
    data_dir = args.data_dir.expanduser().resolve()
    with paced_requests(RequestPacer(state_path=data_dir / ".common_voice" / "request_timing.json")):
        for locale in dict.fromkeys(args.languages):
            print(f"[{locale}] {LANGUAGES[locale]}", flush=True)
            dataset = None
            try:
                dataset = datasets[locale] if datasets is not None else resolve_dataset(locale, args.release, args.once)
                print(f"    {dataset['name']}", flush=True)
                if args.dry_run:
                    print(f"    {dataset['datasetUrl']} -> {data_dir / LANGUAGES[locale] / 'clips'}")
                else:
                    download_until_complete(dataset, locale, data_dir, api_key, args.max_mb * 1_000_000,
                                            transfer_limit=(args.download_mb or args.max_mb) * 1_000_000,
                                            once=args.once)
            except (RuntimeError, OSError, ValueError, tarfile.TarError, EOFError, HTTPException) as exc:
                print(f"    ERROR: {exc}", file=sys.stderr, flush=True)
                failed = True
                if isinstance(exc, APIError) and exc.status == 403 and dataset is not None:
                    denied_pages.append((locale, dataset["datasetUrl"]))
                if isinstance(exc, APIError) and exc.status in (401, 429):
                    break
    if denied_pages:
        print("\nDownload access needs attention on these dataset pages:", file=sys.stderr)
        for locale, url in denied_pages:
            print(f"    {locale}: {url}", file=sys.stderr)
        print("Complete the website access steps using your API key's account, then rerun the same command.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Complete clips are kept; rerun the same command to retry.", file=sys.stderr)
        sys.exit(130)
