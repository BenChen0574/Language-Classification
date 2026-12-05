"""Replay a cached gzip prefix and append bounded HTTP Range downloads."""

from __future__ import annotations

from http.client import IncompleteRead
from pathlib import Path
import re
from urllib.request import Request


class DownloadLimitReached(Exception):
    """This batch has consumed its compressed archive transfer budget."""


class ArchiveConnectionError(ConnectionError):
    """The storage response ended early; its saved prefix can be resumed."""


class CachedArchiveReader:
    """Read from byte zero locally, fetching only uncached compressed bytes.

    Gzip decompression needs the preceding compressed stream. The local cache
    preserves that history without downloading the preceding bytes again.
    """

    def __init__(self, cache_path: Path, download_url: str, limit: int, opener,
                 size_bytes: int | None = None, etag: str | None = None):
        self.cache_path = Path(cache_path)
        self.download_url = download_url
        self.limit = limit
        self.opener = opener
        self.size_bytes = size_bytes
        self.etag = etag
        self.bytes_read = 0
        self._file = None
        self._context = None
        self._response = None
        self._response_remaining = None
        self._next_progress = 50_000_000

    @property
    def cached_bytes(self) -> int:
        return self.cache_path.stat().st_size if self.cache_path.exists() else 0

    def __enter__(self):
        if self.limit <= 0:
            raise ValueError("The archive transfer budget must be positive.")
        if self.cache_path.is_symlink():
            raise RuntimeError("The archive cache must not be a symlink.")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.cache_path.open("a+b")
        self._file.seek(0)
        if self.size_bytes is not None and self.cached_bytes > self.size_bytes:
            self._file.close()
            raise RuntimeError("The archive cache is larger than the selected dataset.")
        if self.cached_bytes:
            print(f"    Replaying {self.cached_bytes / 1_000_000:.1f} MB from the local archive cache.", flush=True)
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._context is not None:
                return self._context.__exit__(exc_type, exc, traceback)
        finally:
            if self._file is not None:
                self._file.close()
        return False

    def _open_response(self):
        offset = self.cached_bytes
        end = offset + self.limit - self.bytes_read - 1
        if self.size_bytes is not None:
            end = min(end, self.size_bytes - 1)
        headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
        if offset and self.etag and not self.etag.startswith("W/"):
            headers["If-Range"] = self.etag
        print(f"    Requesting archive bytes from offset {offset:,}.", flush=True)
        context = self.opener(Request(self.download_url, headers=headers))
        response = context.__enter__()
        self._context, self._response = context, response
        status = getattr(response, "status", 200)
        response_headers = getattr(response, "headers", {})
        encoding = response_headers.get("Content-Encoding", "identity").lower()
        if encoding != "identity":
            raise RuntimeError("Storage changed the content encoding; the cached archive was kept.")
        if status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response_headers.get("Content-Range", ""))
            if not match:
                raise RuntimeError("Storage returned an invalid Content-Range; the cache was kept.")
            start, last, total = (int(value) for value in match.groups())
            if start != offset or last < start or last > end or last >= total:
                raise RuntimeError("Storage returned the wrong archive range; the cache was kept.")
            if self.size_bytes is not None and total != self.size_bytes:
                raise RuntimeError("The dataset archive size changed; the cache was kept.")
            self.size_bytes = total
            self._response_remaining = last - start + 1
        elif status == 200 and offset == 0:
            length = response_headers.get("Content-Length")
            if length is not None:
                length = int(length)
                if self.size_bytes is not None and length != self.size_bytes:
                    raise RuntimeError("The dataset archive size changed; the cache was kept.")
                self.size_bytes = length
                self._response_remaining = length
        else:
            raise RuntimeError("Storage did not honor the resume Range request; the cache was kept.")
        received_etag = response_headers.get("ETag")
        if offset and self.etag and received_etag and self.etag != received_etag:
            raise RuntimeError("The dataset archive ETag changed; the cache was kept.")
        if received_etag:
            self.etag = received_etag

    def _append(self, chunk: bytes) -> None:
        self.bytes_read += len(chunk)
        self._file.write(chunk)
        self._file.flush()
        if self._response_remaining is not None:
            self._response_remaining -= len(chunk)
        if self.bytes_read >= self._next_progress:
            print(f"    Archive transfer: {self.bytes_read / 1_000_000:.1f} MB new; "
                  f"{self.cached_bytes / 1_000_000:.1f} MB cached.", flush=True)
            self._next_progress = self.bytes_read + 50_000_000

    def read(self, size: int = -1) -> bytes:
        if self._file is None or self._file.closed:
            raise ValueError("The archive cache is not open.")
        if size == 0:
            return b""
        requested = size if size >= 0 else 64 * 1024
        # Return a short cache read directly: do not lose replay bytes if the
        # transfer budget is exhausted before filling a larger requested read.
        cached = self._file.read(requested)
        if cached:
            return cached
        if self.size_bytes is not None and self.cached_bytes >= self.size_bytes:
            return b""
        remaining = self.limit - self.bytes_read
        if remaining <= 0:
            raise DownloadLimitReached
        if self._response is None:
            self._open_response()
        if self._response_remaining == 0:
            # A valid shorter storage range can be continued on the next run.
            raise DownloadLimitReached
        requested = min(requested, remaining)
        if self._response_remaining is not None:
            requested = min(requested, self._response_remaining)
        try:
            chunk = self._response.read(requested)
        except IncompleteRead as exc:
            self._append(exc.partial)
            raise
        if not chunk:
            if self._response_remaining not in (None, 0):
                raise ArchiveConnectionError("Storage ended before the promised archive range; cached bytes were kept.")
            if self.size_bytes is not None and self.cached_bytes < self.size_bytes:
                raise ArchiveConnectionError("Storage ended before the archive finished; cached bytes were kept.")
            return b""
        self._append(chunk)
        return chunk
