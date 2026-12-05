"""Space download requests and keep cooldowns across downloader restarts."""

from __future__ import annotations

from datetime import timezone
from email.utils import parsedate_to_datetime
import json
import math
from pathlib import Path
import time


def retry_after_seconds(headers) -> float | None:
    """Parse Retry-After seconds or an HTTP date; ignore malformed values."""
    if headers is None:
        return None
    value = headers.get("Retry-After") or headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            seconds = max(0.0, deadline.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class RequestPacer:
    """Wait after each completed request, with a longer delay after failures.

    Monotonic time controls waits within a process. An optional JSON state file
    records the equivalent wall-clock deadline for a subsequent invocation.
    Requests using one state file must be made sequentially by one downloader.
    """

    def __init__(
        self,
        state_path: Path | None = None,
        interval: float = 60,
        failure_delay: float = 120,
        clock=time.monotonic,
        wall_clock=time.time,
        sleeper=time.sleep,
    ):
        self.interval = float(interval)
        self.failure_delay = float(failure_delay)
        if any(not math.isfinite(value) or value < 0 for value in (self.interval, self.failure_delay)):
            raise ValueError("Request intervals must be finite, nonnegative seconds.")
        self.state_path = Path(state_path) if state_path is not None else None
        self.clock = clock
        self.wall_clock = wall_clock
        self.sleeper = sleeper
        self._not_before = self.clock()
        if self.state_path is not None and self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
                deadline = float(state["next_request_at"])
                if not math.isfinite(deadline):
                    raise ValueError("Invalid request deadline.")
                delay = max(0.0, deadline - self.wall_clock())
            except (OSError, ValueError, KeyError, TypeError):
                # An unreadable prior state must not accidentally remove a cooldown.
                delay = max(self.interval, self.failure_delay)
            self._not_before = self.clock() + delay

    def wait(self) -> None:
        """Wait until the next call is allowed, sleeping at most 30s at a time."""
        remaining = self._not_before - self.clock()
        if remaining > 0:
            print(f"    Waiting {math.ceil(remaining)} seconds before the next download request...", flush=True)
        while remaining > 0:
            self.sleeper(min(30.0, remaining))
            remaining = self._not_before - self.clock()

    def finish(self, failed: bool = False, retry_after: float | None = None) -> None:
        """Start the cooldown when a request completes, honoring Retry-After."""
        delay = max(self.interval, self.failure_delay if failed else 0.0)
        if retry_after is not None:
            retry_after = float(retry_after)
            if math.isfinite(retry_after) and retry_after >= 0:
                delay = max(delay, retry_after)
        self.defer(delay)

    def defer(self, seconds: float) -> None:
        """Extend a cooldown without shortening an earlier server deadline."""
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("The resume delay must be finite and nonnegative.")
        self._not_before = max(self._not_before, self.clock() + seconds)
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_name(self.state_path.name + ".tmp")
            temporary.write_text(
                json.dumps({"next_request_at": self.wall_clock() + max(0, self._not_before - self.clock())}) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.state_path)
