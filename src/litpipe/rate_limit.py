"""Cross-process and thread-safe global rate limiter for Semantic Scholar API."""

from __future__ import annotations

import fcntl
import os
import threading
import time
from pathlib import Path
from typing import ClassVar


class GlobalRateLimiter:
    """Enforces a strict minimum interval between requests across threads and processes.

    Semantic Scholar's authenticated limit is 1 request/second cumulative across ALL endpoints
    (Graph, Recommendations, Datasets). Defaulting to 1.15s (~0.87 req/s) keeps all traffic
    safely below the 1 req/s ceiling.
    """

    _thread_locks: ClassVar[dict[str, threading.Lock]] = {}
    _registry_lock = threading.Lock()

    def __init__(self, lock_path: str | Path, min_interval_sec: float = 1.15) -> None:
        if min_interval_sec < 0:
            raise ValueError("min_interval_sec must be non-negative")
        self.lock_path = Path(lock_path)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = float(min_interval_sec)
        key = str(self.lock_path.resolve())
        with self._registry_lock:
            if key not in self._thread_locks:
                self._thread_locks[key] = threading.Lock()
            self._tlock = self._thread_locks[key]

    def acquire(self) -> float:
        """Wait until at least `min_interval_sec` has elapsed since the previous call.

        Returns the actual sleep time in seconds.
        """
        if self.min_interval_sec == 0:
            return 0.0

        slept = 0.0
        with self._tlock, open(self.lock_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.seek(0)
                raw = fh.read().strip()
                last_ts = float(raw) if raw else 0.0
                now = time.time()
                elapsed = now - last_ts
                if last_ts > 0.0 and elapsed < self.min_interval_sec:
                    wait = self.min_interval_sec - elapsed
                    time.sleep(wait)
                    slept = wait
                new_ts = time.time()
                fh.seek(0)
                fh.truncate()
                fh.write(f"{new_ts:.6f}")
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return slept
