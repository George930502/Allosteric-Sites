"""Tests for GlobalRateLimiter pacing across sequential and threaded calls."""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path

from litpipe.rate_limit import GlobalRateLimiter


def test_sequential_rate_limiting(tmp_path: Path) -> None:
    limiter = GlobalRateLimiter(tmp_path / "rate.lock", min_interval_sec=0.12)
    t0 = time.monotonic()
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.22


def test_threaded_rate_limiting(tmp_path: Path) -> None:
    limiter = GlobalRateLimiter(tmp_path / "thread.lock", min_interval_sec=0.08)
    timestamps: list[float] = []

    def worker() -> None:
        limiter.acquire()
        timestamps.append(time.monotonic())

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker) for _ in range(4)]
        for f in futs:
            f.result()

    timestamps.sort()
    gaps = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
    assert all(g >= 0.065 for g in gaps), f"Expected spaced calls, got gaps={gaps}"
