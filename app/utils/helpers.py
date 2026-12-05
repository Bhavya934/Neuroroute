"""Small, dependency-free helpers shared across NeuroRoute.

This module must not import from the rest of the app, so every other module
can import it without creating circular imports.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from types import TracebackType
from typing import Callable, Iterator, Optional, Type


def new_id(prefix: str) -> str:
    """Return a short unique ID such as ``req_3f9a1c2b7d10``."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def estimate_tokens(text: str) -> int:
    """Roughly estimate how many tokens a piece of text uses.

    Uses the common "about 4 characters per token" rule. It is only for
    planning (budgeting a route before it runs); real token counts come back
    from the provider after each call.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


#: The clock every duration is measured with (seconds, monotonic).
_clock: Callable[[], float] = time.perf_counter


def monotonic_s() -> float:
    """Return the current reading of the duration clock, in seconds."""
    return _clock()


@contextmanager
def use_clock(clock: Callable[[], float]) -> Iterator[None]:
    """Measure durations with ``clock`` inside the ``with`` block.

    Only for offline simulations and tests, where time is simulated rather
    than waited for. The real clock is restored on exit.
    """
    global _clock
    previous, _clock = _clock, clock
    try:
        yield
    finally:
        _clock = previous


class Timer:
    """Context manager that measures wall-clock time in milliseconds.

    Example:
        with Timer() as t:
            do_work()
        print(t.elapsed_ms)
    """

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = monotonic_s()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.elapsed_ms = (monotonic_s() - self._start) * 1000.0
