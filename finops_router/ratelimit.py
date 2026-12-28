"""Client-side rate limiting, so free-tier quotas are respected instead of hammered."""
from __future__ import annotations

import threading
import time
from typing import Callable


class RateLimiter:
    """Token bucket: on average ``rpm`` requests per minute, in bursts of at most ``burst``.

    ``rpm <= 0`` disables limiting. Safe to share between threads.
    """

    def __init__(self, rpm: float, burst: float = 3.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rate = max(0.0, float(rpm)) / 60.0
        self.capacity = max(1.0, float(burst))
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._t = clock()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate > 0.0

    def acquire(self) -> float:
        """Block until a request may be sent. Returns the seconds spent waiting."""
        if not self.enabled:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._tokens = min(self.capacity, self._tokens + (now - self._t) * self.rate)
                self._t = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return waited
                need = (1.0 - self._tokens) / self.rate
            self._sleep(need)
            waited += need

    def penalize(self, seconds: float) -> None:
        """The server told us to back off (HTTP 429 + Retry-After): pause all callers for ``seconds``."""
        if not self.enabled:
            return
        with self._lock:
            self._tokens = min(self._tokens, 0.0) - max(0.0, float(seconds)) * self.rate
            self._t = self._clock()
