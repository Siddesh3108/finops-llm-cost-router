import threading
import time

import pytest

from finops_router.ratelimit import RateLimiter


class Clock:
    def __init__(self):
        self.t = 100.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_burst_then_steady_pace():
    c = Clock()
    rl = RateLimiter(60, burst=2, clock=c, sleep=c.sleep)  # one request per second, bursts of two
    assert rl.acquire() == 0 and rl.acquire() == 0
    assert rl.acquire() == pytest.approx(1.0)
    assert rl.acquire() == pytest.approx(1.0)
    assert c.slept == [pytest.approx(1.0), pytest.approx(1.0)]


def test_idle_time_refills_but_never_beyond_burst():
    c = Clock()
    rl = RateLimiter(60, burst=2, clock=c, sleep=c.sleep)
    rl.acquire()
    rl.acquire()
    c.t += 3600
    assert rl.acquire() == 0 and rl.acquire() == 0
    assert rl.acquire() > 0            # only two tokens were banked, however long the pause


def test_disabled_limiter_never_waits():
    rl = RateLimiter(0)
    assert not rl.enabled and rl.acquire() == 0.0
    rl.penalize(10)                    # no-op
    assert rl.acquire() == 0.0


def test_penalize_pauses_everyone():
    c = Clock()
    rl = RateLimiter(60, burst=3, clock=c, sleep=c.sleep)
    rl.penalize(5)
    waited = rl.acquire()
    assert 5.0 <= waited <= 6.05


def test_fractional_rpm():
    c = Clock()
    rl = RateLimiter(0.5, burst=1, clock=c, sleep=c.sleep)  # one request every two minutes
    rl.acquire()
    assert rl.acquire() == pytest.approx(120.0)


def test_thread_safety_real_clock():
    rl = RateLimiter(6000, burst=1)    # 100/s
    stamps = []

    def work():
        for _ in range(8):
            rl.acquire()
            stamps.append(time.monotonic())

    threads = [threading.Thread(target=work) for _ in range(4)]
    t0 = time.monotonic()
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(stamps) == 32 and time.monotonic() - t0 >= 0.25   # 31 intervals of 10 ms, minus rounding
