import json
import math

import httpx
import pytest

from finops_router.config import ConfigError, TierConfig
from finops_router import providers as providers_mod
from finops_router.providers import (OpenAICompatProvider, ProviderError, build_provider, parse_label, strip_think)

MSG = [{"role": "user", "content": "q"}]


def tier(**kw):
    base = dict(name="fast", provider="openai_compat", base_url="http://up.test/v1", model="m", max_retries=2,
                price_in=0.05, price_out=0.2)
    base.update(kw)
    return TierConfig(**base)


def prov(handler, limiter=None, **kw):
    return OpenAICompatProvider(tier(**kw), "KEY", transport=httpx.MockTransport(handler), backoff_s=0.0, limiter=limiter)


def ok(text="card_arrival", **choice_extra):
    return {"model": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "choices": [{"message": {"role": "assistant", "content": text}, **choice_extra}]}


def test_logprobs_become_the_confidence_signal():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=ok(logprobs={"content": [{"token": "card", "logprob": -0.1},
                                                                  {"token": "_arrival", "logprob": -0.2}]}))

    res = prov(handler, logprobs=True).complete(MSG)
    assert seen["logprobs"] is True and res.confidence == pytest.approx(math.exp(-0.3))
    assert prov(lambda r: httpx.Response(200, json=ok()), logprobs=True).complete(MSG).confidence is None  # none returned
    assert prov(lambda r: httpx.Response(200, json=ok()), logprobs=False).complete(MSG).confidence is None


def test_endpoint_that_rejects_logprobs_is_remembered():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "logprobs" in body:
            return httpx.Response(400, json={"error": {"message": "Unrecognized request argument supplied: logprobs"}})
        return httpx.Response(200, json=ok())

    p = prov(handler, logprobs=True)
    assert p.complete(MSG).text == "card_arrival" and p.logprobs_enabled is False
    n = len(bodies)
    p.complete(MSG)
    assert len(bodies) == n + 1 and "logprobs" not in bodies[-1]


def test_tier_settings_override_the_callers_and_extra_body_is_merged():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=ok())

    prov(handler, max_tokens=512, temperature=0.0, extra_body={"reasoning_effort": "low", "model": "evil"}).complete(
        MSG, max_tokens=10, temperature=0.9)
    assert seen["max_tokens"] == 512 and seen["temperature"] == 0.0 and seen["reasoning_effort"] == "low"
    assert seen["model"] == "m"
    seen.clear()
    prov(handler).complete(MSG, max_tokens=10, temperature=0.9)
    assert seen["max_tokens"] == 10 and seen["temperature"] == 0.9


def test_reasoning_blocks_and_hidden_reasoning():
    assert prov(lambda r: httpx.Response(200, json=ok("<think>hmm</think>pin_blocked"))).complete(MSG).text == "pin_blocked"
    assert strip_think("<think>a</think>x<think>b</think> y") == "x y"
    assert strip_think("answer<think>never closed") == "answer"
    hidden = {"choices": [{"message": {"content": "", "reasoning": "thinking..."}}]}
    with pytest.raises(ProviderError, match="reasoning"):
        prov(lambda r: httpx.Response(200, json=hidden)).complete(MSG)
    with pytest.raises(ProviderError, match="empty"):
        prov(lambda r: httpx.Response(200, json=ok("<think>only thoughts</think>"))).complete(MSG)


def test_daily_quota_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": {"message": "Rate limit reached on tokens per day (TPD): Limit 100000"}})

    with pytest.raises(ProviderError) as ei:
        prov(handler).complete(MSG)
    assert ei.value.quota and not ei.value.retryable and len(calls) == 1 and ei.value.status == 429


def test_very_long_retry_after_means_quota():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text="slow down", headers={"Retry-After": "3600"})

    with pytest.raises(ProviderError) as ei:
        prov(handler).complete(MSG)
    assert ei.value.quota and len(calls) == 1


def test_retry_after_is_honoured_without_a_limiter(monkeypatch):
    slept = []
    monkeypatch.setattr(providers_mod.time, "sleep", lambda s: slept.append(s))
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text="busy", headers={"Retry-After": "2"}) if len(calls) == 1 else httpx.Response(200, json=ok())

    assert prov(handler).complete(MSG).text == "card_arrival" and slept == [2.0]


def test_limiter_paces_every_attempt_and_absorbs_retry_after(monkeypatch):
    slept = []
    monkeypatch.setattr(providers_mod.time, "sleep", lambda s: slept.append(s))

    class Limiter:
        enabled = True

        def __init__(self):
            self.acquired = 0
            self.penalties = []

        def acquire(self):
            self.acquired += 1
            return 0.0

        def penalize(self, s):
            self.penalties.append(s)

    lim = Limiter()
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text="busy", headers={"Retry-After": "1"}) if len(calls) == 1 else httpx.Response(200, json=ok())

    prov(handler, limiter=lim).complete(MSG)
    assert lim.acquired == 2 and lim.penalties == [1.0] and slept == []     # the limiter, not sleep(), does the waiting


def test_build_provider(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=ok())

    monkeypatch.setenv("K_STRIP", "  secret-key \n")
    t = tier(api_key_env="K_STRIP", rpm=30, max_retries=1)
    p = build_provider(t, httpx.MockTransport(handler), max_retries=7, burst=1.0)
    p.complete(MSG)
    assert seen["auth"] == "Bearer secret-key" and p.tier.max_retries == 7 and p.limiter.capacity == 1.0
    assert p.limiter.enabled
    monkeypatch.delenv("K_STRIP")
    with pytest.raises(ConfigError, match="K_STRIP"):
        build_provider(t)
    assert build_provider(tier(api_key_env="")).api_key == ""             # local servers need no key


def test_parse_label_prefers_the_first_mentioned_intent():
    labels = ["card_arrival", "lost_or_stolen_card", "pin_blocked", "card_arrival_status"]
    assert parse_label("card_arrival (not lost_or_stolen_card)", labels) == "card_arrival"
    assert parse_label("pin_blocked, definitely not card_arrival", labels) == "pin_blocked"
    assert parse_label("**lost_or_stolen_card**", labels) == "lost_or_stolen_card"
    assert parse_label("card_arrival_status", labels) == "card_arrival_status"   # longest wins at the same position
    assert parse_label("Intent: Pin Blocked.", labels) == "pin_blocked"
