import json

import httpx
import pytest

from finops_router.config import ConfigError, Settings, TierConfig, default_tiers
from finops_router.providers import (OpenAICompatProvider, ProviderError, build_providers, estimate_tokens,
                                     last_user_text, message_text, parse_label)
from finops_router.standins import SimulatedProvider

LABELS = ["card_arrival", "lost_or_stolen_card", "pin_blocked", "card_payment_fee_charged"]


def live_tier(**kw):
    base = dict(name="fast", provider="openai_compat", base_url="http://upstream.test/v1", model="m-small",
                price_in=0.05, price_out=0.2, max_retries=2)
    base.update(kw)
    return TierConfig(**base)


def ok_body(text="hello", usage=True, model="m-small"):
    body = {"model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 11, "completion_tokens": 3}
    return body


def provider(handler, **kw):
    return OpenAICompatProvider(live_tier(**kw), "KEY", transport=httpx.MockTransport(handler), backoff_s=0.0)


# ---------------------------------------------------------------- helpers
def test_parse_label_variants():
    assert parse_label("[intent: card_arrival] I understand this is about card arrival.", LABELS) == "card_arrival"
    assert parse_label("card_arrival", LABELS) == "card_arrival"
    assert parse_label("  `Lost_Or_Stolen_Card`.\n", LABELS) == "lost_or_stolen_card"
    assert parse_label("The intent is pin blocked", LABELS) == "pin_blocked"
    assert parse_label("card payment fee charged", LABELS) == "card_payment_fee_charged"
    assert parse_label("lost_or_stolen_cardd", LABELS) == "lost_or_stolen_card"      # fuzzy
    assert parse_label("I cannot help with that", LABELS) is None
    assert parse_label("", LABELS) is None and parse_label("x", []) is None


def test_text_helpers():
    assert estimate_tokens("a" * 40) == 10 and estimate_tokens("") == 1
    assert message_text([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}, "b"]) == "a\nb"
    assert message_text(None) == "" and message_text(5) == "5"
    msgs = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "x"},
            {"role": "user", "content": " last "}]
    assert last_user_text(msgs) == "last" and last_user_text([{"role": "system", "content": "s"}]) == ""


# ------------------------------------------------------- live (mocked) provider
def test_success_parsing_headers_and_params():
    seen = {}

    def handler(request: httpx.Request):
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body("hi there"))

    res = provider(handler).complete([{"role": "user", "content": "yo"}], temperature=0.1, max_tokens=5,
                                     tools=[{"x": 1}], bogus=1)
    assert (res.text, res.prompt_tokens, res.completion_tokens, res.simulated) == ("hi there", 11, 3, False)
    assert seen["auth"] == "Bearer KEY" and seen["url"] == "http://upstream.test/v1/chat/completions"
    assert seen["body"]["model"] == "m-small" and seen["body"]["temperature"] == 0.1
    assert "tools" not in seen["body"] and "bogus" not in seen["body"] and res.latency_ms >= 0


def test_retries_rate_limits_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text="slow down") if len(calls) < 3 else httpx.Response(200, json=ok_body())

    assert provider(handler).complete([{"role": "user", "content": "q"}]).text == "hello"
    assert len(calls) == 3


def test_persistent_server_error_raises_after_retries():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="down")

    with pytest.raises(ProviderError) as ei:
        provider(handler).complete([{"role": "user", "content": "q"}])
    assert len(calls) == 3 and ei.value.status == 503 and ei.value.retryable and ei.value.latency_ms is not None


def test_client_errors_are_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(ProviderError) as ei:
        provider(handler).complete([{"role": "user", "content": "q"}])
    assert len(calls) == 1 and ei.value.status == 401 and not ei.value.retryable


def test_network_errors_and_malformed_bodies():
    def boom(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(ProviderError) as ei:
        provider(boom).complete([{"role": "user", "content": "q"}])
    assert ei.value.retryable and "ConnectError" in str(ei.value)
    for resp in (httpx.Response(200, text="<html>not json</html>"), httpx.Response(200, json={"choices": []}),
                 httpx.Response(200, json=ok_body("   "))):
        with pytest.raises(ProviderError):
            provider(lambda r, resp=resp: resp).complete([{"role": "user", "content": "q"}])


def test_missing_usage_is_estimated_and_content_parts_supported():
    body = {"choices": [{"message": {"content": [{"type": "text", "text": "partial answer"}]}}]}
    res = provider(lambda r: httpx.Response(200, json=body)).complete([{"role": "user", "content": "hello there"}])
    assert res.text == "partial answer" and res.completion_tokens == estimate_tokens("partial answer")
    assert res.prompt_tokens > 0


def test_list_models():
    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})

    assert provider(handler).list_models() == ["a", "b"]
    with pytest.raises(ProviderError):
        provider(lambda r: httpx.Response(401, text="no")).list_models()


def test_build_providers(monkeypatch, artifacts):
    tiers = [live_tier(api_key_env="UP_KEY_TEST"), TierConfig(name="frontier")]
    s = Settings(tiers=tiers).validate()
    monkeypatch.delenv("UP_KEY_TEST", raising=False)
    with pytest.raises(ConfigError, match="UP_KEY_TEST"):
        build_providers(s, artifacts.standins)
    monkeypatch.setenv("UP_KEY_TEST", "secret")
    provs = build_providers(s, artifacts.standins)
    assert isinstance(provs["fast"], OpenAICompatProvider) and isinstance(provs["frontier"], SimulatedProvider)
    with pytest.raises(ConfigError):
        build_providers(Settings().validate(), {})   # simulated tiers need stand-in models


# ---------------------------------------------------------- simulated provider
def test_simulated_provider_behaviour(artifacts):
    tiers = {t.name: t for t in default_tiers()}
    msgs = [{"role": "user", "content": "I lost my card, what should I do?"}]
    fast = SimulatedProvider(tiers["fast"], artifacts.standins["fast"], seed=1)
    top = SimulatedProvider(tiers["frontier"], artifacts.standins["frontier"], seed=1)
    a, b = fast.complete(msgs), fast.complete(msgs)
    assert a == b and a.simulated and 0 < a.confidence <= 1 and a.label in artifacts.labels
    t = top.complete(msgs)
    assert t.label == "lost_or_stolen_card" and t.completion_tokens > a.completion_tokens
    assert t.latency_ms > a.latency_ms and f"[intent: {t.label}]" in t.text
    out_of_scope = SimulatedProvider(tiers["frontier"], artifacts.standins["frontier"], seed=1, oos_conf=1.1)
    r = out_of_scope.complete(msgs)
    assert r.label is None and "banking support" in r.text


def test_simulated_errors_are_raised(artifacts):
    t = TierConfig(name="fast", sim_error_rate=1.0)
    with pytest.raises(ProviderError) as ei:
        SimulatedProvider(t, artifacts.standins["fast"]).complete([{"role": "user", "content": "q"}])
    assert ei.value.retryable and ei.value.latency_ms is not None
