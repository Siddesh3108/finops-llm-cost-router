import dataclasses
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from finops_router.config import Settings, TierConfig, default_tiers
from finops_router.factory import build_gateway
from finops_router.server import create_app

SYS = {"role": "system", "content": "You are a helpful banking support assistant."}


def chat_body(q, **kw):
    return {"model": "auto", "messages": [SYS, {"role": "user", "content": q}], **kw}


@pytest.fixture()
def client(settings, artifacts, restore_router):
    gw = build_gateway(settings, artifacts, cache_path=":memory:")
    with TestClient(create_app(settings, gateway=gw)) as c:
        yield c


def test_health_models_dashboard(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["tiers"] == ["fast", "balanced", "frontier"] and h["simulated"] is True
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["auto", "fast", "balanced", "frontier"]
    page = client.get("/")
    assert page.status_code == 200 and "Semantic FinOps Gateway" in page.text and "text/html" in page.headers["content-type"]


def test_chat_completion_schema_headers_and_cache(client):
    r = client.post("/v1/chat/completions", json=chat_body("How do I activate my new card?"))
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "chat.completion" and d["id"].startswith("chatcmpl-")
    msg = d["choices"][0]["message"]
    assert msg["role"] == "assistant" and msg["content"] and d["choices"][0]["finish_reason"] == "stop"
    u = d["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] > 0
    f = d["x_finops"]
    assert f["cache"]["status"] == "MISS" and f["cost_usd"] > 0 and f["calls"] and f["router"]["reason"]
    assert r.headers["x-finops-cache"] == "MISS" and float(r.headers["x-finops-cost-usd"]) == pytest.approx(f["cost_usd"], abs=1e-8)
    r2 = client.post("/v1/chat/completions", json=chat_body("How do I activate my new card?", model="gpt-4o"))
    assert r2.headers["x-finops-cache"] == "HIT-EXACT" and r2.headers["x-finops-served-by"] == "cache_exact"
    assert r2.json()["choices"][0]["message"]["content"] == msg["content"] and r2.json()["model"].startswith("finops/cache(")


def test_forced_tier_and_cache_control_headers(client):
    d = client.post("/v1/chat/completions", json=chat_body("I lost my card", model="frontier")).json()
    assert d["x_finops"]["route"] == "forced" and d["model"] == "finops/frontier"
    r = client.post("/v1/chat/completions", json=chat_body("I lost my card"), headers={"X-Cache-Control": "no-cache"})
    assert r.headers["x-finops-cache"] == "REFRESH"
    r = client.post("/v1/chat/completions", json=chat_body("Card pin?"), headers={"X-Finops-Truth": "pin_blocked"})
    assert r.status_code == 200
    assert client.get("/stats").json()["quality"]["labeled_requests"] == 1


def test_streaming_matches_non_streaming(client):
    plain = client.post("/v1/chat/completions", json=chat_body("I lost my card")).json()
    r = client.post("/v1/chat/completions", json=chat_body("I lost my card", stream=True))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    lines = [ln for ln in r.text.split("\n\n") if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == plain["choices"][0]["message"]["content"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["total_tokens"] > 0
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)


@pytest.mark.parametrize("body", [
    {"model": "auto", "messages": []},
    {"model": "auto"},
    {"messages": [{"role": "system", "content": "only a system prompt"}]},
    {"messages": [{"role": "user", "content": 5}]},
    {"messages": [{"role": "user", "content": "   "}]},
])
def test_bad_requests_return_openai_style_400(client, body):
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["message"] and err["type"] == "invalid_request_error"


def test_invalid_json_and_unknown_route(client):
    r = client.post("/v1/chat/completions", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and "error" in r.json()
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == 404


def test_client_and_admin_authentication(settings, artifacts):
    s = dataclasses.replace(settings, api_keys=["client-key"], admin_token="admin-key")
    gw = build_gateway(s, artifacts, cache_path=":memory:")
    with TestClient(create_app(s, gateway=gw)) as c:
        assert c.get("/health").status_code == 200 and c.get("/metrics").status_code == 200
        body = chat_body("I lost my card")
        assert c.post("/v1/chat/completions", json=body).status_code == 401
        assert c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer client-key"}).status_code == 200
        assert c.get("/v1/models").status_code == 401
        assert c.get("/stats").status_code == 401
        assert c.get("/stats", headers={"Authorization": "Bearer client-key"}).status_code == 401
        assert c.get("/stats", headers={"Authorization": "Bearer admin-key"}).status_code == 200
        assert c.patch("/admin/config", json={}, headers={"Authorization": "Bearer admin-key"}).status_code == 200
        assert c.post("/admin/cache/clear").status_code == 401


def test_stats_and_prometheus(client):
    for q in ("I lost my card", "I lost my card", "Why is my transfer pending?"):
        client.post("/v1/chat/completions", json=chat_body(q))
    s = client.get("/stats").json()
    assert s["requests"] == 3 and s["cache"]["exact_hits"] == 1 and s["mode"] == "simulation"
    assert s["cost"]["baseline_usd"] > s["cost"]["actual_usd"] > 0 and 0 < s["cost"]["savings_pct"] < 100
    assert s["latency_ms"]["p95"] >= s["latency_ms"]["p50"] > 0 and len(s["recent"]) == 3
    assert s["series"][-1]["i"] == 3 and s["config"]["runtime"]["router_mode"] == "learned"
    text = client.get("/metrics").text
    for name in ("finops_requests_total", "finops_cache_hit_ratio", "finops_cost_usd_total",
                 "finops_baseline_cost_usd_total", "finops_saved_usd_total", "finops_latency_ms"):
        assert f"# TYPE {name}" in text
    assert 'finops_requests_total{served_by="cache_exact"} 1' in text
    assert "finops_cache_hit_ratio 0.333333" in text


def test_admin_config_cache_calibrate_and_reset(client):
    cfg = client.get("/admin/config").json()
    assert cfg["settings"]["router_mode"] == "learned" and "api_keys" not in json.dumps(cfg)
    r = client.patch("/admin/config", json={"router_mode": "heuristic", "cache_threshold": 0.93})
    assert r.status_code == 200 and r.json()["runtime"]["router_mode"] == "heuristic"
    assert client.patch("/admin/config", json={"cache_threshold": "high"}).status_code == 400
    assert client.patch("/admin/config", json={"mystery": 1}).status_code == 400
    client.post("/v1/chat/completions", json=chat_body("I lost my card"))
    info = client.get("/admin/cache").json()
    assert info["stats"]["entries"] == 1 and info["top"][0]["query"] == "I lost my card"
    cal = client.post("/admin/calibrate", json={"target_retention": 0.95})
    assert cal.status_code == 200 and cal.json()["report"]["target_retention"] == 0.95
    assert client.post("/admin/calibrate", json={"target_retention": 0.1}).status_code == 400
    assert client.post("/admin/cache/clear").json() == {"removed": 1}
    client.post("/admin/metrics/reset")
    assert client.get("/stats").json()["requests"] == 0


def test_simulate_endpoint(client):
    r = client.post("/admin/simulate", json={"scenario": "faq", "n": 120, "seed": 3})
    assert r.status_code == 200
    d = r.json()
    assert d["requests"] == 120 and d["savings_pct"] > 0 and 0 < d["accuracy"] <= 1 and d["baseline_cost_usd"] > 0
    assert client.get("/stats").json()["requests"] == 120
    assert client.post("/admin/simulate", json={"scenario": "nope", "n": 5}).status_code == 400
    assert client.post("/admin/simulate", json={"scenario": "faq", "n": 0}).status_code == 400


def test_live_tier_through_the_full_stack(monkeypatch, settings, artifacts):
    upstream_calls = []

    def upstream(request: httpx.Request):
        upstream_calls.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "m-small", "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                                         "choices": [{"message": {"role": "assistant", "content": "card_arrival"}}]})

    monkeypatch.setenv("LIVE_FAST_KEY", "k")
    t = default_tiers()
    live = TierConfig(name="fast", provider="openai_compat", base_url="http://up.test/v1", model="m-small",
                      api_key_env="LIVE_FAST_KEY", price_in=1.0, price_out=2.0)
    s = Settings(tiers=[live, t[1], t[2]], cache_path=":memory:").validate()
    gw = build_gateway(s, artifacts, cache_path=":memory:", transports={"fast": httpx.MockTransport(upstream)})
    with TestClient(create_app(s, gateway=gw)) as c:
        d = c.post("/v1/chat/completions", json=chat_body("Where is my card?", model="fast")).json()
        f = d["x_finops"]
        assert f["served_by"] == "fast" and f["label"] == "card_arrival"
        assert f["cost_usd"] == pytest.approx((100 * 1.0 + 10 * 2.0) / 1e6)
        assert upstream_calls[0]["model"] == "m-small" and upstream_calls[0]["messages"][-1]["content"] == "Where is my card?"
        again = c.post("/v1/chat/completions", json=chat_body("Where is my card?", model="fast"))
        assert again.headers["x-finops-cache"] == "HIT-EXACT" and len(upstream_calls) == 1   # served from cache
        assert c.get("/health").json()["simulated"] is False and c.get("/stats").json()["mode"] == "live"
        r = c.post("/admin/simulate", json={"scenario": "faq", "n": 5})
        assert r.status_code == 400 and "live" in r.json()["error"]["message"]
