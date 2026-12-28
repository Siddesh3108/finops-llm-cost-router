import threading

import pytest

from finops_router.gateway import AllProvidersFailed, BadRequest, analyze_messages
from finops_router.providers import ProviderError
from finops_router.standins import SimulatedProvider

Q = "How do I activate my new card?"
TIERS = {"fast", "balanced", "frontier"}


def boom(*a, **k):
    raise ProviderError("upstream exploded", status=503, retryable=True, latency_ms=50.0)


def test_miss_then_exact_hit(gateway, msgs):
    r1 = gateway.handle(msgs(Q))
    assert r1.cache_status == "MISS" and r1.served_by in TIERS and r1.cost_usd > 0
    assert r1.cost_usd == pytest.approx(sum(c.cost_usd for c in r1.calls))
    assert r1.latency_ms == pytest.approx(r1.overhead_ms + sum(c.latency_ms for c in r1.calls))
    r2 = gateway.handle(msgs(Q))
    assert (r2.cache_status, r2.served_by, r2.route) == ("HIT-EXACT", "cache_exact", "cache")
    assert r2.cost_usd == 0.0 and r2.text == r1.text and r2.label == r1.label and r2.cache_score == 1.0
    assert r2.baseline_cost_usd > 0 and r2.saved_usd == r2.baseline_cost_usd and r2.latency_ms < r1.latency_ms
    snap = gateway.metrics.snapshot()
    assert snap["requests"] == 2 and snap["cache"]["exact_hits"] == 1
    assert snap["cost"]["actual_usd"] == pytest.approx(r1.cost_usd)


def test_semantic_hit(gateway, msgs):
    gateway.runtime.cache_threshold = 0.5
    gateway.handle(msgs(Q))
    r = gateway.handle(msgs("how can i activate the card i just received"))
    assert r.cache_status == "HIT-SEMANTIC" and r.served_by == "cache_semantic" and 0.5 <= r.cache_score < 1.0


def test_system_prompt_namespaces_the_cache(gateway, msgs):
    gateway.handle(msgs(Q, system="You are bot A."))
    assert gateway.handle(msgs(Q, system="You are bot B.")).cache_status == "MISS"
    assert gateway.handle(msgs(Q, system="You are bot A.")).cache_status == "HIT-EXACT"
    assert gateway.handle(msgs(Q, system=None)).cache_status == "MISS"
    assert gateway.handle(msgs(Q), namespace="tenant-7").cache_status == "MISS"


def test_forced_tier_and_unknown_model_names(gateway, msgs):
    gateway.runtime.escalate_below = {"fast": 1.01, "balanced": 1.01, "frontier": 0.0}
    r = gateway.handle(msgs("I lost my card"), model="balanced")
    assert (r.served_by, r.route, r.escalations, len(r.calls)) == ("balanced", "forced", 0, 1)
    r = gateway.handle(msgs("Another question about my PIN"), model="gpt-4o")
    assert r.route == "routed"


def test_cache_bypass_rules(gateway, msgs):
    multi = msgs(Q) + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "and then?"}]
    assert gateway.handle(multi).cache_status == "BYPASS" and gateway.handle(multi).cache_status == "BYPASS"
    assert len(gateway.cache) == 0
    assert gateway.handle(msgs(Q), params={"tools": [{"type": "function"}]}).cache_status == "BYPASS"
    gateway.handle(msgs(Q))
    assert gateway.handle(msgs(Q), cache_control="no-cache").cache_status == "REFRESH"
    assert gateway.handle(msgs(Q)).cache_status == "HIT-EXACT"
    gateway.cache.clear()
    assert gateway.handle(msgs(Q), cache_control="no-store").cache_status == "MISS"
    assert gateway.handle(msgs(Q)).cache_status == "MISS"          # nothing was stored
    gateway.runtime.cache_enabled = False
    assert gateway.handle(msgs(Q)).cache_status == "BYPASS"


def test_cache_min_confidence_blocks_storing(gateway, msgs):
    gateway.runtime.cache_min_confidence = 1.01
    gateway.handle(msgs(Q))
    assert gateway.handle(msgs(Q)).cache_status == "MISS"


def test_failover_to_next_tier(gateway, msgs, monkeypatch):
    monkeypatch.setattr(gateway.providers["fast"], "complete", boom)
    r = gateway.handle(msgs("I lost my card"), model="fast")
    assert r.served_by == "balanced" and r.failovers == 1
    assert [c.ok for c in r.calls] == [False, True] and "exploded" in r.calls[0].error
    assert r.cost_usd == pytest.approx(r.calls[1].cost_usd)
    assert r.latency_ms >= r.calls[0].latency_ms + r.calls[1].latency_ms


def test_all_tiers_failing(gateway, msgs, monkeypatch):
    for p in gateway.providers.values():
        monkeypatch.setattr(p, "complete", boom)
    with pytest.raises(AllProvidersFailed):
        gateway.handle(msgs(Q))
    assert gateway.metrics.errors == 1 and gateway.metrics.requests == 0


def test_unexpected_backend_bug_is_contained(gateway, msgs, monkeypatch):
    def bug(*a, **k):
        raise KeyError("backend bug")

    monkeypatch.setattr(gateway.providers["fast"], "complete", bug)
    r = gateway.handle(msgs("hello"), model="fast")
    assert r.served_by == "balanced" and "KeyError" in r.calls[0].error


def test_degraded_fallback(gateway, artifacts, msgs, monkeypatch):
    top = gateway.tiers[-1]
    gateway.fallback = SimulatedProvider(top, artifacts.standins["frontier"])
    gateway.runtime.fallback_to_sim = True
    for p in gateway.providers.values():
        monkeypatch.setattr(p, "complete", boom)
    r = gateway.handle(msgs(Q))
    assert r.degraded and r.text and r.cost_usd == 0.0 and len(gateway.cache) == 0


def test_cascade_escalates_and_pays_for_every_call(gateway, msgs):
    gateway.runtime.router_mode = "cheapest"
    gateway.runtime.escalate_below = {"fast": 1.01, "balanced": 1.01, "frontier": 0.0}
    r = gateway.handle(msgs("I lost my card"))
    assert [c.tier for c in r.calls] == ["fast", "balanced", "frontier"] and r.escalations == 2
    assert r.served_by == "frontier" and r.cost_usd == pytest.approx(sum(c.cost_usd for c in r.calls))
    assert r.cost_usd > r.baseline_cost_usd          # failed cheap attempts are not free
    gateway.runtime.escalate_below = {"fast": 0.0, "balanced": 0.0, "frontier": 0.0}
    r2 = gateway.handle(msgs("I lost my card, please help"))
    assert r2.escalations == 0 and len(r2.calls) == 1 and r2.served_by == "fast"


def test_correctness_flag(gateway, msgs):
    ok = gateway.handle(msgs("I lost my card"), model="frontier", truth="lost_or_stolen_card")
    assert ok.correct is True
    bad = gateway.handle(msgs("My PIN is blocked"), model="frontier", truth="card_arrival")
    assert bad.correct is False
    assert gateway.handle(msgs("another one")).correct is None
    assert gateway.metrics.snapshot()["quality"] == {"labeled_requests": 2, "accuracy": 0.5}


def test_bad_requests(gateway):
    for bad in ([], None, "text", [{"role": "system", "content": "x"}], [{"role": "user", "content": "   "}],
                ["not a dict"]):
        with pytest.raises(BadRequest):
            gateway.handle(bad)


def test_content_parts_and_message_analysis(gateway):
    r = gateway.handle([{"role": "user", "content": [{"type": "text", "text": "I lost my card"}]}])
    assert r.query == "I lost my card"
    q, sys_text, n_user, n_other = analyze_messages([
        {"role": "developer", "content": "be nice"}, {"role": "system", "content": "be brief"},
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
    assert (q, sys_text, n_user, n_other) == ("c", "be nice\nbe brief", 2, 1)


def test_embedding_and_router_failures_degrade_gracefully(gateway, msgs, monkeypatch):
    class Broken:
        name = "broken"

        def encode(self, texts):
            raise RuntimeError("model file missing")

    monkeypatch.setattr(gateway, "embedder", Broken())
    r = gateway.handle(msgs(Q))
    assert r.cache_status == "BYPASS" and r.served_by == "frontier" and "router error" in r.router_reason


def test_router_exception_falls_back_to_frontier(gateway, msgs, monkeypatch):
    monkeypatch.setattr(gateway.routers["learned"], "route", boom)
    r = gateway.handle(msgs(Q))
    assert r.served_by == "frontier" and "router error" in r.router_reason


def test_update_runtime_validation_and_atomicity(gateway):
    bad_patches = [{"nope": 1}, {"cache_threshold": "x"}, {"cache_threshold": 9}, {"cache_enabled": "yes"},
                   {"router_mode": "random"}, {"taus": {"bogus": 0.5}}, {"taus": {"fast": 2}}, {"taus": [1]},
                   {"escalate_below": 5}, {"escalate_below": {"nope": 0.1}}, {"escalate_below": {"fast": 1.5}},
                   {"cache_ttl_s": -1}, {"cache_min_confidence": True}]
    before = gateway.describe()["runtime"]
    for patch in bad_patches:
        with pytest.raises(BadRequest):
            gateway.update_runtime(patch)
    with pytest.raises(BadRequest):       # one good key + one bad key: nothing may change
        gateway.update_runtime({"cache_threshold": 0.77, "router_mode": "random"})
    assert gateway.describe()["runtime"] == before


def test_update_runtime_applies(gateway):
    rt = gateway.update_runtime({"cache_threshold": 0.95, "router_mode": "heuristic", "cache_enabled": False,
                                 "taus": {"fast": 0.6}, "cache_ttl_s": 120, "guard_ood": False})
    assert rt["cache_threshold"] == 0.95 and gateway.cache.threshold == 0.95 and gateway.cache.ttl_s == 120
    assert rt["router_mode"] == "heuristic" and rt["cache_enabled"] is False and rt["guard_ood"] is False
    assert gateway.runtime.taus == {"fast": 0.6}
    rt = gateway.update_runtime({"escalate_below": "auto", "cache_ttl_s": None})
    assert gateway.cache.ttl_s is None
    assert rt["escalate_below"]["fast"] == pytest.approx(gateway.suggested_escalation["fast"])
    rt = gateway.update_runtime({"escalate_below": "off"})
    assert all(v == 0 for v in rt["escalate_below"].values())
    rt = gateway.update_runtime({"escalate_below": {"fast": 0.4}})
    assert rt["escalate_below"]["fast"] == 0.4


def test_recalibrate_updates_live_thresholds(gateway, restore_router):
    strict = gateway.recalibrate(0.995)
    loose = gateway.recalibrate(0.90)
    assert loose["expected_relative_cost"] <= strict["expected_relative_cost"] + 1e-9
    assert gateway.runtime.taus == {} and set(gateway.suggested_escalation) == {"fast", "balanced"}
    with pytest.raises(BadRequest):
        gateway.recalibrate(0.2)


def test_thread_safety(gateway, msgs, data):
    errors = []

    def worker(k):
        try:
            for i in range(40):
                gateway.handle(msgs(data.test_texts[(k * 40 + i) % 120]))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and gateway.metrics.requests == 320


def test_unusable_cache_database_falls_back_to_memory(settings, artifacts, msgs):
    import dataclasses

    from finops_router.factory import build_gateway

    s = dataclasses.replace(settings, cache_path="/proc/definitely/not/writable/cache.sqlite")
    gw = build_gateway(s, artifacts)
    try:
        assert gw.cache._path == ":memory:"
        gw.handle(msgs(Q))
        assert gw.handle(msgs(Q)).cache_status == "HIT-EXACT"
    finally:
        gw.close()
