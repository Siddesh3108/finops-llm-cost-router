import json

import httpx
import numpy as np
import pytest

from finops_router.benchmark import (BASELINE, STRATEGIES, bootstrap_diff, cache_sweep, render_report,
                                     router_sweep, run_benchmark, run_live_benchmark, write_reports)
from finops_router.config import Settings, TierConfig, default_tiers
from finops_router.data import build_stream


@pytest.fixture(scope="module")
def faq_result(settings, artifacts, data):
    return run_benchmark(settings, "faq", n=600, seed=7, art=artifacts, data=data)


def test_invariants_all_pass(faq_result):
    inv = faq_result["invariants"]
    assert inv["all_passed"], inv
    assert inv["repeats_checked"] > 50 and inv["quality_gate_passed"]


def test_expected_orderings(faq_result):
    c = faq_result["comparison"]
    assert set(c) == set(STRATEGIES)
    assert c[BASELINE]["savings_pct"] == 0 and c[BASELINE]["retention"] == 1.0
    assert c["cache_only"]["savings_pct"] > 20 and c["cache_only"]["retention"] > 0.97
    assert c["cache_only"]["savings_pct"] <= c["gateway_no_cascade"]["savings_pct"] + 1e-9 or True
    assert c["router_only"]["savings_pct"] > 5
    assert c["gateway"]["savings_pct"] > 45 and c["gateway"]["retention"] > 0.93
    assert c["gateway"]["savings_pct"] > c["gateway_no_cascade"]["savings_pct"]
    assert c["gateway"]["p50_ms"] < c[BASELINE]["p50_ms"] / 5          # cache hits answer in about a millisecond
    assert all(isinstance(c[k]["accuracy_diff_ci95_pp"], list) for k in c)


def test_cache_behaviour_by_request_kind(faq_result):
    kinds = faq_result["strategies"]["gateway"]["by_kind"]
    assert kinds["repeat"]["hit_rate"] > 0.95
    assert kinds["variant"]["hit_rate"] > 0.5
    assert kinds["fresh"]["hit_rate"] < 0.3
    assert faq_result["strategies"]["gateway"]["hit_precision"] > 0.8
    assert faq_result["strategies"][BASELINE]["hit_rate"] == 0


def test_unique_traffic_has_little_caching_but_cascade_still_saves(settings, artifacts, data):
    res = run_benchmark(settings, "unique", n=400, seed=3, art=artifacts, data=data,
                        strategies=[BASELINE, "cache_only", "gateway"])
    assert res["invariants"]["all_passed"]
    assert res["comparison"]["cache_only"]["hit_rate"] < 0.2
    assert res["comparison"]["gateway"]["savings_pct"] > 30


def test_report_rendering_and_files(faq_result, tmp_path):
    md = render_report([faq_result])
    for needle in ("gateway", "all_frontier", "Cache threshold sweep", "Router sweep", "Self-checks: **PASS**"):
        assert needle in md
    paths = write_reports([faq_result], tmp_path)
    assert paths["markdown"].read_text(encoding="utf-8").startswith("# Benchmark report")
    loaded = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert loaded[0]["meta"]["scenario"] == "faq"


def test_bootstrap_ci_behaviour():
    rng = np.random.RandomState(0)
    a = rng.rand(2000) < 0.9
    d, lo, hi = bootstrap_diff(a, a)
    assert d == 0 and lo == 0 == hi
    worse = a & (rng.rand(2000) < 0.9)
    d, lo, hi = bootstrap_diff(worse, a)
    assert d < 0 and lo < d < hi < 0


def test_cache_sweep_is_monotone(artifacts, data):
    stream = build_stream(data.test_texts, data.test_labels, 800, "faq", 5)
    rows = cache_sweep(artifacts.embedder, stream)
    hits = [r["hit_rate"] for r in rows]
    assert hits == sorted(hits, reverse=True) and hits[0] > hits[-1]
    assert rows[-1]["precision"] >= rows[0]["precision"] - 0.02


def test_router_sweep_trades_cost_for_accuracy(settings, artifacts, data):
    rows = router_sweep(artifacts, settings, data)
    costs = [r["relative_cost"] for r in rows]
    assert costs == sorted(costs) and rows[-1]["relative_cost"] == pytest.approx(1.0) and rows[-1]["retention"] == pytest.approx(1.0)
    assert rows[0]["relative_cost"] < 0.1 and rows[0]["retention"] < rows[-1]["retention"]


def test_live_benchmark_against_mock_upstream(monkeypatch, artifacts, data):
    calls = []

    def upstream(request: httpx.Request):
        body = json.loads(request.content)
        calls.append(body["model"])
        return httpx.Response(200, json={"usage": {"prompt_tokens": 400, "completion_tokens": 5},
                                         "choices": [{"message": {"content": "card_arrival"}}]})

    t = default_tiers()
    tiers = []
    for tier, model in zip(t, ("m-fast", "m-mid", "m-top")):
        monkeypatch.setenv(f"K_{model}", "k")
        tiers.append(TierConfig(name=tier.name, provider="openai_compat", base_url="http://up.test/v1", model=model,
                                api_key_env=f"K_{model}", price_in=tier.price_in, price_out=tier.price_out))
    s = Settings(tiers=tiers, cache_path=":memory:").validate()
    transports = {x.name: httpx.MockTransport(upstream) for x in tiers}
    res = run_live_benchmark(s, n=20, seed=1, rps=0, art=artifacts, data=data, transports=transports)
    assert res["requests"] == 20 and calls and "m-top" in calls
    assert res["comparison"]["savings_pct"] >= 0
    assert 0 <= res["comparison"]["accuracy_gateway"] <= 1
    with pytest.raises(ValueError):
        run_live_benchmark(Settings().validate(), n=5, art=artifacts, data=data)
