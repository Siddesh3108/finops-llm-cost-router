import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import live_tiers
from finops_router.benchmark import render_report, run_live_benchmark, run_replay_benchmark
from finops_router.collect import collect
from finops_router.config import Settings, default_tiers
from finops_router.factory import build_gateway
from finops_router.recordings import RecordingStore
from finops_router.router import evaluate_agreement, expected_unit_cost, select_policy
from finops_router.server import create_app
from finops_router.tasks import IntentTask
from finops_router.training import MIN_TRAIN_SAMPLES, load_or_train


@pytest.fixture(scope="module")
def world(artifacts, data, tmp_path_factory):
    from fake_llm import RunningServer, create_fake_llm, default_models

    mp = pytest.MonkeyPatch()
    mp.setenv("FAKE_KEY", "k")
    root = tmp_path_factory.mktemp("live_world")
    with RunningServer(create_fake_llm(default_models(1.0), artifacts.standins, artifacts.labels)) as srv:
        st = Settings(tiers=live_tiers(srv.base_url), recordings_dir=str(root / "rec"), artifacts_dir=str(root / "art"),
                      reports_dir=str(root / "rep"), cache_path=":memory:").validate()
        light = load_or_train(st, data)
        task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
        collect(st, data, task, light.embedder, n_train=150, n_test=80)
        art = load_or_train(st, data)
        yield SimpleNamespace(srv=srv, st=st, light=light, task=task, art=art, root=root)
    mp.undo()


def test_light_artifacts_work_without_any_recordings(world, data):
    light = world.light
    assert light.router is None and light.standins == {} and light.guards is not None
    assert light.meta["mode"] == "live" and light.meta["policy"]["cascade"] == "off"
    assert "collect" in light.meta["policy"]["reason"]
    assert light.train_emb.shape[0] == len(data.train_texts) and 0.5 <= light.cache_threshold <= 0.99
    assert light.meta["shortlist_recall"] > 0.9


def test_router_and_policy_are_learned_from_the_real_recordings(world):
    art, st = world.art, world.st
    m = art.meta
    assert art.router is not None and m["recordings"]["train_complete"] == 150 >= MIN_TRAIN_SAMPLES
    assert m["recordings"]["test_complete"] == 80
    assert m["policy"]["cascade"] in ("off", "confidence", "agreement") and "off" in m["policy"]["candidates"]
    assert set(m["router"]["model_kinds"]) == {"fast", "balanced"} and "agreement" in m["policy"]["candidates"]
    # unit costs come from measured token usage, not from a configured guess
    recs = RecordingStore(st.recordings_dir).load(st.tiers, world.task.signature)
    rows = [r for (t, _), r in recs.items() if t == "frontier" and r.split == "train" and r.ok]
    mean_pt = sum(r.prompt_tokens for r in rows) / len(rows)
    mean_ct = sum(r.completion_tokens for r in rows) / len(rows)
    tier = st.tiers[2]
    assert art.router.unit_costs["frontier"] == pytest.approx((mean_pt * tier.price_in + mean_ct * tier.price_out) / 1e6)
    assert art.router.unit_costs["frontier"] != pytest.approx(expected_unit_cost(tier))
    assert mean_pt < 250                                     # shortlist prompts, not 77 labels per request


def test_artifacts_are_cached_and_rebuilt_when_recordings_change(world, data):
    again = load_or_train(world.st, data)
    assert again.meta["created_unix"] == world.art.meta["created_unix"]
    collect(world.st, data, world.task, world.light.embedder, n_train=160, n_test=80)
    newer = load_or_train(world.st, data)
    assert newer.meta["created_unix"] != world.art.meta["created_unix"] and newer.meta["recordings"]["train_complete"] == 160


def test_gateway_prices_requests_from_real_usage(world, data):
    st, art, task = world.st, load_or_train(world.st, data), world.task
    gw = build_gateway(st, art)
    try:
        q, truth = data.test_texts[0], data.test_labels[0]
        r = gw.handle(task.messages(q, art.embedder.encode_one(q)), namespace=task.namespace, task=task.flag,
                      truth=truth, params={"temperature": 0})
        by_tier = {t.name: t for t in st.tiers}
        expected = sum((c.prompt_tokens * by_tier[c.tier].price_in + c.completion_tokens * by_tier[c.tier].price_out) / 1e6
                       for c in r.calls)
        assert r.cost_usd == pytest.approx(expected) and r.cost_usd > 0
        assert r.label in art.labels and r.correct is (r.label == truth)
        assert gw.runtime.cascade_mode == art.meta["policy"]["cascade"] and gw.runtime.router_mode == "learned"
        assert all(not c.simulated for c in r.calls)
    finally:
        gw.close()


def test_select_policy_picks_the_cheapest_option_that_meets_the_target():
    report = {"expected_accuracy": 0.95, "expected_relative_cost": 0.8,
              "hybrid": {"expected_accuracy": 0.94, "expected_relative_cost": 0.5, "expected_latency_ms": 900.0}}
    agree = (0.93, 0.3, 700.0, {})
    pick = select_policy(report, agree, acc_final=0.96, base_cost=1.0, target_retention=0.95)   # goal 0.912
    assert pick["cascade"] == "agreement" and set(pick["feasible"]) == {"off", "confidence", "agreement"}
    strict = select_policy(report, agree, acc_final=0.96, base_cost=1.0, target_retention=0.985)  # goal 0.9456
    assert strict["cascade"] == "off" and strict["feasible"] == ["off"] or strict["cascade"] == "off"
    impossible = select_policy(report, None, acc_final=1.0, base_cost=1.0, target_retention=1.0)
    assert impossible["cascade"] == "off" and impossible["feasible"] == []
    tie = select_policy({"expected_accuracy": 0.9, "expected_relative_cost": 0.5, "hybrid": {
        "expected_accuracy": 0.9, "expected_relative_cost": 0.5, "expected_latency_ms": 100.0}}, None, 0.9, 1.0, 0.9)
    assert tie["cascade"] == "off"                                   # equal cost: keep the simpler policy


def test_evaluate_agreement_by_hand():
    tiers = default_tiers()
    unit = {"fast": 1.0, "balanced": 10.0, "frontier": 100.0}
    pred = {"fast": ["a", "a", "a", None], "balanced": ["a", "b", "a", None], "frontier": ["a", "b", "c", "d"]}
    ok = {"fast": np.array([1, 1, 1, 0], bool), "balanced": np.array([1, 0, 1, 0], bool),
          "frontier": np.array([1, 1, 0, 1], bool)}
    acc, cost, lat, shares = evaluate_agreement(pred, ok, tiers, unit, {"fast": 1, "balanced": 2, "frontier": 3})
    # q0: agree at balanced (correct) | q1: disagree -> frontier (correct) | q2: agree at balanced (correct)
    # q3: unparseable never agrees -> frontier (correct)
    assert acc == pytest.approx(1.0) and shares == {"fast": 0.0, "balanced": 0.5, "frontier": 0.5}
    assert cost == pytest.approx((11 + 111 + 11 + 111) / 4) and lat == pytest.approx((3 + 6 + 3 + 6) / 4)
    two = evaluate_agreement(pred, ok, [tiers[0], tiers[2]], unit)   # two tiers: nothing can be verified
    assert two[3] == {"fast": 0.0, "frontier": 1.0}


def test_replay_benchmark_on_real_recordings_passes_its_self_checks(world, data):
    art = load_or_train(world.st, data)
    res = run_replay_benchmark(world.st, "faq", art=art, data=data)
    inv = res["invariants"]
    assert inv["all_passed"], inv
    assert res["meta"]["mode"] == "replay" and res["meta"]["recorded_questions"] == 80
    assert {"all_frontier", "cache_only", "router_only", "gateway"} <= set(res["strategies"])
    rows = res["meta"]["tier_sample"]
    assert rows["frontier"]["model"] == "big-70b" and 0 < rows["fast"]["accuracy"] < rows["frontier"]["accuracy"] <= 1
    base, gw = res["comparison"]["all_frontier"], res["comparison"]["gateway"]
    assert base["savings_pct"] == 0 and gw["savings_pct"] > 20 and 0 < gw["retention"] <= 1.2
    assert res["strategies"]["all_frontier"]["accuracy"] == pytest.approx(rows["frontier"]["accuracy"], abs=0.1)
    assert res["meta"]["requests"] == 160                       # 80 recorded questions / (1 - 0.5 repeat share)
    text = render_report([res])
    assert "real model data" in text.lower() and "`big-70b`" in text and "real API calls" in text
    unique = run_replay_benchmark(world.st, "unique", art=art, data=data)
    assert unique["meta"]["requests"] == 80 and unique["invariants"]["all_passed"]
    heavy = run_replay_benchmark(world.st, "heavy", art=art, data=data)
    assert heavy["meta"]["requests"] == 320


def test_replay_benchmark_refuses_to_run_without_recordings(world, data, tmp_path):
    import dataclasses

    empty = dataclasses.replace(world.st, recordings_dir=str(tmp_path / "none"))
    with pytest.raises(ValueError, match="collect"):
        run_replay_benchmark(empty, "faq", art=world.light, data=data)


def test_live_ab_benchmark_makes_real_calls(world, data):
    art = load_or_train(world.st, data)
    before = sum(world.srv.app.state.counts.values())
    res = run_live_benchmark(world.st, n=12, seed=3, art=art, data=data)
    assert sum(world.srv.app.state.counts.values()) > before
    c = res["comparison"]
    assert 0 <= c["accuracy_baseline"] <= 1 and 0 <= c["accuracy_gateway"] <= 1 and c["policy"] in ("off", "confidence", "agreement")


def test_server_in_live_mode(world, data):
    art = load_or_train(world.st, data)
    gw = build_gateway(world.st, art)
    with TestClient(create_app(world.st, gateway=gw)) as client:
        h = client.get("/health").json()
        assert h["mode"] == "live" and h["models"]["frontier"] == "big-70b" and h["simulated"] is False
        q = data.test_texts[3]
        body = {"model": "auto", "temperature": 0, "messages": world.task.messages(q, art.embedder.encode_one(q))}
        r = client.post("/v1/chat/completions", json=body,
                        headers={"X-Finops-Task": "classify", "X-Finops-Namespace": world.task.namespace,
                                 "X-Finops-Truth": data.test_labels[3]})
        assert r.status_code == 200 and r.json()["x_finops"]["label"] in art.labels
        stats = client.get("/stats").json()
        assert stats["mode"] == "live" and stats["quality"]["labeled_requests"] == 1
        assert client.post("/admin/simulate", json={"n": 5}).status_code == 400
        assert client.patch("/admin/config", json={"cascade_mode": "agreement"}).json()["runtime"]["cascade_mode"] == "agreement"
