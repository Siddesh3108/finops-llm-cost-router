import dataclasses
import time

import pytest

from finops_router.collect import collect
from finops_router.recordings import Record, RecordingStore
from finops_router.tasks import IntentTask
from finops_router.training import load_or_train


@pytest.fixture()
def world(artifacts, data, llm, live_settings):
    srv = llm()
    st = live_settings(srv)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    return srv, st, light, task


def run(st, data, task, light, **kw):
    kw.setdefault("n_train", 30)
    kw.setdefault("n_test", 20)
    return collect(st, data, task, light.embedder, **kw)


def test_collects_real_http_answers_with_usage_and_latency(world, data):
    srv, st, light, task = world
    res = run(st, data, task, light)
    assert res["complete_train"] == 30 and res["complete_test"] == 20
    assert all(t["errors"] == 0 and t["ok"] == 50 for t in res["tiers"].values())
    recs = RecordingStore(st.recordings_dir).load(st.tiers, task.signature)
    assert len(recs) == 150
    r = recs[("frontier", "test:" + str(next(i for (t, q), _ in recs.items() if t == "frontier" and q.startswith("test:") for i in [int(q.split(":")[1])])))]
    assert r.ok and r.prompt_tokens > 50 and r.completion_tokens > 0 and r.latency_ms > 0 and r.model == "big-70b"
    assert r.label in light.labels and r.correct == (r.label == r.truth) and r.psig == task.signature
    assert set(srv.app.state.counts.values()) == {50}


def test_second_run_resumes_and_retries_only_failures(world, data):
    srv, st, light, task = world
    run(st, data, task, light)
    again = run(st, data, task, light)
    assert all(t["requested"] == 0 for t in again["tiers"].values())
    store = RecordingStore(st.recordings_dir)
    first = next(r for r in store.load(st.tiers, task.signature).values() if r.tier == "balanced")
    store.append(dataclasses.replace(first, ok=False, text="", label=None, correct=False, error="boom"))
    third = run(st, data, task, light)
    assert {n: t["requested"] for n, t in third["tiers"].items()} == {"fast": 0, "balanced": 1, "frontier": 0}
    assert third["complete_train"] + third["complete_test"] == 50
    no_retry = run(st, data, task, light, retry_errors=True)
    assert all(t["requested"] == 0 for t in no_retry["tiers"].values())


def test_daily_quota_stops_one_tier_cleanly_and_a_later_run_finishes(artifacts, data, llm, live_settings):
    from fake_llm import default_models

    models = default_models(1.0)
    models[2].daily_quota = 12
    srv = llm(models)
    st = live_settings(srv)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    res = run(st, data, task, light)
    assert res["tiers"]["frontier"]["exhausted"] and res["tiers"]["frontier"]["ok"] == 12
    assert "per day" in res["tiers"]["frontier"]["message"] or "TPD" in res["tiers"]["frontier"]["message"]
    assert res["tiers"]["fast"]["ok"] == 50 and not res["tiers"]["fast"]["exhausted"]
    assert res["complete_train"] + res["complete_test"] < 50
    srv2 = llm()   # "tomorrow": the quota has reset
    st2 = dataclasses.replace(st, tiers=[dataclasses.replace(t, base_url=srv2.base_url) for t in st.tiers])
    done = run(st2, data, task, light)
    assert {n: t["requested"] for n, t in done["tiers"].items()} == {"fast": 0, "balanced": 0, "frontier": 38}
    assert done["complete_train"] == 30 and done["complete_test"] == 20


def test_rpm_pacing_prevents_hammering(artifacts, data, llm, live_settings):
    srv = llm()
    st = live_settings(srv, tier_kw={"rpm": 600.0})          # 10 requests per second per tier
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    t0 = time.time()
    res = run(st, data, task, light, n_train=14, n_test=8)    # 22 requests per tier, strictly paced
    assert time.time() - t0 >= 1.9 and all(t["errors"] == 0 for t in res["tiers"].values())


def test_invalid_key_aborts_that_tier_immediately(artifacts, data, llm, live_settings, monkeypatch):
    srv = llm(api_key="right")
    monkeypatch.setenv("GOOD_KEY", "right")
    monkeypatch.setenv("BAD_KEY", "wrong")
    st = live_settings(srv)
    tiers = [dataclasses.replace(t, api_key_env="GOOD_KEY" if t.name != "balanced" else "BAD_KEY") for t in st.tiers]
    st = dataclasses.replace(st, tiers=tiers)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    res = run(st, data, task, light)
    assert "HTTP 401" in res["tiers"]["balanced"]["aborted"] and res["tiers"]["balanced"]["ok"] == 0
    assert res["tiers"]["fast"]["ok"] == 50 and res["tiers"]["frontier"]["ok"] == 50


def test_refusals_are_recorded_as_wrong_answers(artifacts, data, llm, live_settings):
    from fake_llm import default_models

    models = default_models(1.0)
    models[0].style = "refuse"
    srv = llm(models)
    st = live_settings(srv)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    res = run(st, data, task, light, n_train=10, n_test=5)
    stats = res["tier_stats"]["fast"]
    assert stats["n"] == 15 and stats["accuracy"] == 0 and stats["unparseable"] == 15


def test_reasoning_models_need_token_room(artifacts, data, llm, live_settings):
    from fake_llm import default_models

    models = default_models(1.0)
    models[2].reasoning = True
    srv = llm(models)
    st = live_settings(srv)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    res = run(st, data, task, light, n_train=10, n_test=5)
    assert res["tiers"]["frontier"]["aborted"] and "reasoning" in res["tiers"]["frontier"]["aborted"]
    roomy = live_settings(srv, tier_kw={})
    roomy = dataclasses.replace(roomy, tiers=[dataclasses.replace(t, max_tokens=300) if t.name == "frontier" else t
                                              for t in roomy.tiers])
    ok = run(roomy, data, task, light, n_train=10, n_test=5)
    assert ok["tiers"]["frontier"]["ok"] == 15 and not ok["tiers"]["frontier"]["aborted"]


def test_think_blocks_and_chatty_answers_are_parsed(artifacts, data, llm, live_settings):
    from fake_llm import default_models

    models = default_models(1.0)
    models[0].style, models[1].style = "think", "verbose"
    srv = llm(models)
    st = live_settings(srv)
    light = load_or_train(st, data)
    task = IntentTask(light.labels, light.train_emb, light.train_labels, st.shortlist_k)
    res = run(st, data, task, light, n_train=20, n_test=10)
    assert res["tier_stats"]["fast"]["unparseable"] == 0 and res["tier_stats"]["balanced"]["unparseable"] == 0


def test_stop_event_interrupts_but_keeps_progress(world, data):
    import threading

    srv, st, light, task = world
    stop = threading.Event()
    stop.set()
    res = run(st, data, task, light, stop=stop)
    assert all(t["interrupted"] and t["ok"] == 0 for t in res["tiers"].values())
