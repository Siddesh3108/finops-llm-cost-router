import json

import pytest

from finops_router.config import default_tiers
from finops_router.providers import ProviderError
from finops_router.recordings import (RecordedProvider, Record, RecordingStore, complete_qids, replay_tables,
                                      select_sample, tier_stats)

TIERS = default_tiers()


def rec(tier, qid, ok=True, correct=True, model=None, psig="p1", query=None, split="test", **kw):
    return Record(split=split, qid=qid, query=query or f"question {qid}", truth="x", tier=tier,
                  model=model or f"m-{tier}", psig=psig, ok=ok, text="x", label="x" if ok else None, correct=correct,
                  prompt_tokens=100, completion_tokens=5, latency_ms=50.0, ts=1.0, **kw)


def test_select_sample_is_balanced_deterministic_and_bounded(data):
    a = select_sample(data.test_texts, data.test_labels, "test", 154, seed=1)
    b = select_sample(data.test_texts, data.test_labels, "test", 154, seed=1)
    assert [x.qid for x in a] == [x.qid for x in b] and len({x.qid for x in a}) == 154
    from collections import Counter

    assert set(Counter(x.truth for x in a).values()) == {2}                   # exactly two per intent
    assert [x.qid for x in a] != [x.qid for x in select_sample(data.test_texts, data.test_labels, "test", 154, seed=2)]
    assert all(x.qid == f"test:{x.index}" and data.test_texts[x.index] == x.query for x in a)
    assert len(select_sample(data.test_texts, data.test_labels, "test", 10 ** 6, seed=1)) == len(data.test_texts)
    train = select_sample(data.train_texts, data.train_labels, "train", 10, seed=1)
    assert all(x.qid.startswith("train:") for x in train)


def test_store_roundtrip_filters_and_survives_torn_lines(tmp_path):
    store = RecordingStore(str(tmp_path / "r"))
    assert store.load() == {}
    store.append(rec("fast", "test:1", ok=False))
    store.append(rec("fast", "test:1", ok=True))                    # a retry replaces the failure
    store.append(rec("fast", "test:2", model="old-model"))          # model changed since: must be ignored
    store.append(rec("fast", "test:3", psig="stale"))               # prompt format changed: must be ignored
    with store.path.open("a", encoding="utf-8") as fh:
        fh.write('{"split": "test", "qid": "test:4", "quer')        # interrupted write
        fh.write("\nnot json at all\n")
    store.append(rec("fast", "test:5"))
    tiers = [t for t in TIERS if t.name == "fast"]
    tiers[0].model = "m-fast"
    got = store.load(tiers, "p1")
    assert set(got) == {("fast", "test:1"), ("fast", "test:5")} and got[("fast", "test:1")].ok
    assert len(store.load()) == 4                                   # unfiltered: everything parseable


def test_complete_qids_and_replay_tables():
    records = {}
    for t in TIERS:
        for q in ("test:3", "test:10", "test:7"):
            records[(t.name, q)] = rec(t.name, q, query="same text" if q == "test:7" else None)
    records[("frontier", "test:99")] = rec("frontier", "test:99")      # answered by one tier only
    records[("fast", "test:50")] = rec("fast", "test:50", ok=False)    # failed answer never counts
    assert complete_qids(records, TIERS, "test") == ["test:3", "test:7", "test:10"]
    assert complete_qids(records, TIERS, "train") == []
    tables, items = replay_tables(records, TIERS, "test")
    assert len(items) == 3 and set(tables) == {"fast", "balanced", "frontier"}
    records[("fast", "test:11")] = rec("fast", "test:11", query="same text")   # duplicate text, different qid
    for t in TIERS:
        records[(t.name, "test:11")] = rec(t.name, "test:11", query="same text")
    _, items2 = replay_tables(records, TIERS, "test")
    assert [q for q, _ in items2].count("same text") == 1            # one answer per distinct question text


def test_recorded_provider_replays_exactly_with_aliases():
    r = rec("fast", "test:1", query="How do I activate my card?", confidence=0.7)
    prov = RecordedProvider(TIERS[0], {"how do i activate my card?": r}, {"hi, how do i activate my card?": "how do i activate my card?"})
    for q in ("How do I  activate my CARD?", "Hi, how do I activate my card?"):
        res = prov.complete([{"role": "system", "content": "s"}, {"role": "user", "content": q}])
        assert (res.text, res.label, res.prompt_tokens, res.completion_tokens, res.latency_ms, res.confidence) == ("x", "x", 100, 5, 50.0, 0.7)
    with pytest.raises(ProviderError):
        prov.complete([{"role": "user", "content": "never recorded"}])


def test_tier_stats():
    records = {("fast", f"test:{i}"): rec("fast", f"test:{i}", correct=i % 2 == 0) for i in range(10)}
    records[("fast", "test:50")] = rec("fast", "test:50", ok=False)
    st = tier_stats(records, TIERS[:1])["fast"]
    assert st["n"] == 10 and st["accuracy"] == 0.5 and st["mean_prompt_tokens"] == 100 and st["mean_latency_ms"] == 50
    assert tier_stats(records, TIERS[1:2])["balanced"]["n"] == 0
