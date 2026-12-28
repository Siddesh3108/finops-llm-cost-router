import threading

import numpy as np
import pytest

from finops_router.cache import SemanticCache, normalize_query


def vec(*xs, dim=8):
    v = np.zeros(dim, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def resp(text="answer", **kw):
    return {"text": text, "tier": "fast", "label": "x", "completion_tokens": 5, **kw}


def test_exact_semantic_and_miss():
    c = SemanticCache(dim=8, threshold=0.9)
    c.store("How do I activate my card?", vec(1, 0), resp("A"))
    hit = c.lookup("how do i  activate my CARD?", vec(0, 1), threshold=0.9)  # normalised text -> exact
    assert hit and hit.match == "exact" and hit.score == 1.0 and hit.response["text"] == "A"
    near = c.lookup("something else", vec(1, 0.1))
    assert near and near.match == "semantic" and near.score > 0.99
    assert c.lookup("unrelated", vec(0, 1)) is None
    s = c.stats()
    assert (s["exact_hits"], s["semantic_hits"], s["misses"]) == (1, 1, 1) and s["hit_rate"] == pytest.approx(2 / 3)


def test_threshold_is_respected():
    c = SemanticCache(dim=8)
    c.store("a", vec(1, 0), resp())
    q = vec(1, 0.5)  # cosine ~0.894
    assert c.lookup("b", q, threshold=0.95) is None
    assert c.lookup("b", q, threshold=0.85) is not None
    assert c.lookup("b", q, threshold=1.5) is None  # semantic matching effectively disabled


def test_namespaces_are_isolated():
    c = SemanticCache(dim=8)
    c.store("q", vec(1), resp("one"), namespace="sys:a")
    assert c.lookup("q", vec(1), namespace="sys:b") is None
    assert c.lookup("q", vec(1), namespace="sys:a").response["text"] == "one"
    assert c.clear("sys:a") == 1 and len(c) == 0


def test_ttl_expiry():
    clock = Clock()
    c = SemanticCache(dim=8, ttl_s=60, clock=clock)
    c.store("q", vec(1), resp())
    clock.t += 30
    assert c.lookup("q", vec(1)) is not None
    clock.t += 31
    assert c.lookup("q", vec(1)) is None and c.lookup("other", vec(1)) is None
    assert c.purge_expired() == 1 and len(c) == 0


def test_lru_eviction_keeps_recently_used():
    clock = Clock()
    c = SemanticCache(dim=8, max_entries=3, clock=clock)
    for i, name in enumerate("abc"):
        clock.t += 1
        c.store(name, vec(*([0] * i + [1])), resp(name))
    clock.t += 1
    assert c.lookup("a", vec(1)) is not None  # refresh 'a'
    clock.t += 1
    c.store("d", vec(0, 0, 0, 1), resp("d"))   # evicts the least recently used: 'b'
    assert len(c) == 3 and c.stats()["evictions"] == 1
    assert c.lookup("b", vec(0, 1), threshold=0.99) is None
    assert c.lookup("a", vec(1)) is not None and c.lookup("c", vec(0, 0, 1)) is not None


def test_same_key_replaces_entry():
    c = SemanticCache(dim=8)
    c.store("q", vec(1), resp("old"))
    c.store("Q ", vec(1), resp("new"))
    assert len(c) == 1 and c.lookup("q", vec(1)).response["text"] == "new"


def test_grows_beyond_initial_capacity():
    c = SemanticCache(dim=8, max_entries=10_000)
    rng = np.random.RandomState(0)
    vs = rng.randn(700, 8).astype(np.float32)
    vs /= np.linalg.norm(vs, axis=1, keepdims=True)
    for i, v in enumerate(vs):
        c.store(f"q{i}", v, resp(str(i)))
    assert len(c) == 700
    assert all(c.lookup("zzz", vs[i], threshold=0.999).response["text"] == str(i) for i in (0, 255, 256, 699))


def test_persistence_and_fingerprint(tmp_path):
    path = str(tmp_path / "cache.sqlite")
    c = SemanticCache(dim=8, path=path, fingerprint="space-1")
    c.store("persisted question", vec(1, 2), resp("kept"))
    assert c.lookup("persisted question", vec(1, 2)) is not None
    c.close()
    again = SemanticCache(dim=8, path=path, fingerprint="space-1")
    hit = again.lookup("persisted question", vec(1, 2))
    assert hit and hit.response["text"] == "kept" and hit.hits == 2  # hit counters survive restarts
    again.close()
    changed = SemanticCache(dim=8, path=path, fingerprint="space-2")  # embedder changed -> start clean
    assert len(changed) == 0 and changed.lookup("persisted question", vec(1, 2)) is None
    changed.close()


def test_dimension_mismatch_raises():
    c = SemanticCache(dim=8)
    with pytest.raises(ValueError):
        c.store("q", np.ones(4, dtype=np.float32), resp())
    c.store("q", vec(1), resp())
    with pytest.raises(ValueError):
        c.lookup("q2", np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError):
        SemanticCache(dim=0)


def test_thread_safety():
    c = SemanticCache(dim=8, max_entries=50)
    errors = []

    def worker(seed):
        rng = np.random.RandomState(seed)
        try:
            for i in range(200):
                v = rng.randn(8).astype(np.float32)
                v /= np.linalg.norm(v)
                c.store(f"{seed}-{i}", v, resp())
                c.lookup(f"{seed}-{i}", v)
                c.lookup("x", v, threshold=0.5)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(c) <= 50


def test_top_entries_and_normalize():
    c = SemanticCache(dim=8)
    c.store("popular", vec(1), resp())
    for _ in range(3):
        c.lookup("popular", vec(1))
    c.store("rare", vec(0, 1), resp())
    top = c.top_entries(2)
    assert top[0]["query"] == "popular" and top[0]["hits"] == 3
    assert normalize_query("  Hello   WORLD ") == "hello world"
