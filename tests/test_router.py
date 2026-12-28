import numpy as np
import pytest

from finops_router.config import default_tiers
from finops_router.router import (FEATURE_NAMES, ConstModel, HeuristicRouter, StaticRouter, build_router_features,
                                  calibrate_cascade, calibrate_hybrid, calibrate_taus, evaluate_cascade,
                                  evaluate_hybrid, evaluate_policy, expected_unit_cost, heuristic_complexity,
                                  heuristic_features, make_gbm, train_learned_router)

TIERS = default_tiers()
UNIT = {t.name: expected_unit_cost(t) for t in TIERS}
F, B, FR = (UNIT[n] for n in ("fast", "balanced", "frontier"))


def test_heuristic_orders_prompts():
    simple = heuristic_complexity("How do I activate my card?")
    reasoning = heuristic_complexity(
        "Explain step by step how to compare two mortgage offers and analyze the trade-offs. "
        "Why does the fixed rate matter? Justify your answer.")
    code = heuristic_complexity("```python\ndef merge(a, b):\n    pass\n``` implement and debug this algorithm")
    assert simple < 0.25 < reasoning and code > 0.6
    assert len(heuristic_features("hello world")) == len(FEATURE_NAMES)


def test_static_and_heuristic_routers():
    assert StaticRouter(TIERS, "frontier").route("x").tier == "frontier"
    assert StaticRouter(TIERS, "cheapest").route("x").tier == "fast"
    h = HeuristicRouter(TIERS)
    assert h.route("What is my balance?").tier == "fast"
    assert h.route("```def f(): pass``` explain, analyze and debug the algorithm step by step").tier == "frontier"
    with pytest.raises(ValueError):
        StaticRouter(TIERS, "median")
    assert HeuristicRouter(TIERS[:1]).route("anything").tier == "fast"


def test_evaluate_policy_by_hand():
    p = {"fast": np.array([.9, .2, .2, .2]), "balanced": np.array([.9, .9, .2, .2])}
    ok = {"fast": np.array([1, 0, 0, 0], bool), "balanced": np.array([1, 1, 0, 0], bool),
          "frontier": np.array([1, 1, 1, 0], bool)}
    acc, cost, shares = evaluate_policy(p, ok, TIERS, UNIT, {"fast": .5, "balanced": .5})
    assert acc == pytest.approx(3 / 4) and cost == pytest.approx((F + B + 2 * FR) / 4)
    assert shares == {"fast": .25, "balanced": .25, "frontier": .5}


def test_evaluate_cascade_by_hand():
    conf = {"fast": np.array([.9, .3, .3, .3]), "balanced": np.array([.9, .8, .2, .2])}
    ok = {"fast": np.array([1, 0, 0, 0], bool), "balanced": np.array([1, 1, 0, 0], bool),
          "frontier": np.array([1, 1, 1, 0], bool)}
    acc, cost, shares = evaluate_cascade(conf, ok, TIERS, UNIT, {"fast": .5, "balanced": .5})
    # sample0: fast | sample1: fast+balanced | samples 2,3: fast+balanced+frontier
    assert acc == pytest.approx(3 / 4)
    assert cost == pytest.approx((F + (F + B) + 2 * (F + B + FR)) / 4)
    assert shares == {"fast": .25, "balanced": .25, "frontier": .5}


def test_hybrid_equals_cascade_when_starting_at_first_tier():
    rng = np.random.RandomState(0)
    n = 500
    conf = {"fast": rng.rand(n), "balanced": rng.rand(n)}
    ok = {k: rng.rand(n) < v for k, v in (("fast", .6), ("balanced", .8), ("frontier", .92))}
    p = {"fast": rng.rand(n), "balanced": rng.rand(n)}
    th = {"fast": .5, "balanced": .5}
    a1, c1, _ = evaluate_cascade(conf, ok, TIERS, UNIT, th)
    a2, c2, _, shares = evaluate_hybrid(p, conf, ok, TIERS, UNIT, {"fast": 0.0, "balanced": 0.0}, th)
    assert (a1, c1) == (pytest.approx(a2), pytest.approx(c2)) and sum(shares.values()) == pytest.approx(1.0)


def _synthetic(n=3000, seed=1):
    rng = np.random.RandomState(seed)
    difficulty = rng.rand(n)
    ok = {"fast": rng.rand(n) > difficulty * 0.95, "balanced": rng.rand(n) > difficulty * 0.6,
          "frontier": rng.rand(n) > difficulty * 0.25}
    noise = lambda: np.clip(rng.randn(n) * 0.1, -1, 1)
    p = {"fast": np.clip(1 - difficulty + noise(), 0, 1), "balanced": np.clip(1 - 0.6 * difficulty + noise(), 0, 1)}
    conf = {"fast": np.clip(1 - difficulty + noise() * 2, 0, 1), "balanced": np.clip(1 - .6 * difficulty + noise(), 0, 1)}
    return p, conf, ok


def test_calibration_meets_quality_target_and_is_monotone_in_cost():
    p, conf, ok = _synthetic()
    acc_front = ok["frontier"].mean()
    costs = []
    for target in (0.90, 0.95, 0.99):
        taus, rep = calibrate_taus(p, ok, TIERS, UNIT, target)
        assert rep["expected_accuracy"] >= target * acc_front - 1e-9 and rep["feasible"]
        costs.append(rep["expected_relative_cost"])
        th, crep = calibrate_cascade(conf, ok, TIERS, UNIT, target)
        assert crep["expected_accuracy"] >= target * acc_front - 1e-9
        starts, hrep = calibrate_hybrid(p, conf, ok, TIERS, UNIT, th, target)
        assert hrep["expected_accuracy"] >= target * acc_front - 1e-9
        assert hrep["expected_relative_cost"] <= crep["expected_relative_cost"] + 1e-9  # skipping never costs more
    assert costs[0] <= costs[1] <= costs[2] + 1e-9


def test_perfect_quality_target_sends_everything_to_frontier_when_cheap_tiers_err():
    p, conf, ok = _synthetic()
    taus, rep = calibrate_taus(p, ok, TIERS, UNIT, 1.0)
    assert rep["expected_accuracy"] >= ok["frontier"].mean() - 1e-9


def test_single_tier_has_nothing_to_route():
    ok = {"frontier": np.ones(10, bool)}
    taus, rep = calibrate_taus({}, ok, TIERS[-1:], UNIT, 0.98)
    assert taus == {} and rep["expected_relative_cost"] == 1.0


def test_train_router_handles_degenerate_labels_and_two_tiers():
    rng = np.random.RandomState(0)
    n = 300
    emb = rng.randn(n, 16).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    texts = [f"question number {i} about cards" for i in range(n)]
    two = [TIERS[0], TIERS[2]]
    ok = {"fast": np.ones(n, bool), "frontier": rng.rand(n) > 0.1}  # fast is always right -> constant model
    router, rep = train_learned_router(two, texts, emb, ok, ref_emb=emb[:50], ood_sim=0.0,
                                       backend="sklearn", seed=0, target_retention=0.98)
    assert isinstance(router.models["fast"], ConstModel)
    d = router.route(texts[0], emb[0])
    assert d.tier in ("fast", "frontier")
    ok2 = {"fast": rng.rand(n) > 0.4, "frontier": rng.rand(n) > 0.1}
    router2, _ = train_learned_router(two, texts, emb, ok2, ref_emb=emb[:50], ood_sim=0.0,
                                      backend="sklearn", seed=0, target_retention=0.9)
    assert 0.0 <= router2.proba(texts[1], emb[1])["fast"] <= 1.0


def test_learned_router_guards_and_fast_path(artifacts, data):
    r = artifacts.router
    emb = artifacts.embedder
    names = {t.name for t in TIERS}
    q = data.test_texts[0]
    d = r.route(q, emb.encode_one(q))
    assert d.tier in names and set(d.probs) == {"fast", "balanced"} and all(0 <= v <= 1 for v in d.probs.values())

    hard = ("Explain step by step how to compare two mortgage offers, analyze the trade-offs of fixed versus "
            "variable rates, and justify which you would pick. Why does the amortization schedule matter?")
    assert r.route(hard, emb.encode_one(hard)).tier == "frontier"
    code = "```python\ndef merge(a, b):\n    pass\n``` debug and implement this algorithm"
    assert r.route(code, emb.encode_one(code)).tier == "frontier"
    # out-of-domain guard, tested with a controlled embedding that is unlike every reference query
    far = -r.ref_emb.mean(axis=0)
    far = (far / np.linalg.norm(far)).astype(np.float32)
    assert float(np.max(r.ref_emb @ far)) < r.ood_sim
    dec = r.route(q, far)
    assert dec.tier == "frontier" and dec.guard in ("ood", None)
    assert r.route(q, far, use_ood_guard=False, use_heuristic_guard=False).guard is None

    # the single-request fast path must reproduce the batch feature pipeline exactly
    texts = data.test_texts[:25] + [hard, code]
    embs = emb.encode(texts)
    batch = build_router_features(texts, embs, r.pca)
    for i, t in enumerate(texts):
        assert np.allclose(batch[i], r.features_one(t, embs[i])[0], atol=1e-4)
    # cascade mode uses its own start thresholds but must still produce valid decisions
    assert r.route(q, emb.encode_one(q), cascade=True).tier in names


def test_guards_can_be_disabled(artifacts):
    r = artifacts.router
    e = artifacts.embedder
    text = "qwxz vbnm plkj hgfd"
    off = r.route(text, e.encode_one(text), use_ood_guard=False, use_heuristic_guard=False)
    assert off.guard is None


def test_recalibrate_is_monotone_and_restorable(artifacts):
    r = artifacts.router
    saved = (dict(r.taus), dict(r.taus_cascade))
    try:
        strict = r.recalibrate(0.995)
        loose = r.recalibrate(0.90)
        assert loose["expected_relative_cost"] <= strict["expected_relative_cost"] + 1e-9
        assert loose["cascade"]["expected_relative_cost"] <= strict["cascade"]["expected_relative_cost"] + 1e-9
        assert set(loose["taus"]) == {"fast", "balanced"}
    finally:
        r.taus, r.taus_cascade = saved


def test_gbm_backends():
    backend, est = make_gbm("sklearn", 0)
    assert backend == "sklearn"
    X = np.random.RandomState(0).randn(200, 5)
    y = (X[:, 0] > 0).astype(int)
    est.fit(X, y)
    assert est.predict_proba(X).shape == (200, 2)
    try:
        import lightgbm  # noqa: F401
    except Exception:
        with pytest.raises(Exception):
            make_gbm("lightgbm", 0)
        assert make_gbm("auto", 0)[0] == "sklearn"
    else:
        assert make_gbm("auto", 0)[0] == "lightgbm"
