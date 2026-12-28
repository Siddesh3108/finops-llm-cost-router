import dataclasses
import time

import numpy as np
import pytest

from finops_router.config import Settings, default_tiers
from finops_router.training import (artifact_key, calibrate_cache_threshold, load_or_train, nn_similarity,
                                    nn_to_reference)


def test_nn_similarity_excludes_self_and_finds_twin():
    rng = np.random.RandomState(0)
    e = rng.randn(40, 6).astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    e[7] = e[3]                       # an exact twin
    sim, idx = nn_similarity(e, chunk=16)
    assert idx[3] == 7 and idx[7] == 3 and sim[3] == pytest.approx(1.0, abs=1e-5)
    assert all(idx[i] != i for i in range(len(e)))
    one, _ = nn_similarity(e[:1])
    assert one[0] == 0.0


def test_nn_to_reference_excludes_self():
    rng = np.random.RandomState(1)
    e = rng.randn(30, 5).astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    ref_idx = np.array([0, 5, 9, 20])
    sim = nn_to_reference(e, e[ref_idx], ref_idx, chunk=8)
    for i in range(len(e)):
        cands = [j for j in ref_idx if j != i]
        assert sim[i] == pytest.approx(max(e[i] @ e[j] for j in cands), abs=1e-5)


def test_cache_threshold_calibration():
    sim = np.array([0.95] * 50 + [0.85] * 50 + [0.6] * 100, dtype=np.float32)
    match = np.array([True] * 50 + [True] * 40 + [False] * 10 + [True] * 50 + [False] * 50)
    thr, curve = calibrate_cache_threshold(sim, match, target_precision=0.99)
    assert thr == pytest.approx(0.86, abs=0.011)      # first threshold excluding the 0.85 group
    thr2, _ = calibrate_cache_threshold(sim, match, target_precision=0.90)
    assert thr2 <= thr and len(curve) > 40
    thr3, _ = calibrate_cache_threshold(sim, ~match, target_precision=0.999)
    assert thr3 == 0.99                               # unreachable target -> be conservative


def test_artifact_key_depends_on_what_matters(data):
    base = Settings().validate()
    k = artifact_key(base, "tfidf_svd", data)
    assert k == artifact_key(Settings().validate(), "tfidf_svd", data)
    assert k != artifact_key(dataclasses.replace(base, target_retention=0.9), "tfidf_svd", data)
    assert k != artifact_key(base, "hashing", data)
    assert k != artifact_key(dataclasses.replace(base, tiers=default_tiers()[::2]), "tfidf_svd", data)
    assert k != artifact_key(base, "tfidf_svd", data.subset(max_train=1000))
    # things that do not change the models must not trigger retraining
    assert k == artifact_key(dataclasses.replace(base, port=9999, cache_threshold=0.9, host="0.0.0.0"), "tfidf_svd", data)


def test_train_save_load_and_self_heal(tmp_path, data):
    small = data.subset(max_train=2310, max_test=770, seed=0)
    t = default_tiers()
    s = Settings(tiers=[t[0], t[2]], artifacts_dir=str(tmp_path), gbm_backend="sklearn", cache_path=":memory:").validate()
    art = load_or_train(s, small)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(f.endswith(".joblib") for f in files) and any(f.endswith(".json") for f in files)
    m = art.meta
    assert m["router"]["backend"] == "sklearn" and set(m["standin_test_accuracy"]) == {"fast", "frontier"}
    assert m["standin_test_accuracy"]["frontier"] > m["standin_test_accuracy"]["fast"]
    assert 0.5 <= art.cache_threshold <= 0.99 and set(art.router.taus) == {"fast"}

    t0 = time.time()
    again = load_or_train(s, small)                      # second call loads from disk
    assert again.meta["created_unix"] == m["created_unix"] and time.time() - t0 < 5

    joblib_file = next(tmp_path.glob("*.joblib"))
    joblib_file.write_bytes(b"corrupted")                # a damaged file must not crash startup
    healed = load_or_train(s, small)
    assert healed.meta["created_unix"] != m["created_unix"] and joblib_file.stat().st_size > 1000


def test_trained_models_are_ordered_by_capability(artifacts):
    acc = artifacts.meta["standin_test_accuracy"]
    assert acc["fast"] < acc["balanced"] < acc["frontier"]
    assert acc["frontier"] > 0.88 and acc["fast"] > 0.6
    r = artifacts.meta["router"]
    assert r["feasible"] and r["expected_accuracy"] >= r["goal"] - 1e-9 and r["expected_relative_cost"] < 1.0
    assert artifacts.meta["cascade"]["expected_relative_cost"] < r["expected_relative_cost"]
