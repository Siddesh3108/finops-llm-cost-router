import sys
import types

import numpy as np
import pytest

from finops_router.embeddings import (FastEmbedEmbedder, HashingEmbedder, TfidfSvdEmbedder, make_embedder,
                                       resolve_embedder)


@pytest.fixture(scope="module")
def emb(data):
    return TfidfSvdEmbedder(seed=0).fit(data.train_texts[:3000])


def test_shape_norm_determinism(emb):
    v = emb.encode(["How do I activate my card?", "My card has not arrived"])
    assert v.shape == (2, emb.dim) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(v, emb.encode(["How do I activate my card?", "My card has not arrived"]))
    assert emb.encode([]).shape == (0, emb.dim)


def test_paraphrase_closer_than_unrelated(emb):
    a, b, c = emb.encode(["How do I activate my new card?", "how can i activate the card i just received",
                          "Why was my transfer declined?"])
    assert a @ b > a @ c + 0.1


def test_unknown_text_gives_zero_vector_not_nan(emb):
    v = emb.encode(["", "zzzzqqqq xxxxyyyy"])
    assert np.isfinite(v).all()


def test_fingerprint_stable_and_distinct(data):
    a = TfidfSvdEmbedder(seed=0).fit(data.train_texts[:1000])
    b = TfidfSvdEmbedder(seed=0).fit(data.train_texts[:1000])
    c = TfidfSvdEmbedder(seed=0).fit(data.train_texts[1000:2000])
    assert a.fingerprint == b.fingerprint != c.fingerprint


def test_hashing_embedder():
    h = HashingEmbedder(dim=128)
    v = h.encode(["card arrived", "card arrived!"])
    assert v.shape == (2, 128) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > 0.8


def test_fit_needs_data():
    with pytest.raises(ValueError):
        TfidfSvdEmbedder().fit(["a", "b"])


def test_fastembed_unavailable_falls_back(monkeypatch, data):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes `import fastembed` raise ImportError
    assert resolve_embedder("fastembed", "any/model") == ("tfidf_svd", None)
    e = make_embedder("fastembed", data.train_texts[:500], seed=0)
    assert e.name == "tfidf_svd"


def test_fastembed_adapter_with_stub_model(monkeypatch):
    class StubTextEmbedding:
        def __init__(self, model_name, **kw):
            self.model_name = model_name

        def embed(self, texts):
            for t in texts:
                rng = np.random.RandomState(abs(hash(t)) % (2 ** 31))
                yield rng.randn(12)

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=StubTextEmbedding))
    kind, inst = resolve_embedder("fastembed", "stub/model")
    assert kind == "fastembed" and isinstance(inst, FastEmbedEmbedder) and inst.dim == 12
    v = inst.encode(["a", "b", "c"])
    assert v.shape == (3, 12) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert inst.fingerprint == "fastembed:stub/model:12" and not inst.picklable
