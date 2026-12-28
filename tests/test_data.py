import random

from finops_router.data import SCENARIOS, build_stream, perturb


def test_banking77_shape(data):
    assert len(data.labels) == 77
    assert len(data.train_texts) == len(data.train_labels) == 10003
    assert len(data.test_texts) == len(data.test_labels) == 3080
    assert all(t.strip() for t in data.train_texts + data.test_texts)
    assert set(data.test_labels) <= set(data.labels)


def test_subset_keeps_every_intent(data):
    sub = data.subset(max_train=770, max_test=385, seed=1)
    assert set(sub.train_labels) == set(data.labels)
    assert len(sub.train_texts) <= 770 and len(sub.test_texts) <= 385


def test_unique_stream_never_reuses_a_source_row(data):
    from collections import Counter

    s = build_stream(data.test_texts, data.test_labels, 1000, "unique", seed=3)
    assert len(s) == 1000 and all(i.kind == "fresh" for i in s)
    available = Counter(zip(data.test_texts, data.test_labels))  # the dataset itself has a few duplicate rows
    used = Counter((i.query, i.label) for i in s)
    assert all(used[k] <= available[k] for k in used)


def test_faq_stream_properties(data):
    s = build_stream(data.test_texts, data.test_labels, 3000, "faq", seed=3)
    kinds = [i.kind for i in s]
    rep = (kinds.count("repeat") + kinds.count("variant")) / len(s)
    assert 0.4 < rep < 0.6                      # ~50% re-asked
    truth = dict(zip(data.test_texts, data.test_labels))
    assert all(truth[i.query] == i.label for i in s if i.kind in ("fresh", "repeat"))
    variants = [i for i in s if i.kind == "variant"]
    assert variants and all(i.query not in truth for i in variants[:50])   # reworded, not verbatim


def test_stream_is_deterministic(data):
    a = build_stream(data.test_texts, data.test_labels, 300, "heavy", seed=9)
    b = build_stream(data.test_texts, data.test_labels, 300, "heavy", seed=9)
    c = build_stream(data.test_texts, data.test_labels, 300, "heavy", seed=10)
    assert a == b and a != c


def test_stream_validation(data):
    import pytest

    with pytest.raises(ValueError):
        build_stream(data.test_texts, data.test_labels, 10, "nope")
    with pytest.raises(ValueError):
        build_stream([], [], 10)
    assert set(SCENARIOS) == {"unique", "faq", "heavy"}


def test_perturb_always_changes_text():
    rng = random.Random(0)
    for text in ("How do I activate my card?", "pin", "My card has not arrived yet"):
        for _ in range(30):
            out = perturb(text, rng)
            assert out != text and out.strip()
