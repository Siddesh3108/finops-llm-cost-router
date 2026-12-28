import numpy as np
import pytest

from finops_router.tasks import INSTRUCTION, IntentTask


@pytest.fixture(scope="module")
def world(artifacts, data):
    emb = artifacts.embedder.encode(data.train_texts[:3000])
    return emb, list(data.train_labels[:3000])


def test_shortlist_has_k_unique_labels_and_good_recall(artifacts, data, world):
    emb, labels = world
    task = IntentTask(data.labels, emb, labels, k=10)
    cands = task.candidates(emb[5], exclude=5)
    assert len(cands) == len(set(cands)) == 10
    recall = task.recall(emb[:300], labels[:300], list(range(300)))      # leave-one-out
    assert recall > 0.9


def test_exclude_removes_the_query_itself():
    ref = np.eye(4, dtype=np.float32)
    labels = ["a", "b", "c", "d"]
    task = IntentTask(["a", "b", "c", "d", "e"], ref, labels, k=2)
    assert task.candidates(ref[0])[0] == "a"
    assert "a" not in task.candidates(ref[0], exclude=0)


def test_falls_back_to_all_labels():
    labels = ["a", "b", "c"]
    assert IntentTask(labels, None, None, k=2).candidates(np.ones(4)) == labels             # no reference set
    ref = np.eye(3, dtype=np.float32)
    assert IntentTask(labels, ref, labels, k=0).candidates(ref[0]) == labels                # shortlist disabled
    assert IntentTask(labels, ref, labels, k=5).candidates(ref[0]) == labels                # k >= number of labels


def test_messages_and_signature():
    ref = np.eye(3, dtype=np.float32)
    task = IntentTask(["a", "b", "c"], ref, ["a", "b", "c"], k=2)
    msgs = task.messages("my question", ref[1])
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(INSTRUCTION)
    assert "- b" in msgs[0]["content"] and msgs[1] == {"role": "user", "content": "my question"}
    assert task.signature == IntentTask(["a", "b", "c"], None, None, k=2).signature
    assert task.signature != IntentTask(["a", "b", "c"], None, None, k=3).signature
    assert task.namespace and task.flag == "classify"
