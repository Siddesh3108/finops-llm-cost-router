"""The measurable workload: banking intent classification, framed as a prompt any LLM can answer.

A real support bot would not paste all 77 intents into every prompt. ``IntentTask`` retrieves the
``k`` most plausible intents for the query (nearest labelled training questions by embedding) and asks
the model to choose among them. That keeps prompts short (cheaper, faster on a CPU, friendlier to
free-tier token limits) and is how retrieval-assisted classifiers are normally built. The accuracy
reported by the benchmark therefore includes the shortlist's recall, which is printed by ``status``.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

INSTRUCTION = (
    "You are an intent classifier for a banking support bot. Choose the single best intent for the "
    "customer's message from the candidate list below. Reply with ONLY the intent label, exactly as "
    "written, and nothing else."
)


class IntentTask:
    namespace = "task:intent"  # one shared cache namespace: prompts differ per query, answers should not
    flag = "classify"  # passed to Gateway.handle(task=...)
    max_tokens = 32

    def __init__(self, labels: Sequence[str], ref_emb: Optional[np.ndarray] = None,
                 ref_labels: Optional[Sequence[str]] = None, k: int = 10):
        self.labels = list(labels)
        self.k = int(k)
        self.ref_emb = ref_emb
        self.ref_labels = np.asarray(ref_labels) if ref_labels is not None else None

    @property
    def signature(self) -> str:
        """Changes whenever the prompt format changes, so stale recordings are never reused."""
        return hashlib.sha1(f"{INSTRUCTION}|{self.k}|v1".encode("utf-8")).hexdigest()[:10]

    def candidates(self, emb: Optional[np.ndarray] = None, exclude: Optional[int] = None) -> List[str]:
        """The ``k`` most plausible intents for a query embedding (all labels when k == 0)."""
        if self.k <= 0 or self.k >= len(self.labels) or self.ref_emb is None or self.ref_labels is None or emb is None:
            return list(self.labels)
        sims = np.asarray(self.ref_emb @ np.asarray(emb, dtype=np.float32), dtype=np.float32)
        if exclude is not None:
            sims[int(exclude)] = -np.inf  # leave-one-out when the query itself is in the reference set
        picked: List[str] = []
        for j in np.argsort(-sims):
            lab = str(self.ref_labels[j])
            if lab not in picked:
                picked.append(lab)
                if len(picked) >= self.k:
                    break
        return picked

    def system_prompt(self, candidates: Sequence[str]) -> str:
        return INSTRUCTION + "\n\nCandidate intents:\n" + "\n".join(f"- {c}" for c in candidates)

    def messages(self, query: str, emb: Optional[np.ndarray] = None, exclude: Optional[int] = None) -> List[Dict[str, Any]]:
        return [
            {"role": "system", "content": self.system_prompt(self.candidates(emb, exclude))},
            {"role": "user", "content": query},
        ]

    def recall(self, embs: np.ndarray, truths: Sequence[str], excludes: Optional[Sequence[Optional[int]]] = None) -> float:
        """Share of queries whose true intent is on the shortlist."""
        if not len(truths):
            return 0.0
        hits = 0
        for i, truth in enumerate(truths):
            ex = excludes[i] if excludes is not None else None
            hits += int(truth in self.candidates(embs[i], ex))
        return hits / len(truths)
