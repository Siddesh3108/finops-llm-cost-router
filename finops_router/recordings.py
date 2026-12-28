"""Recordings of real model outputs: what every tier actually answered, how long it took, what it cost.

``collect`` writes them (one JSON line per tier x question); training learns the router from them
and the benchmark replays them through the real gateway, so measured quality, tokens and latency
come from real API calls made once, not from a model of them.
"""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .cache import normalize_query
from .config import TierConfig
from .providers import ProviderError, ProviderResult, last_user_text

FILE_NAME = "recordings.jsonl"


@dataclass
class Record:
    split: str  # train | test
    qid: str  # e.g. "test:1234" (split and row index in the Banking77 CSV)
    query: str
    truth: str
    tier: str
    model: str
    psig: str  # prompt signature (see IntentTask.signature)
    ok: bool
    text: str = ""
    label: Optional[str] = None
    correct: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    confidence: Optional[float] = None
    error: Optional[str] = None
    ts: float = 0.0


@dataclass
class SampleItem:
    split: str
    qid: str
    query: str
    truth: str
    index: int  # row index within its split


def select_sample(texts: Sequence[str], labels: Sequence[str], split: str, n: int, seed: int = 42) -> List[SampleItem]:
    """Deterministic class-balanced sample (round-robin over intents), so small samples still cover many intents."""
    rng = random.Random(f"{seed}|{split}")
    by: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    classes = sorted(by)
    rng.shuffle(classes)
    for c in classes:
        rng.shuffle(by[c])
    ptr = {c: 0 for c in classes}
    chosen: List[int] = []
    target = min(int(n), len(texts))
    while len(chosen) < target:
        moved = False
        for c in classes:
            if ptr[c] < len(by[c]):
                chosen.append(by[c][ptr[c]])
                ptr[c] += 1
                moved = True
                if len(chosen) >= target:
                    break
        if not moved:
            break
    return [SampleItem(split, f"{split}:{i}", texts[i], labels[i], i) for i in chosen]


class RecordingStore:
    def __init__(self, directory: str):
        self.path = Path(directory) / FILE_NAME
        self._lock = threading.Lock()

    def append(self, rec: Record) -> None:
        line = json.dumps(asdict(rec), ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def load(self, tiers: Optional[Sequence[TierConfig]] = None, psig: Optional[str] = None) -> Dict[Tuple[str, str], Record]:
        """Latest record per (tier, qid). With ``tiers`` / ``psig`` only records that still match the
        current model and prompt format are kept, so editing config never mixes old and new answers."""
        out: Dict[Tuple[str, str], Record] = {}
        if not self.path.is_file():
            return out
        models = {t.name: t.model for t in tiers} if tiers else None
        fields = set(Record.__dataclass_fields__)
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    rec = Record(**{k: v for k, v in raw.items() if k in fields})
                except (ValueError, TypeError):
                    continue  # a half-written last line (interrupted run) is simply ignored
                if models is not None and models.get(rec.tier) != rec.model:
                    continue
                if psig is not None and rec.psig != psig:
                    continue
                out[(rec.tier, rec.qid)] = rec
        return out


def complete_qids(records: Dict[Tuple[str, str], Record], tiers: Sequence[TierConfig], split: str) -> List[str]:
    """Question ids of ``split`` that every tier answered successfully (the usable, aligned sample)."""
    per_tier = []
    for t in tiers:
        per_tier.append({q for (tn, q), r in records.items() if tn == t.name and r.ok and r.split == split})
    if not per_tier:
        return []
    common = set.intersection(*per_tier)
    return sorted(common, key=lambda q: int(q.split(":")[1]))


def replay_tables(records: Dict[Tuple[str, str], Record], tiers: Sequence[TierConfig],
                  split: str = "test") -> Tuple[Dict[str, Dict[str, Record]], List[Tuple[str, str]]]:
    """Per-tier lookup tables {normalised query -> Record} plus the aligned (query, truth) list.

    Duplicate question texts in the dataset keep only the first occurrence, so a query maps to one answer.
    """
    tables: Dict[str, Dict[str, Record]] = {t.name: {} for t in tiers}
    items: List[Tuple[str, str]] = []
    seen = set()
    for qid in complete_qids(records, tiers, split):
        first = records[(tiers[0].name, qid)]
        key = normalize_query(first.query)
        if key in seen:
            continue
        seen.add(key)
        items.append((first.query, first.truth))
        for t in tiers:
            tables[t.name][key] = records[(t.name, qid)]
    return tables, items


class RecordedProvider:
    """Serves recorded real answers through the provider interface (for replay benchmarks)."""

    simulated = False
    replayed = True

    def __init__(self, tier: TierConfig, table: Dict[str, Record], aliases: Optional[Dict[str, str]] = None):
        self.tier = tier
        self.table = table
        self.aliases = aliases or {}

    def complete(self, messages: List[Dict[str, Any]], **params: Any) -> ProviderResult:
        key = normalize_query(last_user_text(messages))
        key = self.aliases.get(key, key)
        rec = self.table.get(key)
        if rec is None:
            raise ProviderError(f"no recording for this query on tier '{self.tier.name}'")
        return ProviderResult(
            text=rec.text, prompt_tokens=rec.prompt_tokens, completion_tokens=rec.completion_tokens,
            latency_ms=rec.latency_ms, model=rec.model, confidence=rec.confidence, label=rec.label,
        )


def tier_stats(records: Dict[Tuple[str, str], Record], tiers: Sequence[TierConfig], split: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Real averages per tier (tokens, latency, accuracy) from successful records."""
    out: Dict[str, Dict[str, Any]] = {}
    for t in tiers:
        rows = [r for (tn, _), r in records.items() if tn == t.name and r.ok and (split is None or r.split == split)]
        n = len(rows)
        out[t.name] = {
            "n": n,
            "accuracy": sum(r.correct for r in rows) / n if n else None,
            "mean_prompt_tokens": sum(r.prompt_tokens for r in rows) / n if n else 0.0,
            "mean_completion_tokens": sum(r.completion_tokens for r in rows) / n if n else 0.0,
            "mean_latency_ms": sum(r.latency_ms for r in rows) / n if n else 0.0,
            "unparseable": sum(r.label is None for r in rows),
        }
    return out


def now() -> float:
    return time.time()
