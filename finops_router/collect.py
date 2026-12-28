"""Collect real model outputs on labelled Banking77 questions.

Every tier answers the same questions; each answer is recorded with its real token usage and measured
latency. The run is resumable (re-running skips what is already recorded), paced by each tier's ``rpm``
so free tiers are not hammered, and stops a tier cleanly when its daily quota runs out, so you can
simply run it again tomorrow.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .config import Settings, TierConfig
from .data import Banking77
from .providers import ProviderError, build_provider, parse_label
from .recordings import Record, RecordingStore, SampleItem, complete_qids, select_sample, tier_stats
from .tasks import IntentTask

log = logging.getLogger("finops.collect")


def prepare_items(settings: Settings, data: Banking77, task: IntentTask, embedder: Any,
                  n_train: int, n_test: int, seed: int) -> List[Tuple[SampleItem, List[Dict[str, Any]]]]:
    items = (select_sample(data.train_texts, data.train_labels, "train", n_train, seed)
             + select_sample(data.test_texts, data.test_labels, "test", n_test, seed))
    embs = embedder.encode([it.query for it in items])
    return [
        (it, task.messages(it.query, embs[i], exclude=(it.index if it.split == "train" else None)))
        for i, it in enumerate(items)
    ]


def collect(
    settings: Settings,
    data: Banking77,
    task: IntentTask,
    embedder: Any,
    *,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    seed: Optional[int] = None,
    store: Optional[RecordingStore] = None,
    transports: Optional[Dict[str, httpx.BaseTransport]] = None,
    progress: Optional[Callable[[str], None]] = None,
    stop: Optional[threading.Event] = None,
    max_consecutive_errors: int = 8,
    retry_errors: bool = True,
) -> Dict[str, Any]:
    say = progress or (lambda msg: None)
    n_train = n_train or settings.train_sample
    n_test = n_test or settings.test_sample
    seed = settings.seed if seed is None else seed
    store = store or RecordingStore(settings.recordings_dir)
    stop = stop or threading.Event()
    tiers = settings.tiers

    prepared = prepare_items(settings, data, task, embedder, n_train, n_test, seed)
    done = store.load(tiers, task.signature)
    # more retries than serving uses: here a patient run is better than a failed one
    providers = {t.name: build_provider(t, (transports or {}).get(t.name), max_retries=max(t.max_retries, 4), burst=1.0)
                 for t in tiers}

    lock = threading.Lock()
    stats: Dict[str, Dict[str, Any]] = {
        t.name: {"requested": 0, "ok": 0, "errors": 0, "exhausted": False, "aborted": None,
                 "interrupted": False, "message": "", "correct": 0, "latency_ms": 0.0}
        for t in tiers
    }
    started = time.time()
    last_print = {t.name: 0.0 for t in tiers}

    def need(tier: TierConfig, it: SampleItem) -> bool:
        rec = done.get((tier.name, it.qid))
        return rec is None or (retry_errors and not rec.ok)

    def report(tier: TierConfig, force: bool = False) -> None:
        st = stats[tier.name]
        now = time.time()
        with lock:
            if not force and now - last_print[tier.name] < 5.0:
                return
            last_print[tier.name] = now
            finished = st["ok"] + st["errors"]
            rate = finished / max(now - started, 1e-6)
            eta = (st["requested"] - finished) / rate if rate > 0 else 0.0
            acc = f", accuracy so far {st['correct'] / st['ok']:.0%}" if st["ok"] else ""
            say(f"  [{tier.name:9s}] {finished}/{st['requested']} done, {st['errors']} errors{acc}, "
                f"about {eta / 60:.0f} min left")

    def run_tier(tier: TierConfig) -> None:
        prov = providers[tier.name]
        st = stats[tier.name]
        pending = [(it, msgs) for it, msgs in prepared if need(tier, it)]
        st["requested"] = len(pending)
        consecutive = 0
        for it, msgs in pending:
            if stop.is_set():
                st["interrupted"] = True
                break
            rec = Record(split=it.split, qid=it.qid, query=it.query, truth=it.truth, tier=tier.name,
                         model=tier.model, psig=task.signature, ok=False, ts=time.time())
            try:
                res = prov.complete(msgs, temperature=0, max_tokens=task.max_tokens)
            except ProviderError as exc:
                if exc.quota:
                    st["exhausted"] = True
                    st["message"] = str(exc)[:240]
                    break
                rec.error = str(exc)[:300]
                store.append(rec)
                with lock:
                    st["errors"] += 1
                consecutive += 1
                if exc.status in (401, 403, 404):
                    st["aborted"] = f"HTTP {exc.status}: check the API key and the model name ({str(exc)[:140]})"
                    break
                if consecutive >= max_consecutive_errors:
                    st["aborted"] = f"{consecutive} errors in a row (last: {str(exc)[:140]})"
                    break
                continue
            except Exception as exc:  # a bug in an adapter must not lose the whole run
                log.exception("unexpected error from tier %s", tier.name)
                rec.error = f"{type(exc).__name__}: {exc}"[:300]
                store.append(rec)
                with lock:
                    st["errors"] += 1
                consecutive += 1
                if consecutive >= max_consecutive_errors:
                    st["aborted"] = f"{consecutive} errors in a row (last: {exc})"
                    break
                continue
            consecutive = 0
            label = res.label or parse_label(res.text, task.labels)
            rec.ok, rec.text, rec.label = True, res.text, label
            rec.correct = bool(label is not None and label == it.truth)
            rec.prompt_tokens, rec.completion_tokens = res.prompt_tokens, res.completion_tokens
            rec.latency_ms, rec.confidence = res.latency_ms, res.confidence
            store.append(rec)
            with lock:
                st["ok"] += 1
                st["correct"] += int(rec.correct)
                st["latency_ms"] += res.latency_ms
            report(tier)

    say(f"Collecting {len(prepared)} questions x {len(tiers)} tiers "
        f"({n_train} train, {n_test} test; each tier paced by its own rpm). Safe to interrupt and re-run.")
    pool = ThreadPoolExecutor(max_workers=len(tiers))
    futures = [pool.submit(run_tier, t) for t in tiers]
    try:
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        stop.set()
        say("Interrupted: finishing in-flight requests (progress is saved)...")
        for f in futures:
            f.result()
    finally:
        pool.shutdown(wait=True)
    for t in tiers:
        report(t, force=True)

    final = store.load(tiers, task.signature)
    summary: Dict[str, Any] = {
        "tiers": {
            name: {**st, "mean_latency_ms": st["latency_ms"] / st["ok"] if st["ok"] else None}
            for name, st in stats.items()
        },
        "complete_train": len(complete_qids(final, tiers, "train")),
        "complete_test": len(complete_qids(final, tiers, "test")),
        "requested_train": n_train, "requested_test": n_test,
        "tier_stats": tier_stats(final, tiers),
        "elapsed_s": time.time() - started,
        "recordings_file": str(store.path),
    }
    return summary
