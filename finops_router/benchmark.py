"""Reproducible benchmark on Banking77.

Six strategies replay the *same* request stream (built from the held-out test split):

    all_frontier        baseline: every request goes to the top tier, no cache
    cache_only          semantic cache in front of the top tier
    router_only         learned router across tiers (query-only features), no cache
    cascade_only        start at the cheapest tier, escalate on low confidence, no cache
    gateway_no_cascade  cache + learned router (works with any provider: no confidence needed)
    gateway             cache + learned router + confidence escalation (the full gateway)

Reported per strategy: cost per 1M requests (at the configured shadow prices), cache hit rate and
precision, latency percentiles, intent accuracy and retention vs the baseline (with a paired
bootstrap CI). The run also verifies its own accounting (see ``invariants``).

Latency = measured gateway overhead (real) + modelled tier latency (simulated unless live).
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cache import normalize_query
from .config import Settings
from .data import SCENARIOS, Banking77, StreamItem, build_stream, load_banking77
from .factory import build_gateway
from .gateway import Gateway
from .recordings import RecordedProvider, RecordingStore, replay_tables, tier_stats
from .router import build_router_features, evaluate_policy
from .tasks import IntentTask
from .training import Artifacts, load_or_train

log = logging.getLogger("finops.bench")

SYSTEM_PROMPT = "You are a helpful banking support assistant."

STRATEGIES: Dict[str, Dict[str, Any]] = {
    "all_frontier": {"router_mode": "frontier", "cache": False, "cascade": "off",
                     "desc": "Baseline: every request to the top tier"},
    "cache_only": {"router_mode": "frontier", "cache": True, "cascade": "off",
                   "desc": "Semantic cache + top tier"},
    "router_only": {"router_mode": "learned", "cache": False, "cascade": "off",
                    "desc": "Learned router, no cache"},
    "cascade_only": {"router_mode": "cheapest", "cache": False, "cascade": "confidence",
                     "desc": "Cheapest tier first, escalate on low confidence, no cache"},
    "gateway_no_cascade": {"router_mode": "learned", "cache": True, "cascade": "off",
                           "desc": "Cache + learned router"},
    "gateway": {"router_mode": "learned", "cache": True, "cascade": "confidence",
                "desc": "Cache + learned router + confidence escalation"},
}
BASELINE = "all_frontier"


# ---------------------------------------------------------------------------
# running a stream
# ---------------------------------------------------------------------------

def make_strategy_gateway(settings: Settings, art: Artifacts, spec: Dict[str, Any],
                          providers: Optional[Dict[str, Any]] = None) -> Gateway:
    s = dataclasses.replace(settings, cache_path=":memory:", sim_realtime=False)
    gw = build_gateway(s, art, cache_path=":memory:", oos_conf=0.0, providers=providers)
    rt = gw.runtime
    router_mode = spec["router_mode"]
    rt.router_mode = router_mode if router_mode in gw.routers else "heuristic"
    rt.cache_enabled = bool(spec["cache"])
    mode = spec["cascade"]
    if mode is True:  # backwards compatibility with boolean specs
        mode = "confidence"
    elif mode is False:
        mode = "off"
    if mode == "auto":
        mode = (art.meta.get("policy") or {}).get("cascade", "off")
    if mode == "agreement" and len(gw.tiers) < 3:
        mode = "off"
    rt.cascade_mode = mode
    esc = art.meta.get("escalation_confidence", {})
    if mode == "confidence":
        rt.escalate_below = {t.name: float(esc.get(t.profile, 0.0)) for t in gw.tiers[:-1]}
    else:
        rt.escalate_below = {t.name: 0.0 for t in gw.tiers}
    return gw


def run_stream(gw: Gateway, stream: Sequence[StreamItem],
               messages_for: Optional[Callable[[str], List[Dict[str, Any]]]] = None, throttle_s: float = 0.0,
               handle_kwargs: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    price = {t.name: (t.price_in, t.price_out) for t in gw.tiers}
    extra = dict(handle_kwargs or {})
    for item in stream:
        msgs = messages_for(item.query) if messages_for else [
            {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item.query}]
        res = gw.handle(msgs, truth=item.label, **extra)
        recomputed = sum(
            (c.prompt_tokens * price[c.tier][0] + c.completion_tokens * price[c.tier][1]) / 1e6
            for c in res.calls if c.tier in price
        )
        rows.append({
            "kind": item.kind, "query": item.query, "served_by": res.served_by, "cache": res.cache_status,
            "cost": res.cost_usd, "cost_recomputed": recomputed, "baseline": res.baseline_cost_usd,
            "latency": res.latency_ms, "overhead": res.overhead_ms, "correct": bool(res.correct),
            "escalations": res.escalations, "failovers": res.failovers, "label": res.label,
            "guard": res.router_guard, "n_calls": len(res.calls),
        })
        if throttle_s and res.calls:
            time.sleep(throttle_s)
    return rows


def _pct(values: Sequence[float]) -> Dict[str, float]:
    if not len(values):
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    a = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(a.mean())}


def summarize(rows: List[Dict[str, Any]], tier_names: Sequence[str]) -> Dict[str, Any]:
    n = len(rows)
    hits = [r for r in rows if r["cache"].startswith("HIT")]
    cost = float(sum(r["cost"] for r in rows))
    served: Dict[str, int] = {}
    for r in rows:
        served[r["served_by"]] = served.get(r["served_by"], 0) + 1
    by_kind: Dict[str, Dict[str, float]] = {}
    for kind in ("fresh", "repeat", "variant"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            by_kind[kind] = {
                "n": len(sub),
                "hit_rate": sum(r["cache"].startswith("HIT") for r in sub) / len(sub),
                "accuracy": sum(r["correct"] for r in sub) / len(sub),
            }
    return {
        "requests": n,
        "cost_usd": cost,
        "cost_per_million_usd": cost / n * 1e6 if n else 0.0,
        "hit_rate": len(hits) / n if n else 0.0,
        "exact_hit_rate": sum(r["cache"] == "HIT-EXACT" for r in rows) / n if n else 0.0,
        "semantic_hit_rate": sum(r["cache"] == "HIT-SEMANTIC" for r in rows) / n if n else 0.0,
        "hit_precision": (sum(r["correct"] for r in hits) / len(hits)) if hits else None,
        "accuracy": sum(r["correct"] for r in rows) / n if n else 0.0,
        "latency_ms": _pct([r["latency"] for r in rows]),
        "overhead_ms": _pct([r["overhead"] for r in rows]),
        "served_by": {k: served.get(k, 0) / n for k in list(served) + [t for t in tier_names if t not in served]},
        "escalation_rate": sum(r["escalations"] > 0 for r in rows) / n if n else 0.0,
        "guard_rate": sum(r["guard"] is not None for r in rows) / n if n else 0.0,
        "by_kind": by_kind,
    }


def bootstrap_diff(a: np.ndarray, b: np.ndarray, iters: int = 1000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% CI of (accuracy_a - accuracy_b), resampling requests jointly (paired)."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    means = np.empty(iters)
    for k in range(0, iters, 100):
        take = min(100, iters - k)
        idx = rng.integers(0, n, size=(take, n))
        means[k:k + take] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# sweeps (thresholds vs outcomes)
# ---------------------------------------------------------------------------

def cache_sweep(embedder: Any, stream: Sequence[StreamItem], chunk: int = 512) -> List[Dict[str, float]]:
    """For each similarity threshold: hit rate and same-intent precision when each request is
    matched against every earlier request (ideal-answer cache; isolates the embedder + threshold)."""
    emb = embedder.encode([s.query for s in stream])
    labels = np.asarray([s.label for s in stream])
    n = len(stream)
    best = np.full(n, -1.0, dtype=np.float32)
    best_idx = np.zeros(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = emb[s:e] @ emb[:e].T
        rows = np.arange(e - s)
        cols = np.arange(e)[None, :]
        blk[cols >= (s + rows)[:, None]] = -np.inf  # only strictly earlier requests
        j = blk.argmax(axis=1)
        best[s:e] = blk[rows, j]
        best_idx[s:e] = j
    valid = np.isfinite(best) & (best > -1.0)
    match = labels[best_idx] == labels
    out = []
    for th in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99):
        m = valid & (best >= th)
        out.append({"threshold": th, "hit_rate": float(m.mean()),
                    "precision": float(match[m].mean()) if m.any() else 1.0})
    return out


def router_sweep(art: Artifacts, settings: Settings, data: Banking77) -> List[Dict[str, float]]:
    """Accuracy vs cost on the held-out test split for a shared threshold on every cheap tier
    (pure learned policy, no cache, no guards): the router's quality/cost frontier."""
    tiers = settings.tiers
    texts = data.test_texts
    y = np.asarray(data.test_labels)
    emb = art.embedder.encode(texts)
    x = build_router_features(texts, emb, art.router.pca)
    p = {t.profile: art.router.models[t.profile].predict_proba(x)[:, 1] for t in tiers[:-1]
         if t.profile in art.router.models}
    correct = {t.profile: art.standins[t.profile].predict_batch(texts)[0] == y for t in tiers}
    unit = art.router.unit_costs
    base_cost = unit[tiers[-1].name]
    acc_final = float(correct[tiers[-1].profile].mean())
    out = []
    for tau in (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01):
        acc, cost, shares = evaluate_policy(p, correct, tiers, unit, {t.profile: tau for t in tiers[:-1]})
        out.append({"tau": tau, "accuracy": acc, "retention": acc / acc_final if acc_final else 0.0,
                    "relative_cost": cost / base_cost if base_cost else 1.0, "shares": shares})
    return out


# ---------------------------------------------------------------------------
# full run
# ---------------------------------------------------------------------------

def _engine(settings: Settings, art: Artifacts, stream: Sequence[StreamItem], names: Sequence[str],
            specs: Dict[str, Dict[str, Any]], *, providers_factory: Optional[Callable[[], Dict[str, Any]]] = None,
            messages_for: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
            handle_kwargs: Optional[Dict[str, Any]] = None, quality_gate: float = 0.95, seed: int = 42):
    """Replay one request stream through every strategy; returns (results, comparison, invariants)."""
    tier_names = [t.name for t in settings.tiers]
    results: Dict[str, Dict[str, Any]] = {}
    rows_by: Dict[str, List[Dict[str, Any]]] = {}
    gateways: Dict[str, Gateway] = {}
    for name in names:
        t0 = time.time()
        gw = make_strategy_gateway(settings, art, specs[name], providers=providers_factory() if providers_factory else None)
        rows = run_stream(gw, stream, messages_for, handle_kwargs=handle_kwargs)
        rows_by[name] = rows
        gateways[name] = gw
        results[name] = summarize(rows, tier_names)
        results[name]["desc"] = specs[name]["desc"]
        results[name]["wall_s"] = round(time.time() - t0, 2)
        log.info("%-20s %5d requests in %.1fs", name, len(stream), time.time() - t0)

    base = results[BASELINE]
    base_correct = np.asarray([r["correct"] for r in rows_by[BASELINE]])
    comparison: Dict[str, Dict[str, Any]] = {}
    for name in names:
        r = results[name]
        correct = np.asarray([x["correct"] for x in rows_by[name]])
        diff, lo, hi = bootstrap_diff(correct, base_correct, seed=seed)
        comparison[name] = {
            "cost_per_million_usd": r["cost_per_million_usd"],
            "savings_pct": 100.0 * (1.0 - r["cost_usd"] / base["cost_usd"]) if base["cost_usd"] > 0 else 0.0,
            "hit_rate": r["hit_rate"],
            "p50_ms": r["latency_ms"]["p50"],
            "p95_ms": r["latency_ms"]["p95"],
            "mean_ms": r["latency_ms"]["mean"],
            "p95_drop_ms": base["latency_ms"]["p95"] - r["latency_ms"]["p95"],
            "p95_drop_pct": 100.0 * (1.0 - r["latency_ms"]["p95"] / base["latency_ms"]["p95"])
            if base["latency_ms"]["p95"] > 0 else 0.0,
            "accuracy": r["accuracy"],
            "retention": r["accuracy"] / base["accuracy"] if base["accuracy"] > 0 else 0.0,
            "accuracy_diff_pp": 100.0 * diff,
            "accuracy_diff_ci95_pp": [100.0 * lo, 100.0 * hi],
        }

    def rerun(head: List[StreamItem]) -> List[Dict[str, Any]]:
        gw = make_strategy_gateway(settings, art, specs["gateway"],
                                   providers=providers_factory() if providers_factory else None)
        try:
            return run_stream(gw, head, messages_for, handle_kwargs=handle_kwargs)
        finally:
            gw.close()

    invariants = check_invariants(settings, stream, rows_by, gateways, results, comparison, art, quality_gate, rerun)
    for gw in gateways.values():
        gw.close()
    return results, comparison, invariants


def run_benchmark(
    settings: Settings,
    scenario: str = "faq",
    n: Optional[int] = None,
    seed: int = 42,
    art: Optional[Artifacts] = None,
    data: Optional[Banking77] = None,
    strategies: Optional[Sequence[str]] = None,
    quality_gate: float = 0.95,
) -> Dict[str, Any]:
    """Demo benchmark: replays Banking77 traffic through the *simulated* stand-in tiers."""
    data = data or load_banking77(settings.data_dir)
    art = art or load_or_train(settings, data)
    if n is None:
        n = len(data.test_texts) if scenario == "unique" else 2 * len(data.test_texts)
    names = list(strategies) if strategies else list(STRATEGIES)
    if BASELINE not in names:
        names.insert(0, BASELINE)
    stream = build_stream(data.test_texts, data.test_labels, n, scenario, seed)
    results, comparison, invariants = _engine(settings, art, stream, names, STRATEGIES, quality_gate=quality_gate,
                                              seed=seed)
    return {
        "meta": {
            "mode": "demo", "scenario": scenario, "scenario_params": SCENARIOS.get(scenario, {}), "requests": n,
            "seed": seed,
            "dataset": "Banking77 (test split used for traffic; train split used for all training)",
            "tiers": [{"name": t.name, "profile": t.profile, "price_in_per_mtok": t.price_in,
                       "price_out_per_mtok": t.price_out} for t in settings.tiers],
            "stand_in_accuracy_test": art.meta.get("standin_test_accuracy"),
            "embedder": art.meta.get("embedder"),
            "cache_threshold": art.cache_threshold,
            "router": art.meta.get("router"),
            "gbm_backend": (art.meta.get("router") or {}).get("backend"),
            "note": "DEMO: tier models are simulated stand-ins; costs use the configured shadow prices; "
                    "latency = measured gateway overhead + modelled tier latency.",
        },
        "strategies": results,
        "comparison": comparison,
        "cache_sweep": cache_sweep(art.embedder, stream),
        "router_sweep": router_sweep(art, settings, data),
        "invariants": invariants,
    }


def live_strategies(settings: Settings, art: Artifacts) -> Dict[str, Dict[str, Any]]:
    """Strategies for real models. ``gateway`` is the verification policy the calibration selected on real data."""
    policy = (art.meta.get("policy") or {}).get("cascade", "off")
    has_router = art.router is not None
    router_mode = "learned" if has_router else "heuristic"
    specs: Dict[str, Dict[str, Any]] = {
        "all_frontier": dict(STRATEGIES["all_frontier"]),
        "cache_only": dict(STRATEGIES["cache_only"]),
    }
    if has_router:
        specs["router_only"] = {"router_mode": router_mode, "cache": False, "cascade": "off",
                                "desc": "Learned router, no cache"}
    specs["gateway"] = {"router_mode": router_mode, "cache": True, "cascade": policy,
                        "desc": f"Cache + router + {policy} cascade (policy chosen on real data)"}
    if policy != "off":
        specs["gateway_no_cascade"] = {"router_mode": router_mode, "cache": True, "cascade": "off",
                                       "desc": "Cache + router, no verification cascade"}
    if len(settings.tiers) >= 3 and policy != "agreement":
        specs["gateway_agreement"] = {"router_mode": router_mode, "cache": True, "cascade": "agreement",
                                      "desc": "Cache + agreement cascade (alternative)"}
    if art.meta.get("escalation_confidence") and policy != "confidence":
        specs["gateway_confidence"] = {"router_mode": router_mode, "cache": True, "cascade": "confidence",
                                       "desc": "Cache + router + confidence cascade (alternative)"}
    return specs


def router_sweep_live(art: Artifacts, settings: Settings, items: Sequence[Tuple[str, str]],
                      tables: Dict[str, Dict[str, Any]]) -> List[Dict[str, float]]:
    """Router quality/cost frontier on the recorded real test answers (shared threshold, no cache, no guards)."""
    tiers = settings.tiers
    if art.router is None:
        return []
    texts = [q for q, _ in items]
    emb = art.embedder.encode(texts)
    x = build_router_features(texts, emb, art.router.pca)
    p = {t.profile: art.router.models[t.profile].predict_proba(x)[:, 1] for t in tiers[:-1]
         if t.profile in art.router.models}
    correct = {t.profile: np.array([tables[t.name][normalize_query(q)].correct for q in texts], dtype=bool)
               for t in tiers}
    unit = art.router.unit_costs
    base_cost = unit[tiers[-1].name]
    acc_final = float(correct[tiers[-1].profile].mean())
    out = []
    for tau in (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01):
        acc, cost, shares = evaluate_policy(p, correct, tiers, unit, {t.profile: tau for t in tiers[:-1]})
        out.append({"tau": tau, "accuracy": acc, "retention": acc / acc_final if acc_final else 0.0,
                    "relative_cost": cost / base_cost if base_cost else 1.0, "shares": shares})
    return out


def run_replay_benchmark(
    settings: Settings,
    scenario: str = "faq",
    n: Optional[int] = None,
    seed: int = 42,
    art: Optional[Artifacts] = None,
    data: Optional[Banking77] = None,
    quality_gate: float = 0.95,
) -> Dict[str, Any]:
    """Benchmark on REAL model behaviour: replays the answers, token counts and latencies recorded by
    ``collect`` through the actual gateway (cache, router, cascade, accounting). No API calls are made."""
    data = data or load_banking77(settings.data_dir)
    art = art or load_or_train(settings, data)
    task = IntentTask(art.labels, art.train_emb, art.train_labels, settings.shortlist_k)
    records = RecordingStore(settings.recordings_dir).load(settings.tiers, task.signature)
    tables, items = replay_tables(records, settings.tiers, "test")
    if len(items) < 20:
        raise ValueError(
            f"only {len(items)} test questions have been answered by every tier (need 20+). "
            "Run `python -m finops_router collect`, then `python -m finops_router train`.")
    if n is None:
        # enough requests that the nominal share of brand-new questions (1 - p_repeat) uses every recorded question once
        p_repeat = SCENARIOS.get(scenario, {}).get("p_repeat", 0.0)
        n = min(20000, int(round(len(items) / max(1.0 - p_repeat, 0.2))))
    stream = build_stream([q for q, _ in items], [t for _, t in items], n, scenario, seed)
    aliases = {normalize_query(it.query): normalize_query(it.base) for it in stream if it.base and it.base != it.query}

    def providers_factory() -> Dict[str, Any]:
        return {t.name: RecordedProvider(t, tables[t.name], aliases) for t in settings.tiers}

    def messages_for(q: str) -> List[Dict[str, Any]]:
        return task.messages(q, art.embedder.encode_one(q))

    specs = live_strategies(settings, art)
    results, comparison, invariants = _engine(
        settings, art, stream, list(specs), specs, providers_factory=providers_factory, messages_for=messages_for,
        handle_kwargs={"namespace": task.namespace, "task": task.flag}, quality_gate=quality_gate, seed=seed)

    sample_stats: Dict[str, Dict[str, Any]] = {}
    stamps: List[float] = []
    for t in settings.tiers:
        rows = [tables[t.name][normalize_query(q)] for q, _ in items]
        stamps += [r.ts for r in rows if r.ts]
        sample_stats[t.name] = {
            "model": t.model, "provider": t.provider, "n": len(rows),
            "accuracy": sum(r.correct for r in rows) / len(rows),
            "mean_prompt_tokens": sum(r.prompt_tokens for r in rows) / len(rows),
            "mean_completion_tokens": sum(r.completion_tokens for r in rows) / len(rows),
            "mean_latency_ms": sum(r.latency_ms for r in rows) / len(rows),
        }
    fmt = lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    return {
        "meta": {
            "mode": "replay", "scenario": scenario, "scenario_params": SCENARIOS.get(scenario, {}), "requests": n,
            "seed": seed, "dataset": "Banking77 (recorded test questions; the train split trained the router)",
            "tiers": [{"name": t.name, "profile": t.profile, "model": t.model, "provider": t.provider,
                       "price_in_per_mtok": t.price_in, "price_out_per_mtok": t.price_out} for t in settings.tiers],
            "recorded_questions": len(items),
            "tier_sample": sample_stats,
            "recorded_between": [fmt(min(stamps)), fmt(max(stamps))] if stamps else None,
            "policy": art.meta.get("policy"),
            "embedder": art.meta.get("embedder"),
            "cache_threshold": art.cache_threshold,
            "router": art.meta.get("router"),
            "gbm_backend": (art.meta.get("router") or {}).get("backend"),
            "shortlist_k": settings.shortlist_k, "shortlist_recall": art.meta.get("shortlist_recall"),
            "note": "REAL MODEL DATA: answers, token counts and latencies were recorded from real API calls; "
                    "costs use the configured shadow prices; traffic repetition is modelled.",
        },
        "strategies": results,
        "comparison": comparison,
        "cache_sweep": cache_sweep(art.embedder, stream),
        "router_sweep": router_sweep_live(art, settings, items, tables),
        "invariants": invariants,
    }


def check_invariants(settings: Settings, stream: Sequence[StreamItem], rows_by: Dict[str, List[Dict[str, Any]]],
                     gateways: Dict[str, Gateway], results: Dict[str, Dict[str, Any]],
                     comparison: Dict[str, Dict[str, Any]], art: Artifacts, quality_gate: float,
                     rerun: Optional[Callable[[List[StreamItem]], List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Self-checks that make the numbers trustworthy. Every entry is True/False."""
    checks: Dict[str, Any] = {}
    n = len(stream)
    frontier = settings.tiers[-1].name

    checks["all_requests_answered"] = all(len(rows) == n for rows in rows_by.values())
    checks["cost_matches_metrics_collector"] = all(
        abs(sum(r["cost"] for r in rows) - gateways[name].metrics.snapshot()["cost"]["actual_usd"]) < 1e-9
        for name, rows in rows_by.items())
    checks["cost_matches_independent_recomputation"] = all(
        abs(sum(r["cost"] for r in rows) - sum(r["cost_recomputed"] for r in rows)) < 1e-9
        for rows in rows_by.values())
    base_rows = rows_by[BASELINE]
    checks["baseline_never_uses_cache_or_cheaper_tiers"] = all(
        r["served_by"] == frontier and not r["cache"].startswith("HIT") for r in base_rows)
    checks["baseline_cost_equals_baseline_estimate"] = abs(
        sum(r["cost"] for r in base_rows) - sum(r["baseline"] for r in base_rows)) < 1e-9

    if "gateway" in rows_by:
        seen = set()
        stored = set()
        must_hit = must_exact = got_hit = got_exact = 0
        for item, row in zip(stream, rows_by["gateway"]):
            key = normalize_query(item.query)
            if item.kind == "repeat" and key in seen:
                must_hit += 1
                got_hit += int(row["cache"].startswith("HIT"))
                if key in stored:
                    must_exact += 1
                    got_exact += int(row["cache"] == "HIT-EXACT")
            seen.add(key)
            if row["cache"] == "MISS":  # answered upstream and stored
                stored.add(key)
        checks["repeats_always_hit_cache"] = (got_hit == must_hit)
        checks["repeats_of_stored_queries_hit_exact"] = (got_exact == must_exact)
        checks["repeats_checked"] = must_hit
        checks["gateway_not_more_expensive_than_baseline"] = (
            results["gateway"]["cost_usd"] <= results[BASELINE]["cost_usd"] + 1e-12)
        checks["quality_gate_retention_ge"] = quality_gate
        checks["quality_gate_passed"] = comparison["gateway"]["retention"] >= quality_gate

        # determinism: a fresh gateway must reproduce routing and answers exactly
        if rerun is not None:
            head = list(stream[:300])
            again = rerun(head)
            orig = rows_by["gateway"][:300]
            checks["deterministic_replay"] = all(
                a["served_by"] == b["served_by"] and a["label"] == b["label"] and a["cache"] == b["cache"]
                for a, b in zip(again, orig))
    # all_passed covers accounting integrity only. The quality gate reports a measured *result* (how much accuracy the
    # gateway keeps); missing it is information about your models and sample, not a bug in the numbers.
    checks["all_passed"] = all(v for k, v in checks.items() if isinstance(v, bool) and k != "quality_gate_passed")
    return checks


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _money(x: float) -> str:
    return f"${x:,.2f}"


def render_markdown(result: Dict[str, Any]) -> str:
    m = result["meta"]
    cmp_ = result["comparison"]
    res = result["strategies"]
    lines: List[str] = []
    lines.append(f"## Scenario `{m['scenario']}`: {m['requests']:,} requests (seed {m['seed']})")
    lines.append("")
    sp = m.get("scenario_params") or {}
    if sp:
        lines.append(f"Traffic model: repeat probability {sp['p_repeat']:.0%}, of which reworded "
                     f"{sp['p_variant']:.0%}; intent popularity Zipf s={sp['zipf_s']}.")
        lines.append("")
    lines.append("| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, c in cmp_.items():
        lo, hi = c["accuracy_diff_ci95_pp"]
        ci = "baseline" if name == BASELINE else f"{c['retention']:.1%} ({lo:+.1f} to {hi:+.1f})"
        drop = "-" if name == BASELINE else f"{c['p95_drop_ms']:+,.0f} ms ({c['p95_drop_pct']:.0f}%)"
        sav = "-" if name == BASELINE else f"{c['savings_pct']:.1f}%"
        lines.append(f"| {name} | {_money(c['cost_per_million_usd'])} | {sav} | {c['hit_rate']:.1%} | "
                     f"{c['mean_ms']:,.0f} | {c['p50_ms']:,.0f} | {c['p95_ms']:,.0f} | {drop} | {c['accuracy']:.1%} | {ci} |")
    lines.append("")
    g = res.get("gateway")
    if g:
        lines.append("Gateway detail:")
        lines.append("")
        mix = ", ".join(f"{k} {v:.1%}" for k, v in g["served_by"].items())
        lines.append(f"- Served by: {mix}")
        hp = g["hit_precision"]
        lines.append(f"- Cache hits {g['hit_rate']:.1%} (exact {g['exact_hit_rate']:.1%}, semantic "
                     f"{g['semantic_hit_rate']:.1%}); accuracy of answers served from cache: "
                     f"{'n/a' if hp is None else f'{hp:.1%}'}")
        for kind, d in g["by_kind"].items():
            lines.append(f"- `{kind}` requests ({d['n']:,}): hit rate {d['hit_rate']:.1%}, accuracy {d['accuracy']:.1%}")
        lines.append(f"- Gateway overhead per request (measured): p50 {g['overhead_ms']['p50']:.2f} ms, "
                     f"p95 {g['overhead_ms']['p95']:.2f} ms; safety-guard escalations: {g['guard_rate']:.1%}")
        lines.append("")
    inv = result["invariants"]
    status = "PASS" if inv.get("all_passed") else "FAIL"
    lines.append(f"Self-checks: **{status}** (" + ", ".join(
        f"{k}={'ok' if v else 'FAILED'}" for k, v in inv.items()
        if isinstance(v, bool) and k not in ("all_passed", "quality_gate_passed")) + ")")
    if "quality_gate_passed" in inv:
        ret = cmp_.get("gateway", {}).get("retention", 0.0)
        gate = inv.get("quality_gate_retention_ge", 0.95)
        verdict = "met" if inv["quality_gate_passed"] else (
            "NOT met. This is a measured result, not an error: collect more questions, lower FINOPS_TARGET_RETENTION "
            "expectations, or use a stronger cheap tier")
        lines.append("")
        lines.append(f"Quality gate (gateway keeps at least {gate:.0%} of baseline accuracy): {ret:.1%}, {verdict}.")
    lines.append("")
    return "\n".join(lines)


def _intro(first: Dict[str, Any]) -> List[str]:
    if first.get("mode") == "replay":
        lines = [
            "# Benchmark report (real model data)",
            "",
            "Every answer, token count and latency below was recorded from **real API calls** "
            f"({first.get('recorded_between') and ' to '.join(first['recorded_between']) or 'dates unknown'}) "
            "and is replayed through the actual gateway code (cache, router, cascade, accounting); no API call "
            "is made during the benchmark. Models, thresholds and the router were fit on the Banking77 train "
            f"split; the {first.get('recorded_questions')} recorded test questions are the held-out traffic.",
            "",
            "| Tier | Model | Accuracy | Prompt tokens | Completion tokens | Mean latency | Shadow price in/out per 1M |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        prices = {t["name"]: t for t in first["tiers"]}
        for name, st in (first.get("tier_sample") or {}).items():
            pr = prices[name]
            lines.append(f"| {name} | `{st['model']}` | {st['accuracy']:.1%} | {st['mean_prompt_tokens']:.0f} | "
                         f"{st['mean_completion_tokens']:.1f} | {st['mean_latency_ms']:,.0f} ms | "
                         f"${pr['price_in_per_mtok']}/${pr['price_out_per_mtok']} |")
        pol = first.get("policy") or {}
        cands = pol.get("candidates") or {}
        lines += [
            "",
            f"Verification policy chosen on the training recordings: **{pol.get('cascade', 'off')}** "
            + ("(" + ", ".join(f"{k}: {v['expected_accuracy']:.1%} accuracy at {v['expected_relative_cost']:.0%} of "
                               f"all-frontier cost" for k, v in cands.items()) + ")" if cands else "") + ".",
            f"Prompts show the {first.get('shortlist_k')} most plausible intents (shortlist recall "
            f"{(first.get('shortlist_recall') or 0):.1%} on training questions); accuracy includes that recall.",
            f"Embedder: `{first.get('embedder')}`; router backend: `{first.get('gbm_backend')}`; cache similarity "
            f"threshold {first.get('cache_threshold'):.2f}.",
            "",
            "Prices are shadow prices (what the same tokens would cost on a paid plan). Request repetition is a "
            "modelled assumption (see each scenario); cost, quality and latency per answer are measured.",
            "",
        ]
        return lines
    tiers = ", ".join(f"{t['name']} (${t['price_in_per_mtok']}/${t['price_out_per_mtok']} per 1M tokens in/out)"
                      for t in first["tiers"])
    acc = first.get("stand_in_accuracy_test") or {}
    return [
        "# Benchmark report (DEMO: simulated models)",
        "",
        "Dataset: Banking77 (77 banking intents). Traffic comes from the held-out test split; every model, "
        "threshold and calibration was fit on the train split only.",
        "",
        f"Tiers and shadow prices: {tiers}.",
        "Stand-in tier accuracy on the test split: " + ", ".join(f"{k} {v:.1%}" for k, v in acc.items()) + ".",
        f"Embedder: `{first.get('embedder')}`; router backend: `{first.get('gbm_backend')}`; "
        f"cache similarity threshold {first.get('cache_threshold'):.2f}.",
        "",
        "These tiers are simulated stand-ins, so this report demonstrates the mechanism, not real-model savings. "
        "Latency adds the *measured* gateway overhead on your machine to *modelled* tier latencies.",
        "",
    ]


def render_report(results: List[Dict[str, Any]]) -> str:
    lines = _intro(results[0]["meta"])
    for r in results:
        lines.append(render_markdown(r))
    first_r = results[0]
    lines.append("## Cache threshold sweep (ideal-answer cache, scenario `%s`)" % first_r["meta"]["scenario"])
    lines.append("")
    lines.append("| Similarity threshold | Hit rate | Same-intent precision |")
    lines.append("|---:|---:|---:|")
    for row in first_r["cache_sweep"]:
        lines.append(f"| {row['threshold']:.2f} | {row['hit_rate']:.1%} | {row['precision']:.1%} |")
    lines.append("")
    if first_r["router_sweep"]:
        lines.append("## Router sweep (test split, shared threshold on every cheap tier, no cache, no guards)")
        lines.append("")
        lines.append("| tau | Accuracy | Retention | Cost vs all-frontier | Traffic share |")
        lines.append("|---:|---:|---:|---:|---|")
        for row in first_r["router_sweep"]:
            share = ", ".join(f"{k} {v:.0%}" for k, v in row["shares"].items())
            lines.append(f"| {row['tau']:.2f} | {row['accuracy']:.1%} | {row['retention']:.1%} | "
                         f"{row['relative_cost']:.1%} | {share} |")
        lines.append("")
    return "\n".join(lines)


def write_reports(results: List[Dict[str, Any]], out_dir: Path, stem: str = "benchmark") -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"markdown": out_dir / f"{stem}.md", "json": out_dir / f"{stem}.json"}
    paths["markdown"].write_text(render_report(results), encoding="utf-8")
    paths["json"].write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    return paths


# ---------------------------------------------------------------------------
# live providers (free-tier APIs): small, throttled A/B
# ---------------------------------------------------------------------------

def run_live_benchmark(settings: Settings, n: int = 40, seed: int = 42, rps: float = 0.0,
                       art: Optional[Artifacts] = None, data: Optional[Banking77] = None,
                       transports: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Send real classification prompts through the live tiers right now: baseline (top tier only) vs the
    gateway. Each tier's own ``rpm`` paces the calls. Keep ``n`` small: free tiers have tight daily caps."""
    if settings.all_sim:
        raise ValueError("live benchmark needs at least one tier with provider 'openai_compat'")
    data = data or load_banking77(settings.data_dir)
    art = art or load_or_train(settings, data)
    task = IntentTask(art.labels, art.train_emb, art.train_labels, settings.shortlist_k)
    stream = build_stream(data.test_texts, data.test_labels, n, "faq", seed)
    throttle = 1.0 / rps if rps > 0 else 0.0

    def msgs(q: str) -> List[Dict[str, Any]]:
        return task.messages(q, art.embedder.encode_one(q))

    kwargs = {"namespace": task.namespace, "task": task.flag, "params": {"temperature": 0, "max_tokens": task.max_tokens}}
    specs = live_strategies(settings, art)
    out: Dict[str, Any] = {"requests": n, "strategies": {}}
    for name in ("all_frontier", "gateway"):
        spec = specs[name]
        s = dataclasses.replace(settings, cache_path=":memory:", sim_realtime=False)
        gw = make_strategy_gateway(s, art, spec) if transports is None else _gateway_with_transports(s, art, spec, transports)
        rows = run_stream(gw, stream, messages_for=msgs, throttle_s=throttle, handle_kwargs=kwargs)
        out["strategies"][name] = summarize(rows, [t.name for t in settings.tiers])
        gw.close()
    base, gwy = out["strategies"]["all_frontier"], out["strategies"]["gateway"]
    out["comparison"] = {
        "savings_pct": 100.0 * (1 - gwy["cost_usd"] / base["cost_usd"]) if base["cost_usd"] > 0 else 0.0,
        "accuracy_baseline": base["accuracy"], "accuracy_gateway": gwy["accuracy"],
        "p95_ms_baseline": base["latency_ms"]["p95"], "p95_ms_gateway": gwy["latency_ms"]["p95"],
        "policy": (art.meta.get("policy") or {}).get("cascade", "off"),
    }
    return out


def _gateway_with_transports(settings: Settings, art: Artifacts, spec: Dict[str, Any],
                             transports: Dict[str, Any]) -> Gateway:
    """make_strategy_gateway for tests that inject mock HTTP transports into the live providers."""
    from .providers import build_providers

    providers = build_providers(settings, art.standins, oos_conf=0.0, transports=transports)
    return make_strategy_gateway(settings, art, spec, providers=providers)
