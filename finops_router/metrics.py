"""Thread-safe request metrics: cost vs baseline, cache hit rate, latency percentiles, quality."""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from typing import Any, Deque, Dict, List

import numpy as np


def percentiles(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(arr.mean())}


class MetricsCollector:
    def __init__(self, window: int = 100_000):
        self._lock = threading.Lock()
        self.window = int(window)
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.started = time.time()
            self.requests = 0
            self.errors = 0
            self.served: Counter = Counter()
            self.exact_hits = 0
            self.semantic_hits = 0
            self.cost = 0.0
            self.baseline = 0.0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.escalations = 0
            self.failovers = 0
            self.degraded = 0
            self.labeled = 0
            self.correct = 0
            self.lat: Deque[float] = deque(maxlen=self.window)
            self.ovh: Deque[float] = deque(maxlen=self.window)
            self.cum_actual: Deque[float] = deque(maxlen=self.window)
            self.cum_base: Deque[float] = deque(maxlen=self.window)
            self.recent: Deque[Dict[str, Any]] = deque(maxlen=40)

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def record(self, r: Any) -> None:
        """Record one GatewayResult."""
        with self._lock:
            self.requests += 1
            self.served[r.served_by] += 1
            if r.cache_status == "HIT-EXACT":
                self.exact_hits += 1
            elif r.cache_status == "HIT-SEMANTIC":
                self.semantic_hits += 1
            self.cost += r.cost_usd
            self.baseline += r.baseline_cost_usd
            self.prompt_tokens += r.prompt_tokens
            self.completion_tokens += r.completion_tokens
            self.escalations += r.escalations
            self.failovers += r.failovers
            self.degraded += int(r.degraded)
            self.lat.append(r.latency_ms)
            self.ovh.append(r.overhead_ms)
            self.cum_actual.append(self.cost)
            self.cum_base.append(self.baseline)
            if r.correct is not None:
                self.labeled += 1
                self.correct += int(r.correct)
            self.recent.append({
                "ts": time.time(), "query": r.query[:90], "served_by": r.served_by,
                "cache": r.cache_status, "cost_usd": r.cost_usd,
                "saved_usd": max(0.0, r.baseline_cost_usd - r.cost_usd),
                "latency_ms": round(r.latency_ms, 2), "correct": r.correct,
            })

    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            n = self.requests
            hits = self.exact_hits + self.semantic_hits
            saved = self.baseline - self.cost
            cum_a, cum_b = list(self.cum_actual), list(self.cum_base)
            step = max(1, len(cum_a) // 120)
            series = [
                {"i": i + 1, "actual": cum_a[i], "baseline": cum_b[i]}
                for i in range(0, len(cum_a), step)
            ]
            if cum_a and series[-1]["i"] != len(cum_a):
                series.append({"i": len(cum_a), "actual": cum_a[-1], "baseline": cum_b[-1]})
            return {
                "uptime_s": time.time() - self.started,
                "requests": n,
                "errors": self.errors,
                "cache": {
                    "hits": hits, "exact_hits": self.exact_hits, "semantic_hits": self.semantic_hits,
                    "hit_rate": hits / n if n else 0.0,
                },
                "served_by": dict(self.served),
                "cost": {
                    "actual_usd": self.cost,
                    "baseline_usd": self.baseline,
                    "saved_usd": saved,
                    "savings_pct": 100.0 * saved / self.baseline if self.baseline > 0 else 0.0,
                    "actual_per_million_usd": self.cost / n * 1e6 if n else 0.0,
                    "baseline_per_million_usd": self.baseline / n * 1e6 if n else 0.0,
                },
                "tokens": {"prompt": self.prompt_tokens, "completion": self.completion_tokens},
                "latency_ms": percentiles(list(self.lat)),
                "gateway_overhead_ms": percentiles(list(self.ovh)),
                "quality": {
                    "labeled_requests": self.labeled,
                    "accuracy": self.correct / self.labeled if self.labeled else None,
                },
                "escalations": self.escalations,
                "failovers": self.failovers,
                "degraded": self.degraded,
                "series": series,
                "recent": list(self.recent)[-15:][::-1],
            }

    def prometheus(self, cache_entries: int = 0) -> str:
        s = self.snapshot()
        lines: List[str] = []

        def metric(name: str, help_: str, kind: str, samples: List[str]) -> None:
            lines.append(f"# HELP {name} {help_}")
            lines.append(f"# TYPE {name} {kind}")
            lines.extend(samples)

        metric("finops_requests_total", "Requests handled, by what served them.", "counter",
               [f'finops_requests_total{{served_by="{k}"}} {v}' for k, v in sorted(s["served_by"].items())]
               or ['finops_requests_total{served_by="none"} 0'])
        metric("finops_errors_total", "Requests that failed on every tier.", "counter",
               [f"finops_errors_total {s['errors']}"])
        metric("finops_cache_hit_ratio", "Share of requests answered from the semantic cache.", "gauge",
               [f"finops_cache_hit_ratio {s['cache']['hit_rate']:.6f}"])
        metric("finops_cache_entries", "Entries currently in the semantic cache.", "gauge",
               [f"finops_cache_entries {cache_entries}"])
        metric("finops_cost_usd_total", "Spend at the configured shadow prices.", "counter",
               [f"finops_cost_usd_total {s['cost']['actual_usd']:.8f}"])
        metric("finops_baseline_cost_usd_total", "Spend if every request had gone to the top tier.", "counter",
               [f"finops_baseline_cost_usd_total {s['cost']['baseline_usd']:.8f}"])
        metric("finops_saved_usd_total", "Baseline minus actual spend.", "counter",
               [f"finops_saved_usd_total {s['cost']['saved_usd']:.8f}"])
        metric("finops_latency_ms", "Request latency percentiles (rolling window).", "gauge",
               [f'finops_latency_ms{{quantile="{q}"}} {s["latency_ms"][k]:.3f}'
                for q, k in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99"))])
        metric("finops_escalations_total", "Cascade escalations to a stronger tier.", "counter",
               [f"finops_escalations_total {s['escalations']}"])
        metric("finops_failovers_total", "Failovers after a provider error.", "counter",
               [f"finops_failovers_total {s['failovers']}"])
        return "\n".join(lines) + "\n"
