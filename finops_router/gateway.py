"""The gateway: cache -> router -> tier call -> (escalate | fail over) -> cache store -> metrics."""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cache import SemanticCache
from .config import TierConfig
from .metrics import MetricsCollector
from .providers import ProviderError, estimate_tokens, message_text, parse_label
from .router import heuristic_complexity

log = logging.getLogger("finops.gateway")


class GatewayError(Exception):
    status = 500


class BadRequest(GatewayError):
    status = 400


class AllProvidersFailed(GatewayError):
    status = 502


@dataclass
class CallRecord:
    tier: str
    model: str
    ok: bool
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    confidence: Optional[float] = None
    error: Optional[str] = None
    simulated: bool = False


@dataclass
class GatewayResult:
    request_id: str
    query: str
    text: str
    served_by: str  # cache_exact | cache_semantic | <tier name>
    tier: str  # tier whose answer was returned (the cached answer's origin on a hit)
    model: str
    route: str  # cache | routed | forced
    cache_status: str  # HIT-EXACT | HIT-SEMANTIC | MISS | BYPASS
    cache_score: Optional[float]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    baseline_cost_usd: float
    latency_ms: float
    overhead_ms: float
    calls: List[CallRecord] = field(default_factory=list)
    label: Optional[str] = None
    confidence: Optional[float] = None
    router_score: Optional[float] = None
    router_reason: str = ""
    router_guard: Optional[str] = None
    escalations: int = 0
    failovers: int = 0
    degraded: bool = False
    correct: Optional[bool] = None

    @property
    def saved_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.cost_usd)


@dataclass
class RuntimeConfig:
    """Mutable knobs that can be changed while the gateway is running."""

    cache_enabled: bool = True
    cache_threshold: float = 0.9
    cache_min_confidence: float = 0.0
    router_mode: str = "learned"
    taus: Dict[str, float] = field(default_factory=dict)
    escalate_below: Dict[str, float] = field(default_factory=dict)
    guard_heuristic: bool = True
    guard_ood: bool = True
    fallback_to_sim: bool = False
    cascade_mode: str = "confidence"  # off | confidence | agreement


CASCADE_RUNTIME_MODES = ("off", "confidence", "agreement")
_PARAM_BYPASS = ("tools", "functions", "tool_choice", "response_format")


def analyze_messages(messages: Any) -> Tuple[str, str, int, int]:
    """Return (last user text, system text, #user messages, #non-user/system messages)."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty list")
    system_parts: List[str] = []
    query = ""
    n_user = n_other = 0
    for m in messages:
        if not isinstance(m, dict):
            raise BadRequest("each message must be an object with 'role' and 'content'")
        role = m.get("role")
        text = message_text(m.get("content")).strip()
        if role in ("system", "developer"):
            system_parts.append(text)
        elif role == "user":
            n_user += 1
            query = text
        else:
            n_other += 1
    if not query:
        raise BadRequest("no user message with text content found")
    return query, "\n".join(system_parts), n_user, n_other


class Gateway:
    def __init__(
        self,
        tiers: List[TierConfig],
        providers: Dict[str, Any],
        embedder: Any,
        cache: Optional[SemanticCache],
        routers: Dict[str, Any],
        metrics: Optional[MetricsCollector] = None,
        labels: Optional[List[str]] = None,
        runtime: Optional[RuntimeConfig] = None,
        fallback: Optional[Any] = None,
        suggested_escalation: Optional[Dict[str, float]] = None,
        guards: Optional[Any] = None,
    ):
        if not tiers:
            raise ValueError("at least one tier is required")
        self.tiers = tiers
        self.tier_index = {t.name: i for i, t in enumerate(tiers)}
        self.providers = providers
        self.embedder = embedder
        self.cache = cache
        self.routers = routers
        self.metrics = metrics or MetricsCollector()
        self.labels = labels or []
        self.runtime = runtime or RuntimeConfig()
        self.fallback = fallback
        self.suggested_escalation = suggested_escalation or {}
        self.guards = guards
        self.frontier = tiers[-1]

    # ------------------------------------------------------------------ cost
    @staticmethod
    def _cost(tier: TierConfig, pt: int, ct: int) -> float:
        return (pt * tier.price_in + ct * tier.price_out) / 1e6

    def _cascade_active(self) -> bool:
        """True when the confidence cascade is on (the router then uses its cascade start thresholds)."""
        if self.runtime.cascade_mode != "confidence":
            return False
        esc = self.runtime.escalate_below
        return any(esc.get(t.name, t.escalate_below) > 0 for t in self.tiers[:-1])

    def _effective_cascade(self) -> str:
        mode = self.runtime.cascade_mode
        return "off" if (mode == "agreement" and len(self.tiers) < 3) else mode

    def _guard(self, query: str, emb: Optional[np.ndarray], heuristic: bool = True) -> Optional[Tuple[str, str]]:
        rt = self.runtime
        if self.guards is not None:
            return self.guards.check(query, emb, use_heuristic=rt.guard_heuristic and heuristic, use_ood=rt.guard_ood)
        if rt.guard_heuristic and heuristic:
            c = heuristic_complexity(query)
            if c >= 0.35:
                return "heuristic", f"guard: prompt complexity {c:.2f} needs a stronger tier"
        return None

    def _pick_router(self) -> Any:
        mode = self.runtime.router_mode
        return self.routers.get(mode) or self.routers.get("heuristic") or self.routers["frontier"]

    # --------------------------------------------------------------- handle
    def handle(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        namespace: Optional[str] = None,
        cache_control: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        truth: Optional[str] = None,
        request_id: Optional[str] = None,
        task: Optional[str] = None,
    ) -> GatewayResult:
        t_start = time.perf_counter()
        rt = self.runtime
        mode = self._effective_cascade()
        verifiable = task == "classify" and bool(self.labels)  # a label can be extracted, so answers can be checked
        params = dict(params or {})
        rid = request_id or uuid.uuid4().hex[:16]
        query, system_text, n_user, n_other = analyze_messages(messages)
        prompt_est = sum(estimate_tokens(message_text(m.get("content"))) + 4 for m in messages) + 3
        cc = (cache_control or "").strip().lower()
        ns = namespace or "sys:" + hashlib.sha1(system_text.encode("utf-8")).hexdigest()[:10]

        cacheable = (
            self.cache is not None and rt.cache_enabled and n_user == 1 and n_other == 0
            and not any(params.get(k) for k in _PARAM_BYPASS)
            and not (isinstance(params.get("n"), int) and params["n"] > 1)
        )
        use_lookup = cacheable and cc not in ("no-cache", "bypass")
        use_store = cacheable and cc not in ("no-store", "bypass")

        emb: Optional[np.ndarray] = None
        try:
            emb = self.embedder.encode([query])[0]
        except Exception:
            log.exception("embedding failed; serving without cache or learned routing")
            use_lookup = use_store = False

        # ---- 1. semantic cache --------------------------------------------------
        cache_status = "MISS" if use_lookup else ("REFRESH" if use_store else "BYPASS")
        cache_score: Optional[float] = None
        if use_lookup and emb is not None:
            hit = self.cache.lookup(query, emb, ns, threshold=rt.cache_threshold)  # type: ignore[union-attr]
            if hit is not None:
                resp = hit.response
                ct = int(resp.get("completion_tokens", estimate_tokens(resp.get("text", ""))))
                label = resp.get("label")
                served_by = "cache_exact" if hit.match == "exact" else "cache_semantic"
                total = (time.perf_counter() - t_start) * 1000.0
                result = GatewayResult(
                    request_id=rid, query=query, text=str(resp.get("text", "")), served_by=served_by,
                    tier=str(resp.get("tier", "cache")), model=str(resp.get("model", "cache")), route="cache",
                    cache_status="HIT-EXACT" if hit.match == "exact" else "HIT-SEMANTIC",
                    cache_score=hit.score, prompt_tokens=prompt_est, completion_tokens=ct, cost_usd=0.0,
                    baseline_cost_usd=self._cost(self.frontier, prompt_est, ct), latency_ms=total,
                    overhead_ms=total, label=label, confidence=resp.get("confidence"),
                )
                return self._finish(result, truth)

        # ---- 2. routing ------------------------------------------------------------
        forced = model in self.tier_index if model else False
        router_score: Optional[float] = None
        router_reason = ""
        router_guard: Optional[str] = None
        if forced:
            start = self.tier_index[str(model)]
            router_reason = f"client requested tier '{model}'"
        else:
            try:
                if emb is None:
                    raise RuntimeError("no embedding available")
                if mode == "agreement" and verifiable:
                    # cheapest tiers first; the models themselves vouch for the answer by agreeing
                    guard = self._guard(query, emb)
                    if guard is not None:
                        start, router_reason, router_guard = len(self.tiers) - 1, guard[1], guard[0]
                    else:
                        start, router_reason = 0, "agreement cascade: ask the cheapest tiers, escalate on disagreement"
                else:
                    router = self._pick_router()
                    decision = router.route(
                        query, emb, taus=rt.taus or None, cascade=self._cascade_active(),
                        use_heuristic_guard=rt.guard_heuristic, use_ood_guard=rt.guard_ood,
                    )
                    start = self.tier_index[decision.tier]
                    router_score, router_reason, router_guard = decision.score, decision.reason, decision.guard
                    if getattr(router, "name", "") == "heuristic" and start != len(self.tiers) - 1:
                        guard = self._guard(query, emb, heuristic=False)  # only the out-of-domain check is new here
                        if guard is not None:
                            start, router_reason, router_guard = len(self.tiers) - 1, guard[1], guard[0]
            except Exception as exc:
                log.warning("router failed (%s); using the most capable tier", exc)
                start = len(self.tiers) - 1
                router_reason = f"router error ({type(exc).__name__}); defaulted to {self.frontier.name}"

        # ---- 3. call tiers: escalate on low confidence, fail over on errors ----------
        calls: List[CallRecord] = []
        final_res = None
        final_tier: Optional[TierConfig] = None
        escalations = failovers = 0
        provider_wall = 0.0
        prev_label: Optional[str] = None
        i = start
        while i < len(self.tiers):
            tier = self.tiers[i]
            prov = self.providers[tier.name]
            t_call = time.perf_counter()
            try:
                res = prov.complete(messages, **params)
            except ProviderError as exc:
                wall = time.perf_counter() - t_call
                provider_wall += wall
                lat = exc.latency_ms if exc.latency_ms is not None else wall * 1000.0
                calls.append(CallRecord(tier.name, tier.model, False, lat, error=str(exc)[:200]))
                failovers += 1
                i += 1
                continue
            except Exception as exc:  # a buggy backend must not take the gateway down
                wall = time.perf_counter() - t_call
                provider_wall += wall
                log.exception("unexpected error from tier %s", tier.name)
                calls.append(CallRecord(tier.name, tier.model, False, wall * 1000.0,
                                        error=f"{type(exc).__name__}: {exc}"[:200]))
                failovers += 1
                i += 1
                continue
            wall = time.perf_counter() - t_call
            provider_wall += wall
            cost = self._cost(tier, res.prompt_tokens, res.completion_tokens)
            label_i = res.label
            if label_i is None and verifiable:
                label_i = parse_label(res.text, self.labels)
            conf = res.confidence
            if verifiable and mode != "off" and label_i is None:
                conf = 0.0  # an unusable answer is never trusted
            calls.append(CallRecord(tier.name, tier.model, True, res.latency_ms, res.prompt_tokens,
                                    res.completion_tokens, cost, conf, None, res.simulated))
            final_res, final_tier = res, tier
            escalate = False
            if not forced and i < len(self.tiers) - 1:
                if mode == "agreement" and verifiable:
                    escalate = not (label_i is not None and prev_label is not None and label_i == prev_label)
                elif mode == "confidence":
                    threshold = rt.escalate_below.get(tier.name, tier.escalate_below)
                    escalate = threshold > 0 and conf is not None and conf < threshold
            prev_label = label_i
            if escalate:
                escalations += 1
                i += 1
                continue
            break

        degraded = False
        if final_res is None or final_tier is None:
            if self.fallback is not None and rt.fallback_to_sim:
                t_call = time.perf_counter()
                final_res = self.fallback.complete(messages, **params)
                provider_wall += time.perf_counter() - t_call
                final_tier = self.frontier
                degraded = True
                calls.append(CallRecord("fallback", final_res.model, True, final_res.latency_ms,
                                        final_res.prompt_tokens, final_res.completion_tokens, 0.0,
                                        final_res.confidence, None, True))
            else:
                self.metrics.record_error()
                detail = "; ".join(f"{c.tier}: {c.error}" for c in calls) or "no tier available"
                raise AllProvidersFailed(f"every tier failed ({detail})")

        label = final_res.label
        if label is None and self.labels:
            label = parse_label(final_res.text, self.labels)

        # ---- 4. store in cache ---------------------------------------------------
        conf_ok = final_res.confidence is None or final_res.confidence >= rt.cache_min_confidence
        if verifiable and label is None:
            conf_ok = False  # never cache an answer that could not be parsed
        if use_store and emb is not None and conf_ok and not degraded:
            try:
                self.cache.store(  # type: ignore[union-attr]
                    query, emb,
                    {"text": final_res.text, "tier": final_tier.name, "model": final_res.model, "label": label,
                     "confidence": final_res.confidence, "prompt_tokens": final_res.prompt_tokens,
                     "completion_tokens": final_res.completion_tokens},
                    ns,
                )
            except Exception:
                log.exception("cache store failed (continuing without caching)")

        # ---- 5. accounting -------------------------------------------------------
        total_wall = time.perf_counter() - t_start
        overhead_ms = max(0.0, (total_wall - provider_wall) * 1000.0)
        latency_ms = overhead_ms + sum(c.latency_ms for c in calls)
        result = GatewayResult(
            request_id=rid, query=query, text=final_res.text, served_by=final_tier.name, tier=final_tier.name,
            model=final_res.model, route="forced" if forced else "routed", cache_status=cache_status,
            cache_score=cache_score, prompt_tokens=final_res.prompt_tokens,
            completion_tokens=final_res.completion_tokens, cost_usd=sum(c.cost_usd for c in calls),
            baseline_cost_usd=self._cost(self.frontier, final_res.prompt_tokens, final_res.completion_tokens),
            latency_ms=latency_ms, overhead_ms=overhead_ms, calls=calls, label=label,
            confidence=final_res.confidence, router_score=router_score, router_reason=router_reason,
            router_guard=router_guard, escalations=escalations, failovers=failovers, degraded=degraded,
        )
        return self._finish(result, truth)

    def _finish(self, result: GatewayResult, truth: Optional[str]) -> GatewayResult:
        if truth is not None:
            result.correct = bool(result.label is not None and result.label == truth)
        self.metrics.record(result)
        return result

    # ------------------------------------------------------------ admin API
    def describe(self) -> Dict[str, Any]:
        rt = self.runtime
        learned = self.routers.get("learned")
        return {
            "tiers": [
                {"name": t.name, "profile": t.profile, "provider": t.provider, "model": t.model,
                 "price_in_per_mtok": t.price_in, "price_out_per_mtok": t.price_out}
                for t in self.tiers
            ],
            "runtime": {
                "cache_enabled": rt.cache_enabled, "cache_threshold": rt.cache_threshold,
                "cache_min_confidence": rt.cache_min_confidence, "router_mode": rt.router_mode,
                "taus": dict(rt.taus or ((learned.taus_cascade if self._cascade_active() and learned.taus_cascade else learned.taus) if learned is not None else {})),
                "escalate_below": {t.name: rt.escalate_below.get(t.name, t.escalate_below) for t in self.tiers},
                "guard_heuristic": rt.guard_heuristic, "guard_ood": rt.guard_ood,
                "fallback_to_sim": rt.fallback_to_sim, "cascade_mode": rt.cascade_mode,
            },
            "router_modes": sorted(self.routers),
            "embedder": getattr(self.embedder, "name", "?"),
            "cache": self.cache.stats() if self.cache is not None else None,
            "suggested_escalation": dict(self.suggested_escalation),
        }

    def update_runtime(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and apply runtime changes. Unknown keys or bad values raise BadRequest."""
        rt = self.runtime
        allowed = {"cache_enabled", "cache_threshold", "cache_ttl_s", "cache_min_confidence", "router_mode",
                   "taus", "escalate_below", "guard_heuristic", "guard_ood", "fallback_to_sim",
                   "cascade_mode"}
        unknown = set(patch) - allowed
        if unknown:
            raise BadRequest(f"unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}")

        def num(key: str, lo: float, hi: float) -> float:
            v = patch[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
                raise BadRequest(f"'{key}' must be a number within [{lo}, {hi}]")
            return float(v)

        def boolean(key: str) -> bool:
            if not isinstance(patch[key], bool):
                raise BadRequest(f"'{key}' must be true or false")
            return patch[key]

        new: Dict[str, Any] = {}
        if "cache_enabled" in patch:
            new["cache_enabled"] = boolean("cache_enabled")
        if "cache_threshold" in patch:
            new["cache_threshold"] = num("cache_threshold", 0.01, 1.5)
        if "cache_min_confidence" in patch:
            new["cache_min_confidence"] = num("cache_min_confidence", 0.0, 1.0)
        if "guard_heuristic" in patch:
            new["guard_heuristic"] = boolean("guard_heuristic")
        if "guard_ood" in patch:
            new["guard_ood"] = boolean("guard_ood")
        if "fallback_to_sim" in patch:
            new["fallback_to_sim"] = boolean("fallback_to_sim")
        if "cascade_mode" in patch:
            cm = patch["cascade_mode"]
            if cm not in CASCADE_RUNTIME_MODES:
                raise BadRequest(f"cascade_mode must be one of {list(CASCADE_RUNTIME_MODES)}")
            if cm == "agreement" and len(self.tiers) < 3:
                raise BadRequest("the agreement cascade needs at least three tiers")
            new["cascade_mode"] = cm
        if "router_mode" in patch:
            if patch["router_mode"] not in self.routers:
                raise BadRequest(f"router_mode must be one of {sorted(self.routers)}")
            new["router_mode"] = patch["router_mode"]
        if "taus" in patch:
            if not isinstance(patch["taus"], dict):
                raise BadRequest("'taus' must be an object like {\"fast\": 0.8}")
            profiles = {t.profile for t in self.tiers[:-1]}
            taus: Dict[str, float] = {}
            for k, v in patch["taus"].items():
                if k not in profiles:
                    raise BadRequest(f"unknown tau profile '{k}' (valid: {sorted(profiles)})")
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.01:
                    raise BadRequest(f"tau for '{k}' must be within [0, 1.01]")
                taus[k] = float(v)
            new["taus"] = {**rt.taus, **taus}
        if "escalate_below" in patch:
            val = patch["escalate_below"]
            if val == "off":
                new["escalate_below"] = {t.name: 0.0 for t in self.tiers}
            elif val == "auto":
                new["escalate_below"] = {t.name: float(self.suggested_escalation.get(t.profile, 0.0))
                                         for t in self.tiers[:-1]}
            elif isinstance(val, dict):
                esc: Dict[str, float] = dict(rt.escalate_below)
                for k, v in val.items():
                    if k not in self.tier_index:
                        raise BadRequest(f"unknown tier '{k}' in escalate_below")
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                        raise BadRequest(f"escalate_below['{k}'] must be within [0, 1]")
                    esc[k] = float(v)
                new["escalate_below"] = esc
            else:
                raise BadRequest("'escalate_below' must be an object, \"auto\" or \"off\"")
        ttl_set = "cache_ttl_s" in patch
        ttl_val: Optional[float] = None
        if ttl_set:
            v = patch["cache_ttl_s"]
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0:
                    raise BadRequest("'cache_ttl_s' must be null or a positive number")
                ttl_val = float(v)

        for k, v in new.items():  # apply only after everything validated
            setattr(rt, k, v)
        if ttl_set and self.cache is not None:
            self.cache.ttl_s = ttl_val
        if "cache_threshold" in new and self.cache is not None:
            self.cache.threshold = new["cache_threshold"]
        return self.describe()["runtime"]

    def recalibrate(self, target_retention: float) -> Dict[str, Any]:
        """Re-derive router and cascade thresholds for a new quality target, live, without retraining."""
        if not 0.5 <= target_retention <= 1.0:
            raise BadRequest("target_retention must be within [0.5, 1.0]")
        learned = self.routers.get("learned")
        if learned is None or not hasattr(learned, "recalibrate"):
            raise BadRequest("no learned router is loaded")
        report = learned.recalibrate(target_retention)
        self.runtime.taus = {}  # use the router's fresh thresholds
        cascade = report.get("cascade")
        if cascade:
            self.suggested_escalation = dict(cascade["thresholds"])
            if any(v > 0 for k, v in self.runtime.escalate_below.items() if k != self.frontier.name):
                self.runtime.escalate_below = {
                    t.name: float(self.suggested_escalation.get(t.profile, 0.0)) for t in self.tiers[:-1]
                }
        return report

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()
        for prov in self.providers.values():
            closer = getattr(prov, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # pragma: no cover
                    pass
