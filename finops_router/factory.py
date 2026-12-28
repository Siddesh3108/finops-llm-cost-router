"""Assemble a ready-to-use Gateway from settings and trained artifacts."""
from __future__ import annotations

import dataclasses
import logging
import sqlite3
from typing import Any, Dict, Optional

import httpx

from .cache import SemanticCache
from .config import Settings
from .data import Banking77
from .gateway import Gateway, RuntimeConfig
from .metrics import MetricsCollector
from .providers import build_providers
from .router import HeuristicRouter, StaticRouter
from .standins import SimulatedProvider
from .training import Artifacts, load_or_train

log = logging.getLogger("finops.factory")


def build_gateway(
    settings: Settings,
    artifacts: Optional[Artifacts] = None,
    data: Optional[Banking77] = None,
    *,
    cache_path: Optional[str] = None,
    oos_conf: Optional[float] = None,
    transports: Optional[Dict[str, httpx.BaseTransport]] = None,
    metrics: Optional[MetricsCollector] = None,
    providers: Optional[Dict[str, Any]] = None,
) -> Gateway:
    art = artifacts or load_or_train(settings, data)
    tiers = settings.tiers

    if art.router is not None:  # the router keeps its own tier list; point it at the live settings objects
        art.router.tiers = tiers
        art.router._heuristic = HeuristicRouter(tiers)

    if oos_conf is None:
        oos_conf = art.oos_conf if settings.all_sim else 0.0
    if providers is None:
        providers = build_providers(settings, art.standins, oos_conf=oos_conf, transports=transports)

    fallback: Optional[Any] = None
    if settings.fallback_to_sim and not settings.all_sim:
        if art.standins and tiers[-1].profile in art.standins:
            top = tiers[-1]
            sim_tier = dataclasses.replace(top, provider="sim", model=f"sim-{top.profile}")
            fallback = SimulatedProvider(sim_tier, art.standins[top.profile], seed=settings.seed,
                                         realtime=False, oos_conf=oos_conf)
        else:
            log.warning("fallback_to_sim is set but this setup has no simulated stand-ins; ignoring it")

    cache_kwargs = dict(
        dim=art.embedder.dim,
        fingerprint=art.embedder.fingerprint,
        threshold=settings.cache_threshold if settings.cache_threshold is not None else art.cache_threshold,
        ttl_s=settings.cache_ttl_s,
        max_entries=settings.cache_max_entries,
    )
    path = cache_path if cache_path is not None else settings.cache_path
    try:
        cache = SemanticCache(path=path, **cache_kwargs)
    except (sqlite3.Error, OSError) as exc:  # read-only folder, locked or corrupt database file
        log.warning("cache database %s unusable (%s: %s); using an in-memory cache instead", path,
                    type(exc).__name__, exc)
        cache = SemanticCache(path=":memory:", **cache_kwargs)
    routers = {
        "frontier": StaticRouter(tiers, "frontier"),
        "cheapest": StaticRouter(tiers, "cheapest"),
        "heuristic": HeuristicRouter(tiers),
    }
    if art.router is not None:
        routers["learned"] = art.router
    router_mode = settings.router_mode if settings.router_mode in routers else "heuristic"

    suggested = dict(art.meta.get("escalation_confidence", {}))
    policy_mode = (art.meta.get("policy") or {}).get("cascade")
    if settings.cascade == "auto":
        cascade_mode = policy_mode or ("confidence" if suggested else "off")
    else:
        cascade_mode = settings.cascade
    if cascade_mode == "agreement" and len(tiers) < 3:
        cascade_mode = "off"
    escalate = {t.name: t.escalate_below for t in tiers}
    if cascade_mode == "confidence":
        for t in tiers[:-1]:
            if escalate[t.name] <= 0:
                escalate[t.name] = float(suggested.get(t.profile, 0.0))
    runtime = RuntimeConfig(
        cache_enabled=settings.cache_enabled,
        cache_threshold=cache.threshold,
        cache_min_confidence=settings.cache_min_confidence,
        router_mode=router_mode,
        escalate_below=escalate,
        fallback_to_sim=settings.fallback_to_sim,
        cascade_mode=cascade_mode,
    )
    return Gateway(
        tiers, providers, art.embedder, cache, routers, metrics or MetricsCollector(), art.labels, runtime,
        fallback=fallback, suggested_escalation=suggested, guards=art.guards,
    )
