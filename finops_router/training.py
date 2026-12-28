"""Build, save and load everything the gateway needs. Runs on CPU in about a minute.

Pipeline (all on the Banking77 *train* split; the test split is never touched here):
  1. fit the embedder (unsupervised)
  2. fit the stand-in model tiers (real classifiers of increasing strength)
  3. out-of-fold predictions of every tier -> honest "was the cheap tier right?" labels
  4. train the router (one GBM per non-final tier) on those labels and calibrate its thresholds
  5. calibrate the semantic-cache similarity threshold and the out-of-domain guard
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import sklearn

from .config import Settings
from .data import Banking77, load_banking77
from .embeddings import make_embedder, resolve_embedder
from .recordings import RecordingStore, complete_qids, tier_stats
from .router import (Guards, LearnedRouter, evaluate_agreement, select_policy, train_learned_router)
from .standins import StandInModel, oof_predictions, train_standins
from .tasks import IntentTask

log = logging.getLogger("finops.train")

ARTIFACT_VERSION = 5
MIN_TRAIN_SAMPLES = 60  # complete recordings needed before a router can be learned from real outcomes


@dataclass
class Artifacts:
    embedder: Any
    standins: Dict[str, StandInModel]  # empty in live mode: the real models are the tiers
    router: Optional[LearnedRouter]  # None until enough real recordings exist
    cache_threshold: float
    oos_conf: float
    labels: List[str]
    meta: Dict[str, Any]
    guards: Optional[Guards] = None
    train_emb: Optional[np.ndarray] = None  # embeddings of the labelled training questions (shortlists)
    train_labels: Optional[List[str]] = None


# ---------------------------------------------------------------------------
# calibration helpers
# ---------------------------------------------------------------------------

def nn_similarity(emb: np.ndarray, chunk: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour cosine similarity and index for every row, excluding itself."""
    n = emb.shape[0]
    sim = np.empty(n, dtype=np.float32)
    idx = np.empty(n, dtype=np.int64)
    if n < 2:
        sim[:] = 0.0
        idx[:] = 0
        return sim, idx
    for s in range(0, n, chunk):
        blk = emb[s:s + chunk] @ emb.T
        rows = np.arange(blk.shape[0])
        blk[rows, s + rows] = -np.inf
        j = blk.argmax(axis=1)
        idx[s:s + chunk] = j
        sim[s:s + chunk] = blk[rows, j]
    return sim, idx


def nn_to_reference(emb: np.ndarray, ref: np.ndarray, ref_idx: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Best cosine similarity of every row to a reference sample, excluding the row itself."""
    n = emb.shape[0]
    ref_pos = np.full(n, -1, dtype=np.int64)
    ref_pos[ref_idx] = np.arange(len(ref_idx))
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        blk = emb[s:s + chunk] @ ref.T
        rp = ref_pos[s:s + blk.shape[0]]
        rows = np.where(rp >= 0)[0]
        blk[rows, rp[rows]] = -np.inf
        out[s:s + blk.shape[0]] = blk.max(axis=1)
    return out


def calibrate_cache_threshold(sim: np.ndarray, match: np.ndarray, target_precision: float,
                              min_coverage: float = 0.01) -> Tuple[float, List[Dict[str, float]]]:
    """Lowest similarity threshold at which a nearest neighbour shares the query's intent
    with probability >= target_precision."""
    curve: List[Dict[str, float]] = []
    best: Optional[float] = None
    for th in np.round(np.arange(0.50, 0.995, 0.01), 2):
        m = sim >= th
        cov = float(m.mean())
        prec = float(match[m].mean()) if m.any() else 1.0
        curve.append({"threshold": float(th), "coverage": cov, "precision": prec})
        if best is None and cov >= min_coverage and prec >= target_precision:
            best = float(th)
    if best is None:
        best = 0.99  # nothing reaches the target: be conservative
    return best, curve


# ---------------------------------------------------------------------------
# build / save / load
# ---------------------------------------------------------------------------

def _py(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def artifact_key(settings: Settings, embedder_kind: str, data: Banking77, live_sig: Optional[str] = None) -> str:
    sig = hashlib.sha1(("\n".join(data.train_texts[:200]) + f"|{len(data.train_texts)}").encode("utf-8")).hexdigest()[:10]
    payload = {
        "v": ARTIFACT_VERSION,
        "embedder": embedder_kind,
        "embed_model": settings.embed_model if embedder_kind == "fastembed" else "",
        "gbm": settings.gbm_backend,
        "seed": settings.seed,
        "target_retention": settings.target_retention,
        "cache_target_precision": settings.cache_target_precision,
        "tiers": [(t.name, t.profile, t.provider, t.model if t.provider != "sim" else "", t.price_in, t.price_out,
                   t.sim_output_tokens if t.provider == "sim" else 0) for t in settings.tiers],
        "live": live_sig, "shortlist_k": settings.shortlist_k if live_sig is not None else None,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__.split(".")[0],
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "data": sig,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _calibrate_cache_and_guards(settings: Settings, emb: np.ndarray, y: np.ndarray):
    """Semantic-cache threshold and out-of-domain guard, calibrated on the labelled training questions."""
    sim, nn_idx = nn_similarity(emb)
    match = y[nn_idx] == y
    cache_thr, curve = calibrate_cache_threshold(sim, match, settings.cache_target_precision)
    rng = np.random.RandomState(settings.seed)
    ref_idx = np.sort(rng.choice(len(emb), size=min(3000, len(emb)), replace=False))
    ref = np.ascontiguousarray(emb[ref_idx])
    ref_sim = nn_to_reference(emb, ref, ref_idx)
    ood_sim = float(np.percentile(ref_sim, 0.5))
    return cache_thr, curve, ref, ood_sim


def build_artifacts(settings: Settings, data: Banking77, embedder_kind: str,
                    preloaded: Optional[Any] = None) -> Artifacts:
    timings: Dict[str, float] = {}
    t_all = time.time()
    tiers = settings.tiers
    profiles = [t.profile for t in tiers]
    y = np.asarray(data.train_labels)

    t = time.time()
    embedder = preloaded or make_embedder(
        embedder_kind, data.train_texts, model_name=settings.embed_model, seed=settings.seed
    )
    emb = embedder.encode(data.train_texts)
    timings["embedder"] = time.time() - t
    log.info("embedder ready: %s (%d dims)", embedder.fingerprint, emb.shape[1])

    t = time.time()
    standins = train_standins(data.train_texts, data.train_labels, profiles, settings.seed)
    oof = oof_predictions(data.train_texts, data.train_labels, profiles, settings.seed, folds=4)
    timings["standins"] = time.time() - t
    correct = {p: (oof[p][0] == y) for p in profiles}
    log.info("stand-in tiers trained; out-of-fold accuracy: %s",
             {p: round(float(correct[p].mean()), 3) for p in profiles})

    t = time.time()
    cache_thr, curve, ref, ood_sim = _calibrate_cache_and_guards(settings, emb, y)
    timings["calibration"] = time.time() - t
    log.info("semantic cache threshold %.2f (target same-intent precision %.0f%%)",
             cache_thr, 100 * settings.cache_target_precision)

    t = time.time()
    conf_oof = {p: oof[p][1] for p in profiles}
    router, report = train_learned_router(
        tiers, data.train_texts, emb, correct, ref_emb=ref, ood_sim=ood_sim, backend=settings.gbm_backend,
        seed=settings.seed, target_retention=settings.target_retention, conf=conf_oof,
    )
    cascade_report = dict(report.get("cascade", {}))
    cascade_thr = dict(cascade_report.get("thresholds", {}))
    timings["router"] = time.time() - t
    log.info("router trained (%s backend): thresholds %s, expected accuracy %.3f at %.0f%% of frontier cost",
             report.get("backend"), {k: round(v, 3) for k, v in report["taus"].items()},
             report["expected_accuracy"], 100 * report["expected_relative_cost"])

    final_profile = tiers[-1].profile
    oos_conf = float(np.percentile(oof[final_profile][1], 1))
    escalation: Dict[str, float] = dict(cascade_thr)

    test_acc: Dict[str, float] = {}
    for p in profiles:
        pred, _ = standins[p].predict_batch(data.test_texts)
        test_acc[p] = float(np.mean(pred == np.asarray(data.test_labels)))

    meta = _py({
        "artifact_version": ARTIFACT_VERSION,
        "mode": "demo",
        "created_unix": time.time(),
        "embedder": embedder.fingerprint,
        "train_size": len(data.train_texts),
        "test_size": len(data.test_texts),
        "policy": {"cascade": "confidence", "source": "calibrated on simulated stand-in outcomes"},
        "standin_test_accuracy": test_acc,
        "standin_oof_accuracy": {p: float(correct[p].mean()) for p in profiles},
        "router": report,
        "cache_threshold": cache_thr,
        "cache_calibration": curve,
        "ood_similarity_threshold": ood_sim,
        "oos_confidence": oos_conf,
        "escalation_confidence": escalation,
        "cascade": cascade_report,
        "hybrid": report.get("hybrid", {}),
        "timings_s": {k: round(v, 2) for k, v in timings.items()} | {"total": round(time.time() - t_all, 2)},
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__},
    })
    log.info("artifacts built in %.1fs", time.time() - t_all)
    return Artifacts(embedder, standins, router, cache_thr, oos_conf, list(data.labels), meta,
                     guards=Guards(tiers, ref, ood_sim))


def recordings_signature(records: Dict[Any, Any]) -> str:
    rows = sorted((t, q, r.label or "", r.prompt_tokens, r.completion_tokens)
                  for (t, q), r in records.items() if r.ok and r.split == "train")
    return hashlib.sha1(json.dumps(rows).encode("utf-8")).hexdigest()[:10]


def build_live_artifacts(settings: Settings, data: Banking77, embedder_kind: str, preloaded: Optional[Any] = None,
                         records: Optional[Dict[Any, Any]] = None) -> Artifacts:
    """Artifacts for real providers. Always: embedder, cache threshold, guards. With enough real
    recordings: a router and a cascade policy learned from what the real models actually answered."""
    timings: Dict[str, float] = {}
    t_all = time.time()
    tiers = settings.tiers
    y = np.asarray(data.train_labels)

    t = time.time()
    embedder = preloaded or make_embedder(
        embedder_kind, data.train_texts, model_name=settings.embed_model, seed=settings.seed
    )
    emb = embedder.encode(data.train_texts)
    timings["embedder"] = time.time() - t
    log.info("embedder ready: %s (%d dims)", embedder.fingerprint, emb.shape[1])

    t = time.time()
    cache_thr, curve, ref, ood_sim = _calibrate_cache_and_guards(settings, emb, y)
    guards = Guards(tiers, ref, ood_sim)
    timings["calibration"] = time.time() - t

    task = IntentTask(data.labels, emb, data.train_labels, settings.shortlist_k)
    if records is None:
        records = RecordingStore(settings.recordings_dir).load(tiers, task.signature)
    train_ids = complete_qids(records, tiers, "train")
    test_ids = complete_qids(records, tiers, "test")
    rec_stats = tier_stats(records, tiers)

    router: Optional[LearnedRouter] = None
    router_report: Dict[str, Any] = {}
    policy: Dict[str, Any] = {"cascade": "off", "reason": f"only {len(train_ids)} complete train recordings "
                                                          f"(need {MIN_TRAIN_SAMPLES}); run `collect`, then `train`"}
    t = time.time()
    if len(train_ids) >= MIN_TRAIN_SAMPLES:
        idx = [int(q.split(":")[1]) for q in train_ids]
        recs = {tr.name: [records[(tr.name, q)] for q in train_ids] for tr in tiers}
        texts = [data.train_texts[i] for i in idx]
        correct = {tr.profile: np.array([r.correct for r in recs[tr.name]], dtype=bool) for tr in tiers}
        preds = {tr.profile: [r.label for r in recs[tr.name]] for tr in tiers}
        train_stats = tier_stats(records, tiers, "train")
        unit_costs = {tr.name: (train_stats[tr.name]["mean_prompt_tokens"] * tr.price_in
                                + train_stats[tr.name]["mean_completion_tokens"] * tr.price_out) / 1e6 for tr in tiers}
        unit_lat = {tr.name: train_stats[tr.name]["mean_latency_ms"] for tr in tiers}
        conf = None
        cheap = tiers[:-1]
        if cheap and all(all(r.confidence is not None for r in recs[tr.name]) for tr in cheap):
            conf = {tr.profile: np.array([r.confidence for r in recs[tr.name]], dtype=float) for tr in cheap}
        router, router_report = train_learned_router(
            tiers, texts, emb[idx], correct, ref_emb=ref, ood_sim=ood_sim, backend=settings.gbm_backend,
            seed=settings.seed, target_retention=settings.target_retention, conf=conf, unit_costs=unit_costs,
            unit_lat=unit_lat, small_data=len(train_ids) < 1500,
        )
        agreement = evaluate_agreement(preds, correct, tiers, unit_costs, unit_lat) if len(tiers) >= 3 else None
        policy = select_policy(router_report, agreement, float(correct[tiers[-1].profile].mean()),
                               unit_costs[tiers[-1].name], settings.target_retention)
        policy["source"] = f"learned from {len(train_ids)} real recorded answers per tier"
        log.info("router trained on %d real outcomes (%s); best verification policy: %s",
                 len(train_ids), router_report.get("model_kinds"), policy["cascade"])
    timings["router"] = time.time() - t

    probe = min(500, len(emb))
    recall = task.recall(emb[:probe], list(data.train_labels[:probe]), list(range(probe)))
    cascade = router_report.get("cascade", {}) if router_report else {}
    meta = _py({
        "artifact_version": ARTIFACT_VERSION,
        "mode": "live",
        "created_unix": time.time(),
        "embedder": embedder.fingerprint,
        "train_size": len(data.train_texts),
        "test_size": len(data.test_texts),
        "recordings": {"train_complete": len(train_ids), "test_complete": len(test_ids), "tier_stats": rec_stats},
        "router": router_report or None,
        "policy": policy,
        "cache_threshold": cache_thr,
        "cache_calibration": curve,
        "ood_similarity_threshold": ood_sim,
        "shortlist_k": settings.shortlist_k,
        "shortlist_recall": recall,
        "escalation_confidence": cascade.get("thresholds", {}),
        "cascade": cascade,
        "hybrid": router_report.get("hybrid", {}) if router_report else {},
        "timings_s": {k: round(v, 2) for k, v in timings.items()} | {"total": round(time.time() - t_all, 2)},
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__},
    })
    return Artifacts(embedder, {}, router, cache_thr, 0.0, list(data.labels), meta, guards=guards,
                     train_emb=emb, train_labels=list(data.train_labels))


def save_artifacts(art: Artifacts, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedder": art.embedder if getattr(art.embedder, "picklable", True) else None,
        "standins": art.standins, "router": art.router, "cache_threshold": art.cache_threshold,
        "oos_conf": art.oos_conf, "labels": art.labels, "meta": art.meta, "guards": art.guards,
        "train_emb": art.train_emb, "train_labels": art.train_labels,
    }
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".part")
    os.close(fd)
    try:
        joblib.dump(payload, tmp, compress=0)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    path.with_suffix(".json").write_text(json.dumps(art.meta, indent=2), encoding="utf-8")


def load_artifacts(path: Path, preloaded: Optional[Any], settings: Settings, embedder_kind: str) -> Artifacts:
    payload = joblib.load(path)
    embedder = payload["embedder"] or preloaded
    if embedder is None:
        embedder = make_embedder(embedder_kind, None, model_name=settings.embed_model)
    meta = payload["meta"]
    if embedder.fingerprint != meta["embedder"]:
        raise ValueError(f"embedder changed ({meta['embedder']} -> {embedder.fingerprint})")
    return Artifacts(embedder, payload["standins"], payload["router"], float(payload["cache_threshold"]),
                     float(payload["oos_conf"]), list(payload["labels"]), meta, guards=payload.get("guards"),
                     train_emb=payload.get("train_emb"), train_labels=payload.get("train_labels"))


def load_or_train(settings: Settings, data: Optional[Banking77] = None, force: bool = False) -> Artifacts:
    """Load cached artifacts for these settings, or build them (self-healing on any load problem).

    Simulated tiers build from stand-in classifiers; real tiers build from recorded real answers
    (and work without any, using a heuristic router, until you run ``collect``)."""
    data = data or load_banking77(settings.data_dir)
    kind, preloaded = resolve_embedder(settings.embedder, settings.embed_model)
    live = not settings.all_sim
    records = None
    live_sig = None
    if live:
        psig = IntentTask(data.labels, None, None, settings.shortlist_k).signature
        records = RecordingStore(settings.recordings_dir).load(settings.tiers, psig)
        live_sig = recordings_signature(records)
    key = artifact_key(settings, kind, data, live_sig)
    path = Path(settings.artifacts_dir) / f"artifacts-{key}.joblib"
    if path.is_file() and not force:
        try:
            art = load_artifacts(path, preloaded, settings, kind)
            log.info("loaded artifacts %s", path.name)
            return art
        except Exception as exc:
            log.warning("could not load %s (%s: %s); rebuilding", path.name, type(exc).__name__, exc)
    log.info("building artifacts (first run takes about a minute on one CPU core)...")
    if live:
        art = build_live_artifacts(settings, data, kind, preloaded, records)
    else:
        art = build_artifacts(settings, data, kind, preloaded)
    try:
        save_artifacts(art, path)
        log.info("saved artifacts to %s", path)
    except OSError as exc:
        log.warning("could not save artifacts (%s); continuing in memory", exc)
    return art
