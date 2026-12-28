"""Complexity routing.

Three routers share one interface ``route(text, emb) -> RouteDecision``:

* ``StaticRouter``    : always the cheapest or always the most capable tier (baselines).
* ``HeuristicRouter`` : zero-training complexity score (length, reasoning words, code, math).
* ``LearnedRouter``   : gradient-boosted classifiers (LightGBM, or scikit-learn's equivalent)
                        predicting P(tier answers correctly) from text + embedding features,
                        with thresholds calibrated to keep a target share of frontier quality.
                        Two safety guards escalate to a stronger tier: a heuristic complexity
                        guard and an out-of-domain guard (never trust a router on inputs that
                        look unlike its training data).
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import TierConfig

log = logging.getLogger("finops.router")

# ---------------------------------------------------------------------------
# text features
# ---------------------------------------------------------------------------

_REASONING = re.compile(
    r"\b(why|explain|compare|contrast|analy[sz]e|analysis|evaluate|justify|derive|prove|optimi[sz]e|"
    r"design|architect\w*|trade-?offs?|pros and cons|step[- ]by[- ]step|summari[sz]e|critique|"
    r"implement|refactor|debug|algorithm|strategy|reason\w*)\b",
    re.I,
)
_CODE = re.compile(
    r"```|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bimport\s+\w+|#include|\bselect\b[\s\S]{0,80}\bfrom\b|=>|</?[a-z]+>|\{\s*\"",
    re.I,
)
_MATH = re.compile(
    r"\d+\s*[\+\-\*/\^=]\s*\d+|\b(integral|derivative|equation|theorem|probability|matrix|eigen\w*|calculus)\b",
    re.I,
)
_LIST = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+")
_SENT = re.compile(r"[.!?]+(?:\s|$)")

FEATURE_NAMES = [
    "log_chars", "log_words", "sentences", "question_marks", "digit_ratio", "upper_ratio",
    "avg_word_len", "unique_ratio", "reasoning_kw", "has_code", "has_math", "list_items",
    "newlines", "commas",
]


def _counts(text: str) -> Dict[str, float]:
    t = text.strip()
    words = t.split()
    nw = len(words)
    nc = len(t)
    return {
        "chars": nc,
        "words": nw,
        "sentences": max(1, len(_SENT.findall(t))),
        "question_marks": t.count("?"),
        "digit_ratio": (sum(c.isdigit() for c in t) / nc) if nc else 0.0,
        "upper_ratio": (sum(c.isupper() for c in t) / nc) if nc else 0.0,
        "avg_word_len": (sum(len(w) for w in words) / nw) if nw else 0.0,
        "unique_ratio": (len({w.lower() for w in words}) / nw) if nw else 0.0,
        "reasoning": len(_REASONING.findall(t)),
        "code": 1.0 if _CODE.search(t) else 0.0,
        "math": 1.0 if _MATH.search(t) else 0.0,
        "lists": len(_LIST.findall(t)),
        "newlines": t.count("\n"),
        "commas": t.count(","),
    }


def heuristic_features(text: str) -> List[float]:
    c = _counts(text)
    return [
        math.log1p(c["chars"]), math.log1p(c["words"]), c["sentences"], c["question_marks"],
        c["digit_ratio"], c["upper_ratio"], c["avg_word_len"], c["unique_ratio"], c["reasoning"],
        c["code"], c["math"], c["lists"], c["newlines"], c["commas"],
    ]


def heuristic_complexity(text: str) -> float:
    """Complexity score in [0, 1]; ~0.1 for a one-line FAQ question, >0.7 for code or multi-step reasoning."""
    c = _counts(text)
    z = (
        -2.5
        + 0.03 * c["words"]
        + 0.9 * c["reasoning"]
        + 1.6 * c["code"]
        + 1.0 * c["math"]
        + 0.25 * (c["sentences"] - 1)
        + 0.2 * c["lists"]
        + 0.15 * c["newlines"]
    )
    return 1.0 / (1.0 + math.exp(-z))


def build_router_features(texts: Sequence[str], embs: np.ndarray, pca: Any) -> np.ndarray:
    h = np.asarray([heuristic_features(t) for t in texts], dtype=np.float32)
    z = pca.transform(np.asarray(embs, dtype=np.float32)).astype(np.float32)
    return np.hstack([h, z])


# ---------------------------------------------------------------------------
# decisions + simple routers
# ---------------------------------------------------------------------------

@dataclass
class RouteDecision:
    tier: str
    score: Optional[float] = None
    reason: str = ""
    probs: Dict[str, float] = field(default_factory=dict)
    guard: Optional[str] = None  # "heuristic" | "ood" when a safety guard overrode the model


class StaticRouter:
    def __init__(self, tiers: List[TierConfig], which: str):
        if which not in ("frontier", "cheapest"):
            raise ValueError("which must be 'frontier' or 'cheapest'")
        self.tiers = tiers
        self.which = which
        self.name = which

    def route(self, text: str, emb: Optional[np.ndarray] = None, **_: Any) -> RouteDecision:
        tier = self.tiers[-1] if self.which == "frontier" else self.tiers[0]
        return RouteDecision(tier=tier.name, reason=f"static: always {self.which}")


class HeuristicRouter:
    name = "heuristic"

    def __init__(self, tiers: List[TierConfig], cuts: Optional[List[float]] = None):
        self.tiers = tiers
        n = len(tiers)
        if cuts is None:
            cuts = {1: [], 2: [0.5], 3: [0.35, 0.6]}.get(n) or [(i + 1) / n for i in range(n - 1)]
        self.cuts = list(cuts)

    def tier_index(self, score: float) -> int:
        return sum(1 for c in self.cuts if score >= c)

    def route(self, text: str, emb: Optional[np.ndarray] = None, **_: Any) -> RouteDecision:
        score = heuristic_complexity(text)
        idx = self.tier_index(score)
        return RouteDecision(
            tier=self.tiers[idx].name, score=score, reason=f"heuristic: complexity={score:.2f}"
        )


# ---------------------------------------------------------------------------
# learned router
# ---------------------------------------------------------------------------

class ConstModel:
    """Stand-in for a GBM when its target has a single class (tiny datasets)."""

    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile([1.0 - self.p, self.p], (len(X), 1))


_LGBM_NOTICE_SHOWN = False


def make_gbm(backend: str, seed: int, small: bool = False) -> Tuple[str, Any]:
    """LightGBM when available (auto/lightgbm), otherwise scikit-learn's histogram GBM.
    ``small=True`` gives a much more heavily regularised model for a few hundred training rows."""
    if backend in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb  # may raise ImportError or OSError (missing libomp on macOS)

            if small:
                est = lgb.LGBMClassifier(
                    n_estimators=80, learning_rate=0.05, num_leaves=4, min_child_samples=8,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
                    random_state=seed, n_jobs=1, verbosity=-1,
                )
            else:
                est = lgb.LGBMClassifier(
                    n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=seed, n_jobs=1, verbosity=-1,
                )
            return "lightgbm", est
        except Exception as exc:
            if backend == "lightgbm":
                raise
            global _LGBM_NOTICE_SHOWN
            if not _LGBM_NOTICE_SHOWN:
                _LGBM_NOTICE_SHOWN = True
                log.info("LightGBM unavailable (%s); using scikit-learn HistGradientBoosting", exc)
    from sklearn.ensemble import HistGradientBoostingClassifier

    if small:
        return "sklearn", HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.08, max_leaf_nodes=4, min_samples_leaf=8,
            l2_regularization=3.0, early_stopping=False, random_state=seed,
        )
    return "sklearn", HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    )


def make_logreg(seed: int) -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, random_state=seed))


def fit_proba_model(X: np.ndarray, y: np.ndarray, backend: str, seed: int, cv: int = 3,
                    small_data: bool = False) -> Tuple[Any, np.ndarray, str, str]:
    """Fit P(correct | features) and return (model, out-of-fold probabilities, kind, backend).

    With ``small_data`` (a few hundred real recordings) a heavily regularised GBM competes with a
    logistic regression and the one with the lower out-of-fold log-loss wins.
    """
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < cv:
        p = float(y.mean())
        return ConstModel(p), np.full(len(y), p), "const", "none"
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    candidates: List[Tuple[str, str, Any]] = []
    used_backend, est = make_gbm(backend, seed, small=small_data)
    candidates.append(("gbm", used_backend, est))
    if small_data:
        candidates.append(("logreg", "sklearn", make_logreg(seed)))
    best: Optional[Tuple[float, str, str, Any, np.ndarray]] = None
    for kind, be, model in candidates:
        oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
        loss = float(log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6), labels=[0, 1]))
        if best is None or loss < best[0]:
            best = (loss, kind, be, model, oof)
    assert best is not None
    _, kind, be, model, oof = best
    if kind == "gbm":
        be, model = make_gbm(backend, seed, small=small_data)  # fresh estimator for the final fit
    else:
        model = make_logreg(seed)
    model.fit(X, y)
    return model, oof, kind, be


def expected_unit_cost(tier: TierConfig, in_tokens: int = 60) -> float:
    """Approximate USD cost of one request on this tier (used only for threshold calibration)."""
    return (tier.price_in * in_tokens + tier.price_out * tier.sim_output_tokens) / 1e6


def evaluate_policy(
    p: Dict[str, np.ndarray], correct: Dict[str, np.ndarray], tiers: List[TierConfig],
    unit_costs: Dict[str, float], taus: Dict[str, float],
) -> Tuple[float, float, Dict[str, float]]:
    """Accuracy, mean unit cost and per-tier traffic share of a threshold policy (vectorised)."""
    final = tiers[-1]
    n = len(correct[final.profile])
    chosen = np.asarray(correct[final.profile], dtype=bool).copy()
    cost = np.full(n, unit_costs[final.name], dtype=np.float64)
    decided = np.zeros(n, dtype=bool)
    shares: Dict[str, float] = {}
    for t in tiers[:-1]:
        take = (~decided) & (p[t.profile] >= taus.get(t.profile, 1.01))
        chosen[take] = np.asarray(correct[t.profile], dtype=bool)[take]
        cost[take] = unit_costs[t.name]
        shares[t.name] = float(take.mean())
        decided |= take
    shares[final.name] = float((~decided).mean())
    return float(chosen.mean()), float(cost.mean()), shares


def calibrate_taus(
    p: Dict[str, np.ndarray], correct: Dict[str, np.ndarray], tiers: List[TierConfig],
    unit_costs: Dict[str, float], target_retention: float,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Cheapest thresholds whose (out-of-fold) accuracy stays >= target_retention x frontier accuracy."""
    cheap, final = tiers[:-1], tiers[-1]
    acc_final = float(np.mean(correct[final.profile]))
    goal = target_retention * acc_final
    base_cost = unit_costs[final.name]
    if not cheap:
        return {}, {"frontier_accuracy": acc_final, "goal": goal, "expected_accuracy": acc_final,
                    "expected_relative_cost": 1.0, "shares": {final.name: 1.0}, "feasible": True}

    grid = [0.0, 0.1, 0.2] + [float(x) for x in np.round(np.linspace(0.3, 0.99, 36), 3)] + [1.01]
    best: Optional[Tuple[Tuple[float, float], Dict[str, float], float, float, Dict[str, float]]] = None

    def consider(taus: Dict[str, float]) -> None:
        nonlocal best
        acc, cost, shares = evaluate_policy(p, correct, tiers, unit_costs, taus)
        if acc + 1e-12 >= goal:
            key = (cost, -acc)
            if best is None or key < best[0]:
                best = (key, dict(taus), acc, cost, shares)

    if len(cheap) == 1:
        for a in grid:
            consider({cheap[0].profile: a})
    elif len(cheap) == 2:
        for a in grid:
            for b in grid:
                consider({cheap[0].profile: a, cheap[1].profile: b})
    else:
        for a in grid:
            consider({t.profile: a for t in cheap})

    feasible = best is not None
    if best is None:
        taus = {t.profile: 1.01 for t in cheap}
        acc, cost, shares = evaluate_policy(p, correct, tiers, unit_costs, taus)
    else:
        _, taus, acc, cost, shares = best
    report = {
        "frontier_accuracy": acc_final, "goal": goal, "expected_accuracy": acc,
        "expected_relative_cost": cost / base_cost if base_cost > 0 else 1.0,
        "shares": shares, "feasible": feasible,
    }
    return taus, report


def evaluate_cascade(
    conf: Dict[str, np.ndarray], correct: Dict[str, np.ndarray], tiers: List[TierConfig],
    unit_costs: Dict[str, float], thresholds: Dict[str, float],
) -> Tuple[float, float, Dict[str, float]]:
    """Accuracy, mean cost and answer share of a pure confidence cascade starting at the first tier.

    A tier's answer is accepted when its confidence >= its threshold, otherwise the request is
    escalated (and the failed call is still paid for). The last tier always accepts.
    """
    final = tiers[-1]
    n = len(correct[final.profile])
    reach = np.ones(n, dtype=bool)
    chosen = np.zeros(n, dtype=bool)
    cost = np.zeros(n, dtype=np.float64)
    shares: Dict[str, float] = {}
    for t in tiers[:-1]:
        cost[reach] += unit_costs[t.name]
        accept = reach & (conf[t.profile] >= thresholds.get(t.profile, 1.01))
        chosen[accept] = np.asarray(correct[t.profile], dtype=bool)[accept]
        shares[t.name] = float(accept.mean())
        reach = reach & ~accept
    cost[reach] += unit_costs[final.name]
    chosen[reach] = np.asarray(correct[final.profile], dtype=bool)[reach]
    shares[final.name] = float(reach.mean())
    return float(chosen.mean()), float(cost.mean()), shares


def calibrate_cascade(
    conf: Dict[str, np.ndarray], correct: Dict[str, np.ndarray], tiers: List[TierConfig],
    unit_costs: Dict[str, float], target_retention: float,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Cheapest confidence thresholds whose out-of-fold accuracy stays >= target x frontier accuracy."""
    cheap, final = tiers[:-1], tiers[-1]
    acc_final = float(np.mean(correct[final.profile]))
    goal = target_retention * acc_final
    base_cost = unit_costs[final.name]
    if not cheap:
        return {}, {"expected_accuracy": acc_final, "expected_relative_cost": 1.0, "feasible": True}
    grid = [float(x) for x in np.round(np.linspace(0.0, 1.0, 41), 3)] + [1.01]
    best: Optional[Tuple[Tuple[float, float], Dict[str, float], float, float, Dict[str, float]]] = None

    def consider(th: Dict[str, float]) -> None:
        nonlocal best
        acc, cost, shares = evaluate_cascade(conf, correct, tiers, unit_costs, th)
        if acc + 1e-12 >= goal:
            key = (cost, -acc)
            if best is None or key < best[0]:
                best = (key, dict(th), acc, cost, shares)

    if len(cheap) == 1:
        for a in grid:
            consider({cheap[0].profile: a})
    elif len(cheap) == 2:
        for a in grid:
            for b in grid:
                consider({cheap[0].profile: a, cheap[1].profile: b})
    else:
        for a in grid:
            consider({t.profile: a for t in cheap})
    feasible = best is not None
    if best is None:
        th = {t.profile: 1.01 for t in cheap}
        acc, cost, shares = evaluate_cascade(conf, correct, tiers, unit_costs, th)
    else:
        _, th, acc, cost, shares = best
    # thresholds above 1.0 mean "never accept": store them as 1.0 (the gateway clamps to [0, 1])
    clean = {k: min(1.0, v) for k, v in th.items()}
    return clean, {
        "expected_accuracy": acc, "expected_relative_cost": cost / base_cost if base_cost > 0 else 1.0,
        "shares": shares, "feasible": feasible, "goal": goal,
    }


def expected_unit_latency(tier: TierConfig) -> float:
    """Approximate latency (ms) of one call on this tier (only used to break cost ties)."""
    return tier.sim_latency_base_ms + tier.sim_output_tokens * tier.sim_latency_per_token_ms


def evaluate_hybrid(
    p: Dict[str, np.ndarray], conf: Dict[str, np.ndarray], correct: Dict[str, np.ndarray],
    tiers: List[TierConfig], unit_costs: Dict[str, float], starts: Dict[str, float],
    thresholds: Dict[str, float], unit_lat: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Router + cascade. The router picks the *starting* tier (first tier with P(correct) >= start
    threshold); the cascade then escalates on low confidence. Returns accuracy, mean cost,
    mean latency (ms, model-based) and the share of requests answered by each tier."""
    final = tiers[-1]
    K = len(tiers)
    n = len(correct[final.profile])
    start = np.full(n, K - 1)
    undecided = np.ones(n, dtype=bool)
    for k, t in enumerate(tiers[:-1]):
        take = undecided & (p[t.profile] >= starts.get(t.profile, 0.0))
        start[take] = k
        undecided &= ~take
    active = np.zeros(n, dtype=bool)
    chosen = np.zeros(n, dtype=bool)
    cost = np.zeros(n, dtype=np.float64)
    lat = np.zeros(n, dtype=np.float64)
    shares: Dict[str, float] = {}
    for k, t in enumerate(tiers):
        active |= (start == k)
        cost[active] += unit_costs[t.name]
        lat[active] += (unit_lat or {}).get(t.name, expected_unit_latency(t))
        if k < K - 1:
            accept = active & (conf[t.profile] >= thresholds.get(t.profile, 1.01))
            chosen[accept] = np.asarray(correct[t.profile], dtype=bool)[accept]
            shares[t.name] = float(accept.mean())
            active &= ~accept
        else:
            chosen[active] = np.asarray(correct[t.profile], dtype=bool)[active]
            shares[t.name] = float(active.mean())
    return float(chosen.mean()), float(cost.mean()), float(lat.mean()), shares


def calibrate_hybrid(
    p: Dict[str, np.ndarray], conf: Dict[str, np.ndarray], correct: Dict[str, np.ndarray],
    tiers: List[TierConfig], unit_costs: Dict[str, float], thresholds: Dict[str, float],
    target_retention: float, unit_lat: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Start-tier thresholds that minimise cost (then latency) while keeping the quality target,
    given fixed cascade thresholds. A threshold of 0 means 'always start at this tier'."""
    cheap, final = tiers[:-1], tiers[-1]
    acc_final = float(np.mean(correct[final.profile]))
    goal = target_retention * acc_final
    base_cost = unit_costs[final.name]
    if not cheap:
        return {}, {"expected_accuracy": acc_final, "expected_relative_cost": 1.0, "feasible": True}
    grid = [float(x) for x in np.round(np.linspace(0.0, 0.6, 13), 3)]
    best: Optional[Tuple[Tuple[float, float], Dict[str, float], float, float, float, Dict[str, float]]] = None

    def consider(starts: Dict[str, float]) -> None:
        nonlocal best
        acc, cost, lat, shares = evaluate_hybrid(p, conf, correct, tiers, unit_costs, starts, thresholds, unit_lat)
        if acc + 1e-12 >= goal:
            key = (round(cost / base_cost, 3) if base_cost > 0 else cost, lat)
            if best is None or key < best[0]:
                best = (key, dict(starts), acc, cost, lat, shares)

    if len(cheap) == 1:
        for a in grid:
            consider({cheap[0].profile: a})
    elif len(cheap) == 2:
        for a in grid:
            for b in grid:
                consider({cheap[0].profile: a, cheap[1].profile: b})
    else:
        for a in grid:
            consider({t.profile: a for t in cheap})
    feasible = best is not None
    if best is None:  # fall back to a pure cascade from the first tier
        starts = {t.profile: 0.0 for t in cheap}
        acc, cost, lat, shares = evaluate_hybrid(p, conf, correct, tiers, unit_costs, starts, thresholds, unit_lat)
    else:
        _, starts, acc, cost, lat, shares = best
    return starts, {
        "expected_accuracy": acc, "expected_relative_cost": cost / base_cost if base_cost > 0 else 1.0,
        "expected_latency_ms": lat, "shares": shares, "feasible": feasible, "goal": goal,
    }


def evaluate_agreement(
    pred: Dict[str, Sequence[Optional[str]]], correct: Dict[str, np.ndarray], tiers: List[TierConfig],
    unit_costs: Dict[str, float], unit_lat: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Agreement cascade: ask the cheapest tier, then the next one; accept an answer when it matches the
    previous tier's answer, otherwise keep escalating. The top tier always accepts.

    Needs no confidence signal from the provider, only the answers themselves (an unparseable answer
    never agrees with anything). Returns accuracy, mean cost, mean latency and answer shares.
    """
    K = len(tiers)
    n = len(correct[tiers[-1].profile])
    valid = {t.profile: np.array([x is not None for x in pred[t.profile]], dtype=bool) for t in tiers}
    arr = {t.profile: np.array([x if x is not None else "" for x in pred[t.profile]], dtype=object) for t in tiers}
    active = np.ones(n, dtype=bool)
    chosen = np.zeros(n, dtype=bool)
    cost = np.zeros(n, dtype=np.float64)
    lat = np.zeros(n, dtype=np.float64)
    shares: Dict[str, float] = {}
    for k, t in enumerate(tiers):
        cost[active] += unit_costs[t.name]
        lat[active] += (unit_lat or {}).get(t.name, expected_unit_latency(t))
        if k == K - 1:
            chosen[active] = np.asarray(correct[t.profile], dtype=bool)[active]
            shares[t.name] = float(active.mean())
            break
        if k == 0:
            shares[t.name] = 0.0  # a lone answer cannot be verified
            continue
        prev = tiers[k - 1].profile
        accept = active & valid[t.profile] & valid[prev] & (arr[t.profile] == arr[prev])
        chosen[accept] = np.asarray(correct[t.profile], dtype=bool)[accept]
        shares[t.name] = float(accept.mean())
        active = active & ~accept
    return float(chosen.mean()), float(cost.mean()), float(lat.mean()), shares


def select_policy(
    router_report: Dict[str, Any], agreement: Optional[Tuple[float, float, float, Dict[str, float]]],
    acc_final: float, base_cost: float, target_retention: float,
) -> Dict[str, Any]:
    """Pick the cheapest policy that keeps the quality target, judged on real recorded outcomes.

    Candidates: ``off`` (router only), ``confidence`` (router start + confidence cascade, needs a
    provider confidence such as logprobs) and ``agreement`` (needs three tiers).
    """
    goal = target_retention * acc_final
    cands: Dict[str, Dict[str, Any]] = {
        "off": {"expected_accuracy": router_report["expected_accuracy"],
                "expected_relative_cost": router_report["expected_relative_cost"], "latency_ms": None},
    }
    hyb = router_report.get("hybrid")
    if hyb:
        cands["confidence"] = {"expected_accuracy": hyb["expected_accuracy"],
                               "expected_relative_cost": hyb["expected_relative_cost"],
                               "latency_ms": hyb.get("expected_latency_ms")}
    if agreement is not None:
        acc, cost, lat, _ = agreement
        cands["agreement"] = {"expected_accuracy": acc, "expected_relative_cost": cost / base_cost if base_cost > 0 else 1.0,
                              "latency_ms": lat}
    feasible = {k: v for k, v in cands.items() if v["expected_accuracy"] + 1e-12 >= goal}
    pool = feasible or {"off": cands["off"]}
    best = min(pool, key=lambda k: (round(pool[k]["expected_relative_cost"], 3), pool[k]["latency_ms"] or 0.0))
    return {"cascade": best, "goal": goal, "candidates": cands, "feasible": sorted(feasible)}


class Guards:
    """Safety checks that need no trained model: prompt complexity and out-of-domain similarity."""

    def __init__(self, tiers: List[TierConfig], ref_emb: Optional[np.ndarray], ood_sim: float):
        self.heuristic = HeuristicRouter(tiers)
        self.ref_emb = ref_emb
        self.ood_sim = float(ood_sim)

    def check(self, text: str, emb: Optional[np.ndarray], use_heuristic: bool = True,
              use_ood: bool = True) -> Optional[Tuple[str, str]]:
        """Return (guard name, reason) when the request should go straight to the top tier."""
        if use_heuristic:
            c = heuristic_complexity(text)
            if self.heuristic.tier_index(c) > 0:
                return "heuristic", f"guard: prompt complexity {c:.2f} needs a stronger tier"
        if use_ood and emb is not None and self.ref_emb is not None and len(self.ref_emb):
            fam = float(np.max(self.ref_emb @ np.asarray(emb, dtype=np.float32)))
            if fam < self.ood_sim:
                return "ood", f"guard: unfamiliar input (similarity {fam:.2f} < {self.ood_sim:.2f})"
        return None


class LearnedRouter:
    name = "learned"

    def __init__(
        self,
        tiers: List[TierConfig],
        models: Dict[str, Any],
        pca: Any,
        taus: Dict[str, float],
        ref_emb: Optional[np.ndarray],
        ood_sim: float,
        oof: Optional[Dict[str, Any]] = None,
        unit_costs: Optional[Dict[str, float]] = None,
        backend: str = "sklearn",
        taus_cascade: Optional[Dict[str, float]] = None,
    ):
        self.tiers = tiers
        self.models = models
        self.pca = pca
        self.taus = dict(taus)  # accept thresholds (used when the cascade is off)
        self.taus_cascade = dict(taus_cascade) if taus_cascade is not None else {}  # start thresholds
        self.ref_emb = ref_emb
        self.ood_sim = float(ood_sim)
        self.oof = oof or {}
        self.unit_costs = unit_costs or {t.name: expected_unit_cost(t) for t in tiers}
        self.backend = backend
        self._heuristic = HeuristicRouter(tiers)
        self._prep()

    def _prep(self) -> None:
        """Pre-compute the PCA projection so single-request inference avoids sklearn call overhead."""
        self._pca_mean = np.asarray(self.pca.mean_, dtype=np.float32)
        self._pca_comp = np.ascontiguousarray(np.asarray(self.pca.components_, dtype=np.float32).T)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "_pca_mean" not in self.__dict__:
            self._prep()

    # -- inference ---------------------------------------------------------
    def features_one(self, text: str, emb: np.ndarray) -> np.ndarray:
        h = np.asarray(heuristic_features(text), dtype=np.float32)
        z = (np.asarray(emb, dtype=np.float32) - self._pca_mean) @ self._pca_comp
        return np.concatenate([h, z])[None, :]

    @staticmethod
    def _p1(model: Any, x: np.ndarray) -> float:
        booster = getattr(model, "booster_", None)  # LightGBM: skip the slow sklearn wrapper
        if booster is not None:
            return float(booster.predict(x)[0])
        return float(model.predict_proba(x)[0, 1])

    def proba(self, text: str, emb: np.ndarray) -> Dict[str, float]:
        x = self.features_one(text, emb)
        out: Dict[str, float] = {}
        for t in self.tiers[:-1]:
            model = self.models.get(t.profile)
            if model is not None:
                out[t.profile] = self._p1(model, x)
        return out

    def route(
        self, text: str, emb: np.ndarray, taus: Optional[Dict[str, float]] = None,
        use_heuristic_guard: bool = True, use_ood_guard: bool = True, cascade: bool = False, **_: Any,
    ) -> RouteDecision:
        base = self.taus_cascade if (cascade and self.taus_cascade) else self.taus
        eff = {**base, **(taus or {})}
        probs = self.proba(text, emb)
        last = len(self.tiers) - 1
        idx, reason, guard = last, "learned: no cheaper tier is confident enough", None
        for i, t in enumerate(self.tiers[:-1]):
            p = probs.get(t.profile)
            tau = eff.get(t.profile, 1.01)
            if p is not None and p >= tau:
                idx = i
                reason = (f"learned: P({t.name} correct)={p:.2f} >= {'start' if cascade else 'accept'} "
                          f"threshold {tau:.2f}")
                break
        if use_heuristic_guard:
            c = heuristic_complexity(text)
            h_idx = self._heuristic.tier_index(c)
            if h_idx > idx:
                idx, reason, guard = h_idx, f"guard: prompt complexity {c:.2f} needs a stronger tier", "heuristic"
        if use_ood_guard and self.ref_emb is not None and len(self.ref_emb):
            fam = float(np.max(self.ref_emb @ np.asarray(emb, dtype=np.float32)))
            if fam < self.ood_sim and idx != last:
                idx, reason, guard = (
                    last, f"guard: unfamiliar input (similarity {fam:.2f} < {self.ood_sim:.2f})", "ood"
                )
        first = next((t.profile for t in self.tiers[:-1] if t.profile in probs), None)
        return RouteDecision(
            tier=self.tiers[idx].name, score=probs.get(first) if first else None,
            reason=reason, probs=probs, guard=guard,
        )

    # -- calibration -------------------------------------------------------
    def recalibrate(self, target_retention: float) -> Dict[str, Any]:
        """Re-pick routing, cascade and start thresholds from stored out-of-fold data
        (no retraining needed)."""
        if not self.oof:
            raise RuntimeError("this router has no stored out-of-fold data to calibrate on")
        taus, report = calibrate_taus(
            self.oof["p"], self.oof["correct"], self.tiers, self.unit_costs, target_retention
        )
        self.taus = taus
        report["taus"] = dict(taus)
        report["target_retention"] = target_retention
        if self.oof.get("conf"):
            cas, cas_report = calibrate_cascade(
                self.oof["conf"], self.oof["correct"], self.tiers, self.unit_costs, target_retention
            )
            cas_report["thresholds"] = dict(cas)
            starts, hyb_report = calibrate_hybrid(
                self.oof["p"], self.oof["conf"], self.oof["correct"], self.tiers, self.unit_costs, cas,
                target_retention,
            )
            hyb_report["start_thresholds"] = dict(starts)
            self.taus_cascade = starts
            report["cascade"] = cas_report
            report["hybrid"] = hyb_report
        return report


def train_learned_router(
    tiers: List[TierConfig],
    texts: Sequence[str],
    embs: np.ndarray,
    correct: Dict[str, np.ndarray],
    ref_emb: np.ndarray,
    ood_sim: float,
    backend: str = "auto",
    seed: int = 42,
    target_retention: float = 0.98,
    cv: int = 3,
    conf: Optional[Dict[str, np.ndarray]] = None,
    unit_costs: Optional[Dict[str, float]] = None,
    unit_lat: Optional[Dict[str, float]] = None,
    small_data: bool = False,
) -> Tuple[LearnedRouter, Dict[str, Any]]:
    """Fit one probability model per non-final tier on out-of-fold correctness labels, then calibrate.

    ``unit_costs`` / ``unit_lat`` default to the configured simulation profile; the real-data pipeline
    passes the measured averages instead.
    """
    from sklearn.decomposition import PCA

    n_comp = min(48 if not small_data else 16, embs.shape[1], max(2, len(texts) - 1))
    pca = PCA(n_components=n_comp, random_state=seed).fit(embs)
    X = build_router_features(texts, embs, pca)
    models: Dict[str, Any] = {}
    oof_p: Dict[str, np.ndarray] = {}
    used_backend = "sklearn"
    kinds: Dict[str, str] = {}
    for t in tiers[:-1]:
        y = np.asarray(correct[t.profile]).astype(int)
        model, oof, kind, be = fit_proba_model(X, y, backend, seed, cv=cv, small_data=small_data)
        models[t.profile], oof_p[t.profile], kinds[t.profile] = model, oof, kind
        if be != "none":
            used_backend = be

    unit_costs = unit_costs or {t.name: expected_unit_cost(t) for t in tiers}
    corr_bool = {k: np.asarray(v, dtype=bool) for k, v in correct.items()}
    taus, report = calibrate_taus(oof_p, corr_bool, tiers, unit_costs, target_retention)
    report["taus"] = dict(taus)
    report["target_retention"] = target_retention
    report["backend"] = used_backend
    report["model_kinds"] = kinds
    taus_cascade: Dict[str, float] = {}
    if conf:
        cas, cas_report = calibrate_cascade(conf, corr_bool, tiers, unit_costs, target_retention)
        cas_report["thresholds"] = dict(cas)
        taus_cascade, hyb_report = calibrate_hybrid(oof_p, conf, corr_bool, tiers, unit_costs, cas, target_retention,
                                                    unit_lat)
        hyb_report["start_thresholds"] = dict(taus_cascade)
        report["cascade"] = cas_report
        report["hybrid"] = hyb_report
    router = LearnedRouter(
        tiers, models, pca, taus, ref_emb, ood_sim,
        oof={"p": oof_p, "correct": corr_bool, "conf": conf or {}}, unit_costs=unit_costs,
        backend=used_backend, taus_cascade=taus_cascade,
    )
    return router, report
