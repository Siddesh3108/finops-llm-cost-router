"""Zero-cost stand-ins for cheap vs frontier LLMs.

Each capability profile is a *real* intent classifier trained on a different amount of
Banking77 data with a different model class, so their accuracy gap is measured, not assumed:

    fast      Multinomial Naive Bayes, unigrams, 15% of the training data     (~72% accuracy)
    balanced  SGD logistic regression, word 1-2 grams, 30% of the data        (~83% accuracy)
    frontier  SGD logistic regression, word + char n-grams, 100% of the data  (~91% accuracy)

``SimulatedProvider`` wraps one of them behind the same interface as a live LLM and
adds token counts and a latency model, so the gateway cannot tell the difference.
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

from .config import TierConfig
from .providers import ProviderError, ProviderResult, estimate_tokens, last_user_text, message_text

PROFILE_FRACTION = {"fast": 0.15, "balanced": 0.30, "frontier": 1.0}


class WordCharVectorizer:
    """Word 1-2 grams + character 3-5 grams TF-IDF (top-level class so it pickles)."""

    def __init__(self) -> None:
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, dtype=np.float32)

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        texts = list(texts)
        xw = self.word.fit_transform(texts)
        try:
            xc = self.char.fit_transform(texts)
        except ValueError:  # empty vocabulary on tiny corpora
            self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1, dtype=np.float32)
            xc = self.char.fit_transform(texts)
        return sparse.hstack([xw, xc]).tocsr()

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        texts = list(texts)
        return sparse.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


def _make_pipeline(profile: str, seed: int) -> Tuple[Any, Any]:
    if profile == "fast":
        return TfidfVectorizer(strip_accents="unicode", dtype=np.float32), MultinomialNB(alpha=0.1)
    if profile == "balanced":
        return (
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", dtype=np.float32),
            SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=25, tol=None, random_state=seed),
        )
    if profile == "frontier":
        return (
            WordCharVectorizer(),
            SGDClassifier(loss="log_loss", alpha=5e-6, max_iter=15, tol=None, random_state=seed),
        )
    raise ValueError(f"unknown profile '{profile}'")


def stratified_subsample(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    if frac >= 1.0:
        return np.arange(len(y))
    rng = np.random.RandomState(seed)
    chosen: List[int] = []
    for cls in np.unique(y):
        ii = np.where(y == cls)[0]
        k = min(len(ii), max(2, int(round(len(ii) * frac))))
        chosen.extend(rng.choice(ii, size=k, replace=False).tolist())
    return np.array(sorted(chosen))


class StandInModel:
    def __init__(self, profile: str, vectorizer: Any, clf: Any):
        self.profile = profile
        self.vectorizer = vectorizer
        self.clf = clf
        self.classes = np.asarray(clf.classes_)
        self._prep()

    def _prep(self) -> None:
        """SGD models: cache a contiguous (features x classes) weight matrix. scikit-learn multiplies by
        coef_.T (a strided view) and copies it on every call, which dominates single-request latency."""
        self._w: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        if isinstance(self.clf, SGDClassifier) and getattr(self.clf, "loss", "") == "log_loss":
            self._w = np.ascontiguousarray(self.clf.coef_.T.astype(np.float32))
            self._b = np.asarray(self.clf.intercept_, dtype=np.float32)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "_w" not in self.__dict__:
            self._prep()

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        x = self.vectorizer.transform(list(texts))
        if self._w is None or self._b is None:
            return self.clf.predict_proba(x)
        scores = np.asarray(x @ self._w) + self._b
        prob = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))  # one-vs-rest logistic
        prob /= np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
        return prob

    def predict_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(texts)
        idx = probs.argmax(axis=1)
        return self.classes[idx], probs[np.arange(len(probs)), idx]

    def predict(self, text: str) -> Tuple[str, float]:
        labels, conf = self.predict_batch([text])
        return str(labels[0]), float(conf[0])


def fit_standin(profile: str, texts: Sequence[str], labels: Sequence[str], seed: int = 42) -> StandInModel:
    texts = list(texts)
    y = np.asarray(labels)
    idx = stratified_subsample(y, PROFILE_FRACTION[profile], seed)
    vec, clf = _make_pipeline(profile, seed)
    x = vec.fit_transform([texts[i] for i in idx])
    clf.fit(x, y[idx])
    return StandInModel(profile, vec, clf)


def train_standins(texts: Sequence[str], labels: Sequence[str], profiles: Sequence[str],
                   seed: int = 42) -> Dict[str, StandInModel]:
    return {p: fit_standin(p, texts, labels, seed) for p in profiles}


def oof_predictions(texts: Sequence[str], labels: Sequence[str], profiles: Sequence[str], seed: int = 42,
                    folds: int = 4) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Out-of-fold (label, confidence) per profile: honest training signal for the router."""
    texts = list(texts)
    y = np.asarray(labels)
    n = len(y)
    out = {p: (np.empty(n, dtype=y.dtype), np.zeros(n, dtype=np.float64)) for p in profiles}
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(np.zeros(n), y):
        tr_texts = [texts[i] for i in tr]
        te_texts = [texts[i] for i in te]
        for p in profiles:
            model = fit_standin(p, tr_texts, y[tr], seed)
            lab, conf = model.predict_batch(te_texts)
            out[p][0][te] = lab
            out[p][1][te] = conf
    return out


# ---------------------------------------------------------------------------
# simulated provider
# ---------------------------------------------------------------------------

_SENTENCES = [
    "I have pulled up the relevant policy and account details for this request.",
    "You can follow the guided steps in the app under Help and then Support.",
    "If anything looks different from what you expected, tell me and I will adjust the next step.",
    "For your security I will never ask for your full card number or PIN.",
    "You will receive a confirmation message as soon as this is processed.",
    "Typical processing time is one to three business days.",
    "I can connect you with a specialist if the issue is still open after that.",
    "Please keep your reference number handy in case you need to follow up.",
    "Fees and limits depend on your account type, and I can list them for you.",
    "Would you like me to walk you through it step by step?",
    "Your recent activity does not show anything unusual that would block this.",
    "I have also noted this request on your profile so the team can see the history.",
    "Let me know if you would like the same details sent to your email.",
    "Some requests need extra identity verification, which only takes a minute.",
]


def render_answer(label: Optional[str], tier: TierConfig, rng: random.Random) -> str:
    if label is None:
        head = ("I can only help with banking support questions in this demo, "
                "so I could not match your request to a known topic.")
    else:
        head = f"[intent: {label}] I understand this is about {label.replace('_', ' ')}."
    parts = [head]
    pool = _SENTENCES[:]
    rng.shuffle(pool)
    for sentence in pool:
        if estimate_tokens(" ".join(parts)) >= tier.sim_output_tokens:
            break
        parts.append(sentence)
    return " ".join(parts)


class SimulatedProvider:
    """Behaves like a live LLM endpoint but costs nothing: answers come from a stand-in classifier."""

    simulated = True

    def __init__(self, tier: TierConfig, model: StandInModel, seed: int = 42, realtime: bool = False,
                 oos_conf: float = 0.0):
        self.tier = tier
        self.model = model
        self.seed = seed
        self.realtime = realtime
        self.oos_conf = oos_conf
        self._err_rng = random.Random(f"{seed}|err|{tier.name}")

    def complete(self, messages: List[Dict[str, Any]], **params: Any) -> ProviderResult:
        query = last_user_text(messages)
        if self.tier.sim_error_rate > 0 and self._err_rng.random() < self.tier.sim_error_rate:
            raise ProviderError(f"simulated upstream failure on tier '{self.tier.name}'",
                                status=503, retryable=True, latency_ms=self.tier.sim_latency_base_ms)
        label: Optional[str]
        label, conf = self.model.predict(query)
        if conf < self.oos_conf:
            label = None
        rng = random.Random(f"{self.seed}|{self.tier.name}|{query}")
        text = render_answer(label, self.tier, rng)
        pt = sum(estimate_tokens(message_text(m.get("content"))) + 4 for m in messages) + 3
        ct = estimate_tokens(text)
        latency = (self.tier.sim_latency_base_ms * rng.lognormvariate(0.0, self.tier.sim_latency_sigma)
                   + ct * self.tier.sim_latency_per_token_ms)
        latency = round(latency, 2)
        if self.realtime:
            time.sleep(latency / 1000.0)
        return ProviderResult(text=text, prompt_tokens=pt, completion_tokens=ct, latency_ms=latency,
                              model=self.tier.model, confidence=float(conf), label=label, simulated=True)
