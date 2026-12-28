"""Model backends.

* ``OpenAICompatProvider`` talks to any OpenAI-compatible ``/chat/completions`` endpoint:
  Groq, Google AI Studio (Gemini), OpenRouter free models, a local Ollama server, ...
* ``SimulatedProvider`` (in ``standins.py``) is the zero-cost default.
"""
from __future__ import annotations

import difflib
import email.utils
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import httpx

from .config import ConfigError, Settings, TierConfig
from .ratelimit import RateLimiter

log = logging.getLogger("finops.providers")


class ProviderError(Exception):
    def __init__(self, message: str, status: Optional[int] = None, retryable: bool = False,
                 latency_ms: Optional[float] = None, quota: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.latency_ms = latency_ms
        self.quota = quota  # a daily/plan quota is used up: retrying now is pointless


@dataclass
class ProviderResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    confidence: Optional[float] = None
    label: Optional[str] = None
    simulated: bool = False


# ---------------------------------------------------------------------------
# small text helpers shared across modules
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """~4 characters per token (the usual rule of thumb for English)."""
    return max(1, int(math.ceil(len(text) / 4.0)))


def message_text(content: Any) -> str:
    """Flatten OpenAI message content (string or list of parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "input_text"):
                parts.append(str(part.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def last_user_text(messages: Sequence[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return message_text(m.get("content")).strip()
    return ""


_INTENT_RE = re.compile(r"intent:\s*([a-z0-9_]+)", re.I)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_think(text: str) -> str:
    """Drop <think>...</think> reasoning blocks that some models emit inline."""
    out = _THINK_RE.sub("", text or "")
    if "<think>" in out.lower() and "</think>" not in out.lower():  # unterminated block: keep what precedes it
        out = out[: out.lower().index("<think>")]
    return out.strip()


def parse_label(text: str, labels: Sequence[str]) -> Optional[str]:
    """Extract an intent label from model output.

    Order: explicit ``intent: x`` tag, whole-output match, the label mentioned *first* in the text
    (longest wins on ties), spaced spelling, then a fuzzy match. Returns None when nothing fits.
    """
    if not text or not labels:
        return None
    label_set = set(labels)
    m = _INTENT_RE.search(text)
    if m and m.group(1).lower() in label_set:
        return m.group(1).lower()
    norm = " ".join(re.sub(r"[^a-z0-9_ ]+", " ", text.lower()).split())
    compact = norm.replace(" ", "_")
    if compact in label_set:
        return compact
    best = None
    for lab in labels:
        pos = compact.find(lab)
        if pos >= 0 and (best is None or (pos, -len(lab)) < (best[0], best[1])):
            best = (pos, -len(lab), lab)
    if best is not None:
        return best[2]
    for lab in labels:
        pos = norm.find(lab.replace("_", " "))
        if pos >= 0 and (best is None or (pos, -len(lab)) < (best[0], best[1])):
            best = (pos, -len(lab), lab)
    if best is not None:
        return best[2]
    close = difflib.get_close_matches(compact, list(labels), n=1, cutoff=0.85)
    return close[0] if close else None


# ---------------------------------------------------------------------------
# live provider
# ---------------------------------------------------------------------------

class OpenAICompatProvider:
    simulated = False

    def __init__(self, tier: TierConfig, api_key: str, transport: Optional[httpx.BaseTransport] = None,
                 backoff_s: float = 0.5, limiter: Optional[RateLimiter] = None, max_wait_s: float = 90.0):
        self.tier = tier
        self.api_key = (api_key or "").strip()
        self.backoff_s = backoff_s
        self.max_wait_s = max_wait_s
        self.base_url = tier.base_url.rstrip("/")
        self.url = f"{self.base_url}/chat/completions"
        self.limiter = limiter if limiter is not None else RateLimiter(tier.rpm, burst=3.0)
        self.logprobs_enabled = bool(tier.logprobs)
        self.client = httpx.Client(timeout=httpx.Timeout(tier.timeout_s), transport=transport)

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    @staticmethod
    def _retry_after(resp: httpx.Response) -> Optional[float]:
        raw = resp.headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(raw)
                return max(0.0, when.timestamp() - time.time())
            except (TypeError, ValueError):
                return None

    @staticmethod
    def _is_quota(status: int, text: str) -> bool:
        if status != 429:
            return False
        low = text.lower()
        return any(k in low for k in ("per day", "per-day", "perday", "daily", " rpd", " tpd", "free-models-per-day"))

    def _payload(self, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": self.tier.model, "messages": messages}
        for key in ("temperature", "max_tokens", "top_p", "stop", "seed"):
            if params.get(key) is not None:
                payload[key] = params[key]
        if self.tier.temperature is not None:
            payload["temperature"] = self.tier.temperature
        if self.tier.max_tokens is not None:
            payload["max_tokens"] = self.tier.max_tokens
        for key, value in (self.tier.extra_body or {}).items():
            if key not in ("model", "messages"):
                payload[key] = value
        return payload

    def complete(self, messages: List[Dict[str, Any]], **params: Any) -> ProviderResult:
        payload = self._payload(messages, params)
        t0 = time.perf_counter()
        last: Optional[ProviderError] = None
        attempt = 0
        while True:
            body = dict(payload)
            want_logprobs = self.logprobs_enabled
            if want_logprobs:
                body["logprobs"] = True
            self.limiter.acquire()
            delay: Optional[float] = None
            try:
                resp = self.client.post(self.url, json=body, headers=self._headers())
            except httpx.HTTPError as exc:
                last = ProviderError(f"{type(exc).__name__}: {exc}", retryable=True)
            else:
                if resp.status_code == 200:
                    return self._parse(resp, (time.perf_counter() - t0) * 1000.0, messages, want_logprobs)
                text = resp.text[:400]
                if resp.status_code in (400, 422) and want_logprobs and "logprob" in text.lower():
                    log.warning("tier %s: endpoint rejected logprobs; continuing without them", self.tier.name)
                    self.logprobs_enabled = False  # not supported here: stop asking, retry at once
                    continue
                quota = self._is_quota(resp.status_code, text)
                retryable = resp.status_code in (408, 409, 425, 429) or resp.status_code >= 500
                delay = self._retry_after(resp)
                if delay is not None and delay > self.max_wait_s:
                    quota = True  # "come back in an hour" is a quota, not a hiccup
                last = ProviderError(f"HTTP {resp.status_code}: {text[:240]}", status=resp.status_code,
                                     retryable=retryable and not quota, quota=quota)
                if quota or not retryable:
                    break
            if attempt >= self.tier.max_retries:
                break
            attempt += 1
            wait = delay if delay is not None else min(self.backoff_s * (2 ** (attempt - 1)), 4.0)
            if self.limiter.enabled:
                self.limiter.penalize(wait)  # every caller on this tier pauses, then acquire() waits it out
            else:
                time.sleep(wait)
        assert last is not None
        last.latency_ms = (time.perf_counter() - t0) * 1000.0
        raise last

    def _parse(self, resp: httpx.Response, latency_ms: float, messages: List[Dict[str, Any]],
               want_logprobs: bool) -> ProviderResult:
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            text = strip_think(message_text(msg.get("content")))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"malformed response: {exc}", latency_ms=latency_ms) from exc
        if not text:
            hidden = msg.get("reasoning") or msg.get("reasoning_content")
            hint = (" (the model spent its token budget on hidden reasoning: raise this tier's max_tokens or set "
                    "extra_body: {reasoning_effort: low})") if hidden else ""
            raise ProviderError("empty completion" + hint, latency_ms=latency_ms)
        usage = data.get("usage") or {}
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if not isinstance(pt, int):
            pt = sum(estimate_tokens(message_text(m.get("content"))) + 4 for m in messages) + 3
        if not isinstance(ct, int):
            ct = estimate_tokens(text)
        conf: Optional[float] = None
        if want_logprobs:
            lp = choice.get("logprobs")
            toks = lp.get("content") if isinstance(lp, dict) else None
            if isinstance(toks, list) and toks:
                try:
                    total = sum(float(t["logprob"]) for t in toks if isinstance(t, dict) and t.get("logprob") is not None)
                    conf = max(0.0, min(1.0, math.exp(total)))
                except (KeyError, TypeError, ValueError, OverflowError):
                    conf = None
        return ProviderResult(text=text, prompt_tokens=pt, completion_tokens=ct, latency_ms=latency_ms,
                              model=str(data.get("model") or self.tier.model), confidence=conf)

    def list_models(self) -> List[str]:
        resp = self.client.get(f"{self.base_url}/models", headers=self._headers())
        if resp.status_code != 200:
            raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:200]}", status=resp.status_code)
        items = resp.json().get("data", [])
        return sorted(str(i.get("id", "")) for i in items if isinstance(i, dict))

    def close(self) -> None:
        self.client.close()


def build_provider(tier: TierConfig, transport: Optional[httpx.BaseTransport] = None, *,
                   max_retries: Optional[int] = None, burst: Optional[float] = None) -> OpenAICompatProvider:
    """One live provider for one tier (raises ConfigError with a clear message when the key is missing)."""
    key = os.environ.get(tier.api_key_env, "").strip() if tier.api_key_env else ""
    if tier.api_key_env and not key:
        raise ConfigError(
            f"tier '{tier.name}' needs the environment variable {tier.api_key_env} "
            f"(put it in .env or export it; `python -m finops_router setup` can do this for you)"
        )
    if max_retries is not None:
        import dataclasses

        tier = dataclasses.replace(tier, max_retries=max_retries)
    limiter = RateLimiter(tier.rpm, burst=burst) if burst is not None else None
    return OpenAICompatProvider(tier, key, transport=transport, limiter=limiter)


def build_providers(settings: Settings, standins: Optional[Dict[str, Any]] = None, oos_conf: float = 0.0,
                    transports: Optional[Dict[str, httpx.BaseTransport]] = None) -> Dict[str, Any]:
    """Instantiate one provider per tier (raises ConfigError with a clear message when misconfigured)."""
    from .standins import SimulatedProvider

    providers: Dict[str, Any] = {}
    for tier in settings.tiers:
        if tier.provider == "sim":
            if not standins or tier.profile not in standins:
                raise ConfigError(f"tier '{tier.name}' is simulated but no stand-in model for '{tier.profile}' is loaded")
            providers[tier.name] = SimulatedProvider(
                tier, standins[tier.profile], seed=settings.seed, realtime=settings.sim_realtime, oos_conf=oos_conf
            )
        else:
            providers[tier.name] = build_provider(tier, (transports or {}).get(tier.name))
    return providers
