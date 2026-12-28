"""A local OpenAI-compatible server used ONLY to test the real-provider code paths without internet.

It speaks the same HTTP protocol as Groq / Gemini / OpenRouter / Ollama (``/v1/models``,
``/v1/chat/completions``, Ollama's ``/api/tags``) and reproduces their awkward behaviours: 429s with
Retry-After, daily quotas, 5xx errors, models that wrap answers in quotes or <think> blocks, reasoning
models that burn their token budget, optional logprobs. Its "intelligence" is the project's stand-in
classifiers, so accuracy differs between models and routing has something real to learn.

It is a test fixture. It is not part of the product and nothing in the shipped defaults uses it.

Run standalone (e.g. to try the CLI flows with no internet):
    python tests/fake_llm.py --port 9100
"""
from __future__ import annotations

import argparse
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


@dataclass
class ModelSpec:
    id: str
    profile: str = "frontier"  # which stand-in classifier decides the answer: fast | balanced | frontier
    latency_ms: float = 2.0
    logprobs: bool = False  # accept (and return) logprobs
    style: str = "plain"  # plain | quoted | verbose | think | refuse
    fail_every: int = 0  # every Nth request answers HTTP 500
    rate_limit_per_window: int = 0  # more than this many requests per window -> 429 + Retry-After
    rate_window_s: float = 60.0
    daily_quota: int = 0  # after this many requests -> 429 "tokens per day"
    reasoning: bool = False  # empty content + hidden reasoning unless max_tokens >= 200
    param_size: str = ""  # reported by /api/tags (Ollama style), e.g. "1.2B"
    echo: bool = True  # follows "repeat this code" instructions (a canned responder would not)


def _tok(text: str) -> int:
    return max(1, int(math.ceil(len(text) / 4.0)))


def create_fake_llm(models: List[ModelSpec], standins: Dict[str, Any], labels: List[str], api_key: str = "") -> FastAPI:
    app = FastAPI()
    specs = {m.id: m for m in models}
    lock = threading.Lock()
    counts: Dict[str, int] = {m.id: 0 for m in models}
    windows: Dict[str, Deque[float]] = {m.id: deque() for m in models}
    app.state.counts = counts
    app.state.log = []  # (model, had_logprobs_param)

    def err(status: int, message: str, headers: Optional[Dict[str, str]] = None) -> JSONResponse:
        return JSONResponse({"error": {"message": message, "type": "fake_error"}}, status_code=status, headers=headers)

    @app.get("/v1/models")
    def list_models(request: Request):
        if api_key and request.headers.get("authorization") != f"Bearer {api_key}":
            return err(401, "invalid api key")
        return {"object": "list", "data": [{"id": m.id, "object": "model", "owned_by": "fake"} for m in models]}

    @app.get("/api/tags")
    def tags():
        return {"models": [{"name": m.id, "model": m.id, "details": {"parameter_size": m.param_size or "unknown"}}
                           for m in models]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if api_key and request.headers.get("authorization") != f"Bearer {api_key}":
            return err(401, "invalid api key")
        body = await request.json()
        spec = specs.get(body.get("model"))
        if spec is None:
            return err(404, f"model '{body.get('model')}' not found")
        with lock:
            counts[spec.id] += 1
            n = counts[spec.id]
            app.state.log.append((spec.id, "logprobs" in body))
            now = time.time()
            win = windows[spec.id]
            while win and now - win[0] > spec.rate_window_s:
                win.popleft()
            win.append(now)
            in_window = len(win)
        if spec.daily_quota and n > spec.daily_quota:
            return err(429, "Rate limit reached for model on tokens per day (TPD): Limit reached", {"Retry-After": "3600"})
        if spec.rate_limit_per_window and in_window > spec.rate_limit_per_window:
            return err(429, "Too many requests per minute", {"Retry-After": "1"})
        if spec.fail_every and n % spec.fail_every == 0:
            return err(500, "internal error")
        if "logprobs" in body and not spec.logprobs:
            return err(400, "logprobs is not supported for this model")

        messages = body.get("messages") or []
        system = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        user = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        query = user[-1] if user else ""
        prompt_tokens = sum(_tok(str(m.get("content", ""))) + 4 for m in messages) + 3
        cands = re.findall(r"^- ([a-z0-9_]+)$", system, re.M)
        time.sleep(spec.latency_ms / 1000.0)

        content: str
        logprob = 0.0
        echo = re.search(r"Repeat this code exactly and write nothing else: (\S+)", query)
        if echo and spec.echo:
            content = echo.group(1)
        elif cands:
            model = standins[spec.profile]
            probs = model.predict_proba([query])[0]
            idx = {str(c): i for i, c in enumerate(model.classes)}
            scored = [(probs[idx[c]] if c in idx else 0.0, c) for c in cands]
            p, label = max(scored)
            total = sum(s for s, _ in scored) or 1.0
            logprob = math.log(max(p / total, 1e-9))
            if spec.style == "quoted":
                content = f'"{label}"'
            elif spec.style == "verbose":
                content = f"The intent is: {label}\n\nExplanation: the message matches this topic."
            elif spec.style == "think":
                content = f"<think>Let me consider the options carefully.</think>{label}"
            elif spec.style == "refuse":
                content = "I cannot determine that."
            else:
                content = label
        else:
            content = "Happy to help. Please check the Help section of the app for the next steps."
        if spec.reasoning and int(body.get("max_tokens") or 0) < 200:
            msg: Dict[str, Any] = {"role": "assistant", "content": "", "reasoning": "thinking..."}
            completion_tokens = int(body.get("max_tokens") or 32)
        else:
            msg = {"role": "assistant", "content": content}
            completion_tokens = _tok(content)
        choice: Dict[str, Any] = {"index": 0, "message": msg, "finish_reason": "stop"}
        if "logprobs" in body:
            choice["logprobs"] = {"content": [{"token": content[:8], "logprob": logprob}]}
        return {"id": "fake-1", "object": "chat.completion", "model": spec.id, "choices": [choice],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens}}

    return app


class RunningServer:
    def __init__(self, app: FastAPI, port: int = 0):
        import socket

        import uvicorn

        if port == 0:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.app = app
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.root = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="off")
        self.server = uvicorn.Server(config)
        self.server.install_signal_handlers = lambda: None  # we run in a thread
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "RunningServer":
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("fake LLM server did not start")

    def __exit__(self, *exc: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


def default_models(latency_ms: float = 2.0) -> List[ModelSpec]:
    return [
        ModelSpec("tiny-1b", "fast", latency_ms, param_size="1.2B"),
        ModelSpec("mid-8b", "balanced", latency_ms * 2, param_size="8B"),
        ModelSpec("big-70b", "frontier", latency_ms * 4, param_size="70B"),
    ]


if __name__ == "__main__":  # pragma: no cover - manual use
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import uvicorn

    from finops_router.config import Settings
    from finops_router.data import load_banking77
    from finops_router.training import load_or_train

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--latency-ms", type=float, default=20.0)
    args = ap.parse_args()
    st = Settings(cache_path=":memory:").validate()
    art = load_or_train(st, load_banking77())
    app = create_fake_llm(default_models(args.latency_ms), art.standins, art.labels)
    print(f"fake LLM server on http://127.0.0.1:{args.port}/v1  (models: tiny-1b, mid-8b, big-70b)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
