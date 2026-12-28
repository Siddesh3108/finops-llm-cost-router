"""HTTP gateway: an OpenAI-compatible ``/v1/chat/completions`` proxy with live FinOps stats.

Point any OpenAI SDK / LangChain / Open WebUI client at ``http://127.0.0.1:8000/v1`` and keep
its code unchanged. ``model="auto"`` (or any unknown name) is routed; ``model="fast"`` /
``"balanced"`` / ``"frontier"`` forces a tier.
"""
from __future__ import annotations

import hmac
import json
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .benchmark import run_stream, summarize
from .config import Settings, load_settings
from .data import SCENARIOS, Banking77, build_stream, load_banking77
from .factory import build_gateway
from .gateway import AllProvidersFailed, BadRequest, Gateway, GatewayError, GatewayResult

log = logging.getLogger("finops.server")

DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


# ---------------------------------------------------------------------------
# request models (permissive: OpenAI clients send many optional fields)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = "auto"
    messages: List[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    stream: Optional[bool] = False
    n: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    functions: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None


class SimulateRequest(BaseModel):
    scenario: str = "faq"
    n: int = Field(500, ge=1, le=20000)
    seed: int = 1


class CalibrateRequest(BaseModel):
    target_retention: float = Field(0.98, ge=0.5, le=1.0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _error(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": etype, "param": None, "code": status}},
                        status_code=status)


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else ""


def _check(token: str, allowed: List[str]) -> bool:
    return any(hmac.compare_digest(token.encode(), a.encode()) for a in allowed)


def require_client(request: Request) -> None:
    keys = request.app.state.settings.api_keys
    if keys and not _check(_bearer(request), keys):
        raise StarletteHTTPException(401, "invalid or missing API key (send 'Authorization: Bearer <key>')")


def require_admin(request: Request) -> None:
    token = request.app.state.settings.admin_token
    if token and not _check(_bearer(request), [token]):
        raise StarletteHTTPException(401, "admin token required (send 'Authorization: Bearer <token>')")


def _finops_block(res: GatewayResult) -> Dict[str, Any]:
    return {
        "request_id": res.request_id,
        "served_by": res.served_by,
        "tier": res.tier,
        "route": res.route,
        "cache": {"status": res.cache_status, "score": res.cache_score},
        "cost_usd": res.cost_usd,
        "baseline_cost_usd": res.baseline_cost_usd,
        "saved_usd": res.saved_usd,
        "latency_ms": round(res.latency_ms, 3),
        "overhead_ms": round(res.overhead_ms, 3),
        "router": {"score": res.router_score, "reason": res.router_reason, "guard": res.router_guard},
        "escalations": res.escalations,
        "failovers": res.failovers,
        "degraded": res.degraded,
        "label": res.label,
        "calls": [
            {"tier": c.tier, "model": c.model, "ok": c.ok, "latency_ms": round(c.latency_ms, 3),
             "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
             "cost_usd": c.cost_usd, "confidence": c.confidence, "error": c.error}
            for c in res.calls
        ],
    }


def to_openai(res: GatewayResult) -> Dict[str, Any]:
    model = f"finops/cache({res.tier})" if res.route == "cache" else f"finops/{res.tier}"
    return {
        "id": f"chatcmpl-{res.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res.text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                  "total_tokens": res.prompt_tokens + res.completion_tokens},
        "x_finops": _finops_block(res),
    }


def _headers(res: GatewayResult) -> Dict[str, str]:
    return {
        "X-Request-Id": res.request_id,
        "X-FinOps-Served-By": res.served_by,
        "X-FinOps-Cache": res.cache_status,
        "X-FinOps-Cost-USD": f"{res.cost_usd:.8f}",
        "X-FinOps-Latency-Ms": f"{res.latency_ms:.2f}",
    }


def _sse(payload: Dict[str, Any]) -> Iterator[str]:
    """Stream an already-complete answer as OpenAI-style SSE chunks (upstream calls are non-streaming
    so that the full answer can be cached and priced)."""
    base = {"id": payload["id"], "object": "chat.completion.chunk", "created": payload["created"],
            "model": payload["model"]}
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                      "finish_reason": None}]}) + "\n\n"
    text = payload["choices"][0]["message"]["content"] or ""
    words = re.findall(r"\S+\s*", text)
    for i in range(0, len(words), 3):
        piece = "".join(words[i:i + 3])
        yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"content": piece},
                                                          "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                 "usage": payload["usage"], "x_finops": payload["x_finops"]}) + "\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# app factory
# ---------------------------------------------------------------------------

def create_app(settings: Optional[Settings] = None, gateway: Optional[Gateway] = None,
               data: Optional[Banking77] = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.gateway = gateway or build_gateway(settings)
        yield
        app.state.gateway.close()

    app = FastAPI(title="Semantic FinOps Gateway", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.data = data
    app.state.data_lock = threading.Lock()
    app.state.started = time.time()

    # ---- errors in OpenAI's format -------------------------------------------------
    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail), "authentication_error" if exc.status_code == 401
                      else "invalid_request_error")

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return _error(400, f"invalid request: {where}: {first.get('msg', 'bad input')}")

    @app.exception_handler(GatewayError)
    async def gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        etype = "upstream_error" if isinstance(exc, AllProvidersFailed) else "invalid_request_error"
        return _error(exc.status, str(exc), etype)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return _error(500, "internal gateway error", "server_error")

    def gw(request: Request) -> Gateway:
        return request.app.state.gateway

    # ---- public ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health(request: Request) -> Dict[str, Any]:
        g = gw(request)
        return {
            "status": "ok", "version": __version__, "uptime_s": round(time.time() - request.app.state.started, 1),
            "tiers": [t.name for t in g.tiers], "embedder": getattr(g.embedder, "name", "?"),
            "router_modes": sorted(g.routers), "cache_entries": len(g.cache) if g.cache is not None else 0,
            "simulated": request.app.state.settings.all_sim,
            "mode": "demo" if request.app.state.settings.all_sim else "live",
            "models": {t.name: t.model for t in g.tiers},
        }

    @app.get("/v1/models", dependencies=[Depends(require_client)])
    def models(request: Request) -> Dict[str, Any]:
        g = gw(request)
        now = int(time.time())
        ids = ["auto"] + [t.name for t in g.tiers]
        return {"object": "list", "data": [{"id": i, "object": "model", "created": now, "owned_by": "finops-gateway"}
                                           for i in ids]}

    @app.post("/v1/chat/completions", dependencies=[Depends(require_client)])
    def chat(req: ChatRequest, request: Request):
        g = gw(request)
        params: Dict[str, Any] = {k: v for k, v in (
            ("temperature", req.temperature), ("max_tokens", req.max_tokens), ("top_p", req.top_p),
            ("stop", req.stop), ("seed", req.seed), ("n", req.n), ("tools", req.tools),
            ("functions", req.functions), ("tool_choice", req.tool_choice),
            ("response_format", req.response_format)) if v is not None}
        res = g.handle(
            [m.model_dump(exclude_none=True) for m in req.messages],
            model=req.model, namespace=request.headers.get("x-finops-namespace"),
            cache_control=request.headers.get("x-cache-control"), params=params,
            truth=request.headers.get("x-finops-truth"), task=request.headers.get("x-finops-task"),
        )
        payload = to_openai(res)
        if req.stream:
            return StreamingResponse(_sse(payload), media_type="text/event-stream", headers=_headers(res))
        return JSONResponse(payload, headers=_headers(res))

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus(request: Request) -> PlainTextResponse:
        g = gw(request)
        body = g.metrics.prometheus(cache_entries=len(g.cache) if g.cache is not None else 0)
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    # ---- admin ---------------------------------------------------------------------
    @app.get("/stats", dependencies=[Depends(require_admin)])
    def stats(request: Request) -> Dict[str, Any]:
        g = gw(request)
        snap = g.metrics.snapshot()
        snap["cache_store"] = g.cache.stats() if g.cache is not None else None
        snap["config"] = g.describe()
        snap["mode"] = "simulation" if request.app.state.settings.all_sim else "live"
        return snap

    @app.get("/admin/config", dependencies=[Depends(require_admin)])
    def get_config(request: Request) -> Dict[str, Any]:
        g = gw(request)
        out = g.describe()
        out["settings"] = request.app.state.settings.public_dict()
        return out

    @app.patch("/admin/config", dependencies=[Depends(require_admin)])
    def patch_config(patch: Dict[str, Any], request: Request) -> Dict[str, Any]:
        return {"runtime": gw(request).update_runtime(patch)}

    @app.post("/admin/calibrate", dependencies=[Depends(require_admin)])
    def calibrate(body: CalibrateRequest, request: Request) -> Dict[str, Any]:
        g = gw(request)
        report = g.recalibrate(body.target_retention)
        return {"report": report, "runtime": g.describe()["runtime"]}

    @app.get("/admin/cache", dependencies=[Depends(require_admin)])
    def cache_info(request: Request) -> Dict[str, Any]:
        g = gw(request)
        if g.cache is None:
            return {"stats": None, "top": []}
        return {"stats": g.cache.stats(), "top": g.cache.top_entries(25)}

    @app.post("/admin/cache/clear", dependencies=[Depends(require_admin)])
    def cache_clear(request: Request) -> Dict[str, Any]:
        g = gw(request)
        return {"removed": g.cache.clear() if g.cache is not None else 0}

    @app.post("/admin/metrics/reset", dependencies=[Depends(require_admin)])
    def metrics_reset(request: Request) -> Dict[str, Any]:
        gw(request).metrics.reset()
        return {"reset": True}

    @app.post("/admin/simulate", dependencies=[Depends(require_admin)])
    def simulate(body: SimulateRequest, request: Request) -> Dict[str, Any]:
        """Push synthetic Banking77 traffic through the live gateway (simulation mode only)."""
        st: Settings = request.app.state.settings
        if not st.all_sim:
            raise BadRequest("simulate is disabled because live providers are configured "
                             "(it would spend free-tier quota)")
        if body.scenario not in SCENARIOS:
            raise BadRequest(f"scenario must be one of {sorted(SCENARIOS)}")
        with request.app.state.data_lock:
            if request.app.state.data is None:
                request.app.state.data = load_banking77(st.data_dir)
        d: Banking77 = request.app.state.data
        stream = build_stream(d.test_texts, d.test_labels, body.n, body.scenario, body.seed)
        g = gw(request)
        realtime = {name: getattr(p, "realtime", False) for name, p in g.providers.items()}
        for p in g.providers.values():
            if hasattr(p, "realtime"):
                p.realtime = False  # do not sleep through simulated latency
        try:
            rows = run_stream(g, stream)
        finally:
            for name, p in g.providers.items():
                if hasattr(p, "realtime"):
                    p.realtime = realtime[name]
        summary = summarize(rows, [t.name for t in g.tiers])
        base = sum(r["baseline"] for r in rows)
        summary["baseline_cost_usd"] = base
        summary["savings_pct"] = 100.0 * (1 - summary["cost_usd"] / base) if base > 0 else 0.0
        summary["scenario"] = body.scenario
        return summary

    return app
