"""``python -m finops_router setup``: find real models you can use for free and write config.yaml.

Model ids on free tiers rotate every few months, so nothing is hardcoded: the wizard asks each provider
what it offers *today* (``/models``, or Ollama's ``/api/tags``), ranks the models by size, assigns the
smallest to the ``fast`` tier and the largest to ``frontier``, makes one real request per tier to prove
it works (printing the real latency), and writes the result to ``config.yaml``.
"""
from __future__ import annotations

import getpass
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from .config import PROJECT_ROOT, ConfigError, TierConfig, load_dotenv
from .providers import ProviderError, build_provider


@dataclass
class Preset:
    key: str
    label: str
    base_url: str
    env_vars: Tuple[str, ...]  # accepted names for the API key; the first present one is used
    rpm: float  # conservative requests per minute for a free tier (0 = unlimited)
    local: bool = False
    free_suffix: str = ""  # OpenRouter free models end in ":free"
    signup: str = ""
    timeout_s: float = 30.0  # local CPU models need minutes for a cold first request


PRESETS: Dict[str, Preset] = {
    "groq": Preset("groq", "Groq (free tier)", "https://api.groq.com/openai/v1", ("GROQ_API_KEY",), 20,
                   signup="https://console.groq.com/keys"),
    "gemini": Preset("gemini", "Google AI Studio / Gemini (free tier)",
                     "https://generativelanguage.googleapis.com/v1beta/openai",
                     ("GEMINI_API_KEY", "GOOGLE_API_KEY"), 8, signup="https://aistudio.google.com/apikey"),
    "openrouter": Preset("openrouter", "OpenRouter (free models)", "https://openrouter.ai/api/v1",
                         ("OPENROUTER_API_KEY",), 8, free_suffix=":free", signup="https://openrouter.ai/keys"),
    "ollama": Preset("ollama", "Ollama (local, runs on your CPU)", "http://localhost:11434/v1", (), 0, local=True,
                     signup="https://ollama.com/download", timeout_s=300.0),
    "lmstudio": Preset("lmstudio", "LM Studio (local)", "http://localhost:1234/v1", (), 0, local=True, timeout_s=300.0),
    "llamacpp": Preset("llamacpp", "llama.cpp server (local)", "http://localhost:8080/v1", (), 0, local=True,
                       timeout_s=300.0),
}

# Illustrative shadow prices per tier role (USD per 1M tokens, input/output). Replace with your own rate card.
ROLE_PRICES = {"fast": (0.05, 0.20), "balanced": (0.30, 1.20), "frontier": (2.50, 10.00)}

_NON_CHAT = re.compile(
    r"whisper|tts|guard|embed|moderation|rerank|image|imagen|veo|audio|speech|transcri|orpheus|safeguard|"
    r"\baqa\b|learnlm|live|native-audio|realtime|search|computer-use|robotics|compound|diffusion|vision-preview",
    re.I)
_REASONING = re.compile(r"gpt-oss|qwen3|deepseek-r1|reasoning|thinking|\bo[134]\b|-r1\b|gemini-(?:2\.5|3)", re.I)
REASONING_PENALTY = 0.5  # log10-size units: how much smaller-or-larger a plain model may be and still win
_UNSTABLE = re.compile(r"preview|exp|experimental|beta|-\d{3,}$|\d{4}-\d{2}-\d{2}|-\d{2}-\d{2}$", re.I)


@dataclass
class ModelInfo:
    id: str
    provider: str
    params_b: Optional[float] = None
    price_in: Optional[float] = None  # USD per 1M tokens, when the catalogue states it
    price_out: Optional[float] = None
    score: float = field(init=False, default=2.0)

    def __post_init__(self) -> None:
        self.score = size_score(self.id, self.params_b)


def size_score(model_id: str, params_b: Optional[float] = None) -> float:
    """Roughly log10(parameters in billions) + 1; keyword-based for models that do not state a size."""
    s = model_id.lower()
    if params_b is None:
        m = re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z])", s)
        if m:
            params_b = float(m.group(1))
        else:
            m = re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*m(?![a-z])", s)
            if m:
                params_b = float(m.group(1)) / 1000.0
    if params_b is not None and params_b > 0:
        return math.log10(params_b) + 1.0
    def has(words: str) -> bool:  # whole words only: "gemini" must not count as "mini"
        return re.search(r"(?<![a-z])(?:%s)(?![a-z])" % words, s) is not None

    if has("nano|tiny|micro|mini|lite|small|instant|haiku"):
        return 1.0
    if has("flash"):
        return 2.0
    if has("scout|maverick|medium|sonnet"):
        return 2.6
    if has("pro|large|ultra|opus|max|versatile|reasoner"):
        return 3.4
    return 2.0


def _get_json(url: str, headers: Dict[str, str], timeout: float) -> Any:
    resp = httpx.get(url, headers=headers, timeout=timeout)
    if resp.status_code != 200:
        raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:160]}", status=resp.status_code)
    return resp.json()


def default_getter(url: str, headers: Dict[str, str]) -> Any:
    return _get_json(url, headers, 6.0)


def quick_getter(url: str, headers: Dict[str, str]) -> Any:
    """For probing local servers that are usually not running: fail fast."""
    return _get_json(url, headers, 1.5)


def _headers(key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def list_models(preset: Preset, key: str, getter: Callable[[str, Dict[str, str]], Any] = default_getter) -> List[ModelInfo]:
    """Ask the provider what it offers right now; chat-capable models only."""
    out: List[ModelInfo] = []
    if preset.key == "ollama":
        try:
            root = preset.base_url.rsplit("/v1", 1)[0]
            data = getter(root + "/api/tags", {})
            for m in data.get("models", []):
                size = str((m.get("details") or {}).get("parameter_size", ""))
                mm = re.search(r"(\d+(?:\.\d+)?)\s*([BM])", size, re.I)
                params = None
                if mm:
                    params = float(mm.group(1)) * (1.0 if mm.group(2).upper() == "B" else 0.001)
                name = m.get("name") or m.get("model")
                if name and not _NON_CHAT.search(name):
                    out.append(ModelInfo(str(name), preset.key, params))
            if out:
                return out
        except Exception:  # fall through to the generic endpoint
            pass
    data = getter(preset.base_url.rstrip("/") + "/models", _headers(key))
    items = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    catalogue: Dict[str, Dict[str, Any]] = {}
    for it in items:
        if isinstance(it, dict) and it.get("id"):
            catalogue[str(it["id"])] = it
    for raw_id, it in catalogue.items():
        mid = raw_id.split("/", 1)[1] if raw_id.startswith("models/") else raw_id
        if _NON_CHAT.search(mid):
            continue
        if preset.free_suffix and not raw_id.endswith(preset.free_suffix):
            continue
        info = ModelInfo(mid, preset.key)
        if preset.key == "openrouter":  # real list prices: use the paid sibling of a free model
            sibling = catalogue.get(raw_id[: -len(preset.free_suffix)]) if preset.free_suffix else None
            pricing = (sibling or it).get("pricing") or {}
            try:
                pin, pout = float(pricing.get("prompt", 0)) * 1e6, float(pricing.get("completion", 0)) * 1e6
                if pin > 0 or pout > 0:
                    info.price_in, info.price_out = round(pin, 4), round(pout, 4)
            except (TypeError, ValueError):
                pass
        out.append(info)
    return out


def rank_models(models: Sequence[ModelInfo]) -> List[ModelInfo]:
    """Smallest first. Ties prefer stable aliases (``-latest``) over previews and dated snapshots."""
    return sorted(models, key=lambda m: (round(m.score, 2), bool(_UNSTABLE.search(m.id)), "latest" not in m.id, len(m.id)))


def assign_tiers(models: Sequence[ModelInfo], n_tiers: int = 3) -> List[Tuple[str, ModelInfo]]:
    """fast = smallest, frontier = largest, balanced = closest to the midpoint."""
    ranked = rank_models(models)
    if len(ranked) < 2:
        raise ConfigError("need at least two different chat models to build tiers (found %d)" % len(ranked))
    top = ranked[-1]
    plain = [m for m in ranked if not _REASONING.search(m.id)]
    fast = (plain or ranked)[0]  # a small thinking model would burn tokens and time on a simple task
    if fast.id == top.id:
        raise ConfigError("could not find two distinct models")
    if n_tiers < 3 or len(ranked) < 3:
        return [("fast", fast), ("frontier", top)]
    mid = (fast.score + top.score) / 2.0
    middle = min((m for m in ranked if m.id not in (fast.id, top.id)),
                 key=lambda m: (abs(m.score - mid) + (REASONING_PENALTY if _REASONING.search(m.id) else 0.0),
                                bool(_UNSTABLE.search(m.id))))
    return [("fast", fast), ("balanced", middle), ("frontier", top)]


def tier_settings(role: str, model: ModelInfo, preset: Preset, key_env: str) -> Dict[str, Any]:
    pin, pout = (model.price_in, model.price_out) if model.price_in is not None else ROLE_PRICES[role]
    cfg: Dict[str, Any] = {
        "name": role, "profile": role, "provider": "openai_compat", "base_url": preset.base_url,
        "api_key_env": key_env, "model": model.id, "price_in": pin, "price_out": pout, "rpm": preset.rpm,
    }
    if preset.timeout_s != 30.0:
        cfg["timeout_s"] = preset.timeout_s
    if _REASONING.search(model.id):  # thinking models spend hidden tokens: leave room for them
        cfg["max_tokens"] = 1024 if "gemini" in model.id.lower() else 512
        if (preset.key == "groq" and "gpt-oss" in model.id.lower()) or "gemini" in model.id.lower():
            cfg["extra_body"] = {"reasoning_effort": "low"}  # dropped automatically if the endpoint rejects it
    return cfg


def _ping_once(cfg: Dict[str, Any], transport: Optional[httpx.BaseTransport]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False, "latency_ms": None, "text": "", "tokens": None, "logprobs": False, "error": None}
    try:
        tier = TierConfig(**cfg)
        prov = build_provider(tier, transport, max_retries=2)
        try:
            res = prov.complete([{"role": "user", "content": "Reply with the single word: ok"}],
                                max_tokens=16, temperature=0)
        finally:
            prov.close()
        out.update(ok=True, latency_ms=res.latency_ms, text=res.text[:60],
                   tokens=(res.prompt_tokens, res.completion_tokens))
        try:  # is a confidence signal (logprobs) available from this endpoint?
            lp_tier = TierConfig(**{**cfg, "logprobs": True})
            lp = build_provider(lp_tier, transport, max_retries=0)
            try:
                out["logprobs"] = lp.complete([{"role": "user", "content": "Reply with the single word: ok"}],
                                              max_tokens=16, temperature=0).confidence is not None
            finally:
                lp.close()
        except Exception:
            out["logprobs"] = False
    except (ProviderError, ConfigError) as exc:
        out["error"] = str(exc)[:300]
    except Exception as exc:  # pragma: no cover - defensive
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def ping_tier(cfg: Dict[str, Any], transport: Optional[httpx.BaseTransport] = None) -> Dict[str, Any]:
    """One real request: proves the key, model id and endpoint work and measures real latency.

    Self-tuning: a thinking model that returns nothing gets a bigger token budget, and an endpoint that
    rejects ``reasoning_effort`` has it removed. ``cfg`` is updated in place with whatever worked.
    """
    out = _ping_once(cfg, transport)
    err = (out["error"] or "").lower()
    if not out["ok"] and "empty completion" in err and (cfg.get("max_tokens") or 0) < 1024:
        cfg["max_tokens"] = 1024
        out = _ping_once(cfg, transport)
        err = (out["error"] or "").lower()
    if not out["ok"] and "reasoning_effort" in err and "reasoning_effort" in (cfg.get("extra_body") or {}):
        body = {k: v for k, v in cfg["extra_body"].items() if k != "reasoning_effort"}
        if body:
            cfg["extra_body"] = body
        else:
            cfg.pop("extra_body")
        out = _ping_once(cfg, transport)
    return out


def planned_score(cfg: Dict[str, Any], pool: Sequence[ModelInfo]) -> float:
    for m in pool:
        if m.id == cfg["model"]:
            return m.score
    return 2.0


def candidate_order(role: str, ranked: Sequence[ModelInfo], taken: Sequence[str], low: float, high: float,
                    limit: int = 4) -> List[ModelInfo]:
    """Models to try for a tier, best first. Free tiers often do not offer the very largest model (or run out of
    quota on it), so a tier tries a few alternatives before giving up."""
    pool = [m for m in ranked if m.id not in taken]
    if role == "frontier":
        pool = list(reversed(pool))
    elif role == "balanced":
        mid = (low + high) / 2.0
        pool = sorted(pool, key=lambda m: (abs(m.score - mid) + (REASONING_PENALTY if _REASONING.search(m.id) else 0.0),
                                           bool(_UNSTABLE.search(m.id))))
    elif role == "fast":
        pool = sorted(pool, key=lambda m: bool(_REASONING.search(m.id)))  # stable: keeps smallest-first within each group
    return pool[:limit]


CONFIG_HEADER = """# Written by `python -m finops_router setup`. Edit freely, or run setup again.
# price_in / price_out are SHADOW prices (USD per 1M tokens): what the same tokens would cost on a paid
# plan. Free tiers bill nothing, so these numbers are what make the reported savings meaningful.
# Replace the defaults with your real rate card. rpm keeps free-tier request limits from being exceeded.
"""


def write_config(path: Path, tiers: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> None:
    import yaml

    doc: Dict[str, Any] = {"cascade": "auto", "shortlist_k": 10, "train_sample": 200, "test_sample": 150}
    doc.update(extra or {})
    doc["tiers"] = tiers
    if path.exists():
        shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))
    path.write_text(CONFIG_HEADER + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def save_key_to_env(env_name: str, value: str, env_path: Path) -> None:
    lines: List[str] = []
    if env_path.exists():
        lines = [ln for ln in env_path.read_text(encoding="utf-8").splitlines() if not ln.startswith(f"{env_name}=")]
    lines.append(f"{env_name}={value}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ[env_name] = value


def detect(presets: Dict[str, Preset], only: Optional[Sequence[str]] = None,
           getter: Callable[[str, Dict[str, str]], Any] = default_getter,
           env: Optional[Dict[str, str]] = None) -> List[Tuple[Preset, str, str]]:
    """Providers you can use right now: (preset, api key, env var name). Local servers are probed."""
    env = os.environ if env is None else env
    found: List[Tuple[Preset, str, str]] = []
    for key, preset in presets.items():
        if only and key not in only:
            continue
        if preset.local:
            try:
                (quick_getter if getter is default_getter else getter)(preset.base_url.rstrip("/") + "/models", {})
                found.append((preset, "", ""))
            except Exception:
                continue
        else:
            for name in preset.env_vars:
                if env.get(name, "").strip():
                    found.append((preset, env[name].strip(), name))
                    break
    return found


def run_setup(
    *,
    providers: Optional[Sequence[str]] = None,
    assume_yes: bool = False,
    force: bool = False,
    tiers_wanted: int = 3,
    list_only: bool = False,
    out_path: Optional[Path] = None,
    input_fn: Callable[[str], str] = input,
    secret_fn: Callable[[str], str] = getpass.getpass,
    say: Callable[[str], None] = print,
    getter: Callable[[str, Dict[str, str]], Any] = default_getter,
    presets: Optional[Dict[str, Preset]] = None,
    transport_for: Optional[Callable[[str], Optional[httpx.BaseTransport]]] = None,
    env_path: Optional[Path] = None,
) -> int:
    presets = presets or PRESETS
    out_path = out_path or PROJECT_ROOT / "config.yaml"
    env_path = env_path or PROJECT_ROOT / ".env"
    interactive = not assume_yes
    load_dotenv(env_path)  # keys you already saved there are found without being exported

    say("Looking for real model providers you can use...")
    found = detect(presets, providers, getter)
    if not found and interactive:
        say("\nNo API keys or local model servers found. Pick one (all have a free option):")
        menu = [p for p in presets.values()]
        for i, p in enumerate(menu, 1):
            say(f"  {i}) {p.label}" + (f"   (get a key: {p.signup})" if p.signup else ""))
        choice = input_fn("Number (or Enter to quit): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(menu):
            preset = menu[int(choice) - 1]
            if preset.local:
                say(f"Start {preset.label} first (it must be reachable at {preset.base_url}), then run setup again.")
                return 2
            value = secret_fn(f"Paste your {preset.env_vars[0]} (input hidden): ").strip()
            if value:
                save_key_to_env(preset.env_vars[0], value, env_path)
                say(f"Saved to {env_path.name} (kept out of config.yaml).")
                found = [(preset, value, preset.env_vars[0])]
    if not found:
        say("\nNothing to configure. Get a free key (Groq: console.groq.com/keys, Google AI Studio: "
            "aistudio.google.com/apikey, OpenRouter: openrouter.ai/keys) and put it in .env or your environment,\n"
            "or install Ollama (ollama.com), run `ollama pull llama3.2:1b` and `ollama pull llama3.1:8b`, then run setup again.")
        return 2

    pool: List[ModelInfo] = []
    keys: Dict[str, Tuple[Preset, str]] = {}
    for preset, key, env_name in found:
        try:
            models = list_models(preset, key, getter)
        except Exception as exc:
            say(f"  {preset.label}: could not list models ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        say(f"  {preset.label}: {len(models)} usable chat models" + (f" (key from {env_name})" if env_name else ""))
        keys[preset.key] = (preset, env_name)
        pool.extend(models)
    if list_only:
        for m in rank_models(pool):
            say(f"    {m.provider:10s} {m.id}")
        return 0
    try:
        plan = assign_tiers(pool, tiers_wanted)
    except ConfigError as exc:
        say(f"\n{exc}. Pull or enable at least two models of different sizes and run setup again.")
        return 2

    tiers_cfg = []
    say("\nProposed tiers (smallest model = fast, largest = frontier):")
    for role, model in plan:
        preset, env_name = keys[model.provider]
        cfg = tier_settings(role, model, preset, env_name)
        tiers_cfg.append(cfg)
        say(f"  {role:9s} {preset.key:10s} {model.id:45s} shadow price ${cfg['price_in']}/${cfg['price_out']} per 1M tokens"
            + (f", {cfg['rpm']:g} requests/min" if cfg["rpm"] else ""))
    if interactive:
        if input_fn("Use these? [Y/n] ").strip().lower() in ("n", "no"):
            say("OK. Edit config.yaml by hand (see configs/live.example.yaml) or rerun with --provider.")
            return 1

    say("\nTesting each tier with one real request (trying alternatives if a model is not available to you)...")
    ranked = rank_models(pool)
    low, high = ranked[0].score, ranked[-1].score
    taken: List[str] = []
    verified: List[Tuple[float, Dict[str, Any]]] = []
    failures = 0
    for (role, first), planned in zip(plan, tiers_cfg):
        order = [first] + [m for m in candidate_order(role, ranked, taken + [first.id], low, high) if m.id != first.id]
        done = False
        for model in order[:4]:
            if model.id in taken:
                continue
            preset, env_name = keys[model.provider]
            cfg = tier_settings(role, model, preset, env_name)
            res = ping_tier(cfg, transport_for(role) if transport_for else None)
            if res["ok"]:
                cfg["logprobs"] = bool(res["logprobs"])
                say(f"  [ ok ] {role:9s} {model.id}: answered {res['text']!r} in {res['latency_ms']:.0f} ms "
                    f"({res['tokens'][0]} prompt + {res['tokens'][1]} completion tokens)"
                    + ("; logprobs available" if res["logprobs"] else ""))
                taken.append(model.id)
                verified.append((model.score, cfg))
                done = True
                break
            say(f"  [FAIL] {role:9s} {model.id}: {res['error']}")
        if not done:
            failures += 1
            verified.append((planned_score(planned, pool), planned))
    if failures and not force:
        say("\nNot writing config.yaml because a tier has no working model (re-run with --force to write it anyway).")
        return 1
    verified.sort(key=lambda sc: sc[0])  # keep tiers ordered smallest to largest even after fallbacks
    names = ["fast", "frontier"] if len(verified) == 2 else ["fast", "balanced", "frontier"]
    tiers_cfg = []
    for name, (_, cfg) in zip(names, verified):
        cfg = dict(cfg)
        cfg["name"] = cfg["profile"] = name
        tiers_cfg.append(cfg)

    write_config(out_path, tiers_cfg)
    say(f"\nWrote {out_path}.")
    say("Next steps:\n"
        "  python -m finops_router status       # what exists and what to do next\n"
        "  python -m finops_router collect      # ask every tier the same labelled questions (resumable)\n"
        "  python -m finops_router train        # learn the router and policy from the real answers\n"
        "  python -m finops_router benchmark    # real-data cost / quality / latency report\n"
        "  python -m finops_router serve        # dashboard + OpenAI-compatible gateway")
    return 0
