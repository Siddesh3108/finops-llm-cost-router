"""Configuration: tiers, shadow prices, paths and runtime options.

Everything has a working default, so the project runs with zero configuration.
Optional overrides come from (lowest to highest priority):
  1. a YAML/JSON file (``--config`` or ``FINOPS_CONFIG``)
  2. ``FINOPS_*`` environment variables (a ``.env`` file is read automatically)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("fast", "balanced", "frontier")  # capability classes, cheapest first
ROUTER_MODES = ("learned", "heuristic", "frontier", "cheapest")
EMBEDDERS = ("tfidf_svd", "fastembed", "hashing")
GBM_BACKENDS = ("auto", "lightgbm", "sklearn")
CASCADE_MODES = ("auto", "off", "confidence", "agreement")
PROVIDERS = ("sim", "openai_compat")


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


@dataclass
class TierConfig:
    """One model tier (a backend plus its price list).

    ``price_in`` / ``price_out`` are *shadow prices* in USD per 1M tokens. They are
    what the same tokens would cost on a paid plan, so FinOps savings stay
    meaningful even when the free tier bills you nothing.
    """

    name: str
    profile: str = ""  # capability class: fast | balanced | frontier (defaults to name)
    provider: str = "sim"  # sim | openai_compat
    model: str = ""
    price_in: float = 0.0
    price_out: float = 0.0
    base_url: str = ""
    api_key_env: str = ""
    timeout_s: float = 30.0
    max_retries: int = 1
    escalate_below: float = 0.0  # cascade: escalate if reported confidence is below this (0 = off)
    # real-provider knobs (provider == "openai_compat")
    rpm: float = 0.0  # max requests per minute for this tier (0 = unlimited); keeps free tiers happy
    logprobs: bool = False  # request token log-probs and use them as the tier's confidence signal
    max_tokens: Optional[int] = None  # per-tier completion cap; overrides the caller's (reasoning models need room)
    temperature: Optional[float] = None  # per-tier temperature; overrides the caller's
    extra_body: Dict[str, Any] = field(default_factory=dict)  # merged into every request, e.g. {"reasoning_effort": "low"}
    # simulation knobs (only used when provider == "sim")
    sim_latency_base_ms: float = 200.0
    sim_latency_per_token_ms: float = 4.0
    sim_latency_sigma: float = 0.35
    sim_output_tokens: int = 60
    sim_error_rate: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ConfigError("every tier needs a non-empty string 'name'")
        if not self.profile:
            self.profile = self.name
        if self.profile not in PROFILES:
            raise ConfigError(
                f"tier '{self.name}': profile must be one of {PROFILES} (got '{self.profile}'). "
                "Set 'profile' explicitly when the tier name is custom."
            )
        if self.provider not in PROVIDERS:
            raise ConfigError(f"tier '{self.name}': provider must be one of {PROVIDERS}")
        if not self.model:
            self.model = f"sim-{self.profile}" if self.provider == "sim" else ""
        if self.provider == "openai_compat" and (not self.base_url or not self.model):
            raise ConfigError(f"tier '{self.name}': openai_compat tiers need 'base_url' and 'model'")
        if self.price_in < 0 or self.price_out < 0:
            raise ConfigError(f"tier '{self.name}': prices must be >= 0")
        if self.max_retries < 0:
            raise ConfigError(f"tier '{self.name}': max_retries must be >= 0")
        if self.rpm < 0:
            raise ConfigError(f"tier '{self.name}': rpm must be >= 0")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ConfigError(f"tier '{self.name}': max_tokens must be >= 1")
        if not isinstance(self.extra_body, dict):
            raise ConfigError(f"tier '{self.name}': extra_body must be a mapping")
        if not 0.0 <= self.escalate_below <= 1.0:
            raise ConfigError(f"tier '{self.name}': escalate_below must be within [0, 1]")


def default_tiers() -> List[TierConfig]:
    """Three illustrative tiers. Prices are placeholders: edit them to your real rate card."""
    return [
        TierConfig(
            name="fast", price_in=0.05, price_out=0.20,
            sim_latency_base_ms=150, sim_latency_per_token_ms=3.0, sim_output_tokens=40,
        ),
        TierConfig(
            name="balanced", price_in=0.30, price_out=1.20,
            sim_latency_base_ms=350, sim_latency_per_token_ms=6.0, sim_output_tokens=80,
        ),
        TierConfig(
            name="frontier", price_in=2.50, price_out=10.00,
            sim_latency_base_ms=700, sim_latency_per_token_ms=12.0, sim_output_tokens=120,
        ),
    ]


@dataclass
class Settings:
    tiers: List[TierConfig] = field(default_factory=default_tiers)
    data_dir: str = str(PROJECT_ROOT / "data" / "banking77")
    artifacts_dir: str = str(PROJECT_ROOT / "artifacts")
    reports_dir: str = str(PROJECT_ROOT / "reports")
    recordings_dir: str = str(PROJECT_ROOT / "data" / "recordings")  # real model outputs collected by `collect`
    cache_path: str = str(PROJECT_ROOT / "data" / "cache.sqlite")  # ":memory:" disables persistence
    cache_enabled: bool = True
    cache_threshold: Optional[float] = None  # None -> calibrated automatically at training time
    cache_ttl_s: Optional[float] = None  # None -> entries never expire
    cache_max_entries: int = 50_000
    cache_min_confidence: float = 0.0  # only cache answers whose reported confidence >= this
    cache_target_precision: float = 0.95  # used to calibrate the semantic threshold
    router_mode: str = "learned"  # learned | heuristic | frontier | cheapest
    target_retention: float = 0.98  # router keeps >= this share of all-frontier accuracy
    cascade: str = "auto"  # auto (best policy found on real data) | off | confidence | agreement
    train_sample: int = 200  # `collect`: labelled train queries sent to every tier (router training data)
    test_sample: int = 150  # `collect`: labelled test queries sent to every tier (benchmark data)
    shortlist_k: int = 10  # classification prompts show this many candidate intents (0 = all 77)
    embedder: str = "tfidf_svd"  # tfidf_svd | fastembed | hashing
    embed_model: str = "BAAI/bge-small-en-v1.5"  # only for embedder=fastembed
    gbm_backend: str = "auto"  # auto | lightgbm | sklearn
    sim_realtime: bool = False  # sleep for the simulated latency (live demos)
    fallback_to_sim: bool = False  # if every live tier fails, answer from the local stand-in
    api_keys: List[str] = field(default_factory=list)  # gateway clients' bearer tokens (empty = open)
    admin_token: str = ""  # bearer token for /admin/* (empty = open)
    seed: int = 42
    host: str = "127.0.0.1"
    port: int = 8000

    # ---- helpers -------------------------------------------------------
    @property
    def all_sim(self) -> bool:
        return all(t.provider == "sim" for t in self.tiers)

    def public_dict(self) -> Dict[str, Any]:
        """Settings safe to expose over the admin API (no secrets)."""
        return {
            "tiers": [
                {
                    "name": t.name, "profile": t.profile, "provider": t.provider, "model": t.model,
                    "price_in_per_mtok": t.price_in, "price_out_per_mtok": t.price_out,
                    "escalate_below": t.escalate_below, "rpm": t.rpm, "logprobs": t.logprobs,
                }
                for t in self.tiers
            ],
            "cache_enabled": self.cache_enabled,
            "cache_threshold": self.cache_threshold,
            "cache_ttl_s": self.cache_ttl_s,
            "cache_max_entries": self.cache_max_entries,
            "cache_min_confidence": self.cache_min_confidence,
            "router_mode": self.router_mode,
            "target_retention": self.target_retention,
            "cascade": self.cascade,
            "shortlist_k": self.shortlist_k,
            "embedder": self.embedder,
            "gbm_backend": self.gbm_backend,
            "sim_realtime": self.sim_realtime,
            "fallback_to_sim": self.fallback_to_sim,
            "auth_enabled": bool(self.api_keys),
            "admin_auth_enabled": bool(self.admin_token),
        }

    def validate(self) -> "Settings":
        if not self.tiers:
            raise ConfigError("at least one tier is required")
        names = [t.name for t in self.tiers]
        if len(set(names)) != len(names):
            raise ConfigError(f"tier names must be unique: {names}")
        order = [PROFILES.index(t.profile) for t in self.tiers]
        if any(b <= a for a, b in zip(order, order[1:])):
            raise ConfigError(
                "tiers must be listed cheapest to most capable with strictly increasing profiles "
                f"{PROFILES}; got {[t.profile for t in self.tiers]}"
            )
        if self.router_mode not in ROUTER_MODES:
            raise ConfigError(f"router_mode must be one of {ROUTER_MODES}")
        if self.cascade not in CASCADE_MODES:
            raise ConfigError(f"cascade must be one of {CASCADE_MODES}")
        if self.embedder not in EMBEDDERS:
            raise ConfigError(f"embedder must be one of {EMBEDDERS}")
        if self.gbm_backend not in GBM_BACKENDS:
            raise ConfigError(f"gbm_backend must be one of {GBM_BACKENDS}")
        if not 0.5 <= self.target_retention <= 1.0:
            raise ConfigError("target_retention must be within [0.5, 1.0]")
        if not 0.5 <= self.cache_target_precision <= 1.0:
            raise ConfigError("cache_target_precision must be within [0.5, 1.0]")
        if self.cache_threshold is not None and not 0.0 < self.cache_threshold <= 1.5:
            raise ConfigError("cache_threshold must be within (0, 1.5]")
        if self.train_sample < 20 or self.test_sample < 10:
            raise ConfigError("train_sample must be >= 20 and test_sample >= 10")
        if self.shortlist_k < 0:
            raise ConfigError("shortlist_k must be >= 0")
        if self.cache_max_entries < 1:
            raise ConfigError("cache_max_entries must be >= 1")
        if not 0 < int(self.port) < 65536:
            raise ConfigError("port must be within 1..65535")
        for attr in ("data_dir", "artifacts_dir", "reports_dir", "recordings_dir", "cache_path"):
            value = getattr(self, attr)
            if value != ":memory:" and not os.path.isabs(value):
                setattr(self, attr, str(PROJECT_ROOT / value))
        return self


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on", "y")


def _opt_float(v: Any) -> Optional[float]:
    if v is None or str(v).strip().lower() in ("", "none", "null", "auto"):
        return None
    return float(v)


def _csv(v: Any) -> List[str]:
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in str(v).split(",") if x.strip()]


_ENV: Dict[str, Any] = {
    "FINOPS_DATA_DIR": ("data_dir", str),
    "FINOPS_ARTIFACTS_DIR": ("artifacts_dir", str),
    "FINOPS_REPORTS_DIR": ("reports_dir", str),
    "FINOPS_RECORDINGS_DIR": ("recordings_dir", str),
    "FINOPS_TRAIN_SAMPLE": ("train_sample", int),
    "FINOPS_TEST_SAMPLE": ("test_sample", int),
    "FINOPS_SHORTLIST_K": ("shortlist_k", int),
    "FINOPS_CACHE_PATH": ("cache_path", str),
    "FINOPS_CACHE_ENABLED": ("cache_enabled", _bool),
    "FINOPS_CACHE_THRESHOLD": ("cache_threshold", _opt_float),
    "FINOPS_CACHE_TTL_S": ("cache_ttl_s", _opt_float),
    "FINOPS_CACHE_MAX_ENTRIES": ("cache_max_entries", int),
    "FINOPS_CACHE_MIN_CONFIDENCE": ("cache_min_confidence", float),
    "FINOPS_CACHE_TARGET_PRECISION": ("cache_target_precision", float),
    "FINOPS_ROUTER_MODE": ("router_mode", str),
    "FINOPS_TARGET_RETENTION": ("target_retention", float),
    "FINOPS_CASCADE": ("cascade", str),
    "FINOPS_EMBEDDER": ("embedder", str),
    "FINOPS_EMBED_MODEL": ("embed_model", str),
    "FINOPS_GBM_BACKEND": ("gbm_backend", str),
    "FINOPS_SIM_REALTIME": ("sim_realtime", _bool),
    "FINOPS_FALLBACK_TO_SIM": ("fallback_to_sim", _bool),
    "FINOPS_API_KEYS": ("api_keys", _csv),
    "FINOPS_ADMIN_TOKEN": ("admin_token", str),
    "FINOPS_SEED": ("seed", int),
    "FINOPS_HOST": ("host", str),
    "FINOPS_PORT": ("port", int),
}


def _parse_env_value(raw: str) -> str:
    if re.match(r"\s+#", raw):  # "KEY=   # comment": nothing but a comment after the equals sign
        return ""
    v = raw.strip()
    if v[:1] in ("'", '"'):
        end = v.find(v[0], 1)
        return v[1:end] if end != -1 else v[1:]
    m = re.search(r"\s#", v)  # an inline comment starts at whitespace followed by '#'
    return (v[: m.start()] if m else v).strip()


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines; # comments; quotes; UTF-8 with or without BOM).
    Existing environment variables win, and blank values are ignored."""
    try:
        if not path.is_file():
            return
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[7:].strip()
            value = _parse_env_value(value)
            if key and value and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def _read_config_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ConfigError("PyYAML is required for YAML configs: pip install pyyaml") from exc
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _coerce(key: str, value: Any, caster: Callable[[Any], Any]) -> Any:
    try:
        return caster(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid value for {key}: {value!r}") from exc


LIVE_HELP = (
    "No real model providers are configured yet. Run:  python -m finops_router setup\n"
    "(it finds your free-tier keys or a local Ollama server and writes config.yaml). "
    "To try the simulated offline demo instead, add --demo."
)


def load_settings(config_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None,
                  demo: bool = False, require_live: bool = False) -> Settings:
    """Build validated Settings from defaults + file + environment + explicit overrides.

    ``require_live`` is what the command line uses: it picks up ``config.yaml`` written by ``setup``
    and refuses to continue unless real providers are configured (the simulated stand-ins only run
    with ``demo=True``). Library and test callers leave both flags off.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(Path.cwd() / ".env")

    settings = Settings()
    # an explicit path is always honoured; the environment variable and config.yaml are only picked up in live mode
    cfg_path = config_path or (None if demo else os.environ.get("FINOPS_CONFIG"))
    if require_live and not demo and not cfg_path:
        default = PROJECT_ROOT / "config.yaml"
        if default.is_file():
            cfg_path = str(default)
    data: Dict[str, Any] = _read_config_file(Path(cfg_path)) if cfg_path else {}

    tiers_raw = data.pop("tiers", None)
    known = {f.name for f in fields(Settings)}
    for key, value in data.items():
        if key not in known:
            raise ConfigError(f"unknown setting '{key}' in config file (known: {sorted(known)})")
        setattr(settings, key, value)
    if tiers_raw is not None:
        tier_fields = {f.name for f in fields(TierConfig)}
        tiers: List[TierConfig] = []
        for item in tiers_raw:
            if not isinstance(item, dict):
                raise ConfigError("each entry under 'tiers' must be a mapping")
            unknown = set(item) - tier_fields
            if unknown:
                raise ConfigError(f"tier '{item.get('name')}': unknown keys {sorted(unknown)}")
            tiers.append(TierConfig(**item))
        settings.tiers = tiers

    for env_name, (attr, caster) in _ENV.items():
        if env_name in os.environ and os.environ[env_name] != "":
            setattr(settings, attr, _coerce(env_name, os.environ[env_name], caster))

    for key, value in (overrides or {}).items():
        if key not in known:
            raise ConfigError(f"unknown override '{key}'")
        setattr(settings, key, value)

    settings.validate()
    if require_live and not demo and settings.all_sim:
        raise ConfigError(LIVE_HELP)
    if demo and not settings.all_sim:
        raise ConfigError("--demo runs the simulated models, but this config defines live tiers. "
                          "Drop --demo to use them, or drop --config.")
    return settings
