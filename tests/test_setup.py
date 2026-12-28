import json

import httpx
import pytest

from finops_router.config import ConfigError, load_settings
from finops_router.providers import ProviderError
from finops_router.setup_wizard import (PRESETS, ModelInfo, assign_tiers, candidate_order, detect, list_models,
                                        rank_models, run_setup, size_score, tier_settings)

GROQ = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-32b",
        "whisper-large-v3", "meta-llama/llama-guard-4-12b", "playai-tts", "groq/compound"]
GEMINI = ["models/gemini-2.5-flash-lite", "models/gemini-2.5-flash", "models/gemini-2.5-pro", "models/text-embedding-004",
          "models/gemini-2.0-flash-live-001", "models/imagen-3.0-generate", "models/gemini-flash-latest",
          "models/gemini-flash-lite-latest"]


def getter_for(table):
    def getter(url, headers):
        if url in table:
            if isinstance(table[url], Exception):
                raise table[url]
            return table[url]
        raise ProviderError(f"HTTP 404: {url}", status=404)

    return getter


def listing(ids):
    return {"data": [{"id": i} for i in ids]}


GROQ_URL = PRESETS["groq"].base_url + "/models"
GEMINI_URL = PRESETS["gemini"].base_url + "/models"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for preset in PRESETS.values():
        for name in preset.env_vars:
            monkeypatch.setenv(name, "x")      # recorded by monkeypatch, so anything setup saves is undone afterwards
            monkeypatch.delenv(name)


def upstream(bad=(), logprob_models=()):
    """A mock chat endpoint: models in `bad` answer 403; only `logprob_models` support logprobs."""
    seen = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body["model"])
        if body["model"] in bad:
            return httpx.Response(403, json={"error": {"message": "model not available on your plan"}})
        if "logprobs" in body and body["model"] not in logprob_models:
            return httpx.Response(400, json={"error": {"message": "logprobs is not supported"}})
        choice = {"message": {"role": "assistant", "content": "ok"}}
        if "logprobs" in body:
            choice["logprobs"] = {"content": [{"token": "ok", "logprob": -0.05}]}
        return httpx.Response(200, json={"usage": {"prompt_tokens": 12, "completion_tokens": 1}, "choices": [choice]})

    handler.seen = seen
    return handler


def test_size_score_orders_models_sensibly():
    order = ["qwen2.5:0.5b", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    scores = [size_score(m) for m in order]
    assert scores == sorted(scores) and size_score("llama-3.1-8b-instant") == pytest.approx(1.903, abs=0.01)
    assert size_score("gemini-2.5-flash-lite") < size_score("gemini-2.5-flash") < size_score("gemini-2.5-pro")
    assert size_score("some-mystery-model") == 2.0 and size_score("mistral-7b") < size_score("mistral-large-latest")
    assert size_score("x", params_b=1.2) == pytest.approx(1.079, abs=0.01)


def test_list_models_filters_non_chat_models_per_provider():
    ids = {m.id for m in list_models(PRESETS["groq"], "k", getter_for({GROQ_URL: listing(GROQ)}))}
    assert ids == {"llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3-32b"}
    gem = {m.id for m in list_models(PRESETS["gemini"], "k", getter_for({GEMINI_URL: listing(GEMINI)}))}
    assert gem == {"gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-flash-latest", "gemini-flash-lite-latest"}


def test_openrouter_free_models_get_real_prices_from_their_paid_siblings():
    data = {"data": [
        {"id": "meta-llama/llama-3.3-70b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "meta-llama/llama-3.3-70b-instruct", "pricing": {"prompt": "0.00000013", "completion": "0.00000038"}},
        {"id": "mistralai/mistral-7b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "openai/gpt-4o", "pricing": {"prompt": "0.0000025", "completion": "0.00001"}}]}
    got = {m.id: m for m in list_models(PRESETS["openrouter"], "k", getter_for({PRESETS["openrouter"].base_url + "/models": data}))}
    assert set(got) == {"meta-llama/llama-3.3-70b-instruct:free", "mistralai/mistral-7b-instruct:free"}
    big = got["meta-llama/llama-3.3-70b-instruct:free"]
    assert (big.price_in, big.price_out) == (0.13, 0.38) and got["mistralai/mistral-7b-instruct:free"].price_in is None
    cfg = tier_settings("frontier", big, PRESETS["openrouter"], "OPENROUTER_API_KEY")
    assert (cfg["price_in"], cfg["price_out"]) == (0.13, 0.38)                      # real list price, not a default
    cfg2 = tier_settings("fast", got["mistralai/mistral-7b-instruct:free"], PRESETS["openrouter"], "OPENROUTER_API_KEY")
    assert (cfg2["price_in"], cfg2["price_out"]) == (0.05, 0.20)                    # no catalogue price: labelled default


def test_ollama_models_come_from_api_tags_with_parameter_sizes():
    tags = {"models": [{"name": "llama3.2:1b", "details": {"parameter_size": "1.2B"}},
                       {"name": "llama3.1:8b", "details": {"parameter_size": "8.0B"}},
                       {"name": "qwen2.5:0.5b", "details": {"parameter_size": "494M"}},
                       {"name": "nomic-embed-text:latest", "details": {"parameter_size": "137M"}}]}
    models = {m.id: m for m in list_models(PRESETS["ollama"], "", getter_for({"http://localhost:11434/api/tags": tags}))}
    assert set(models) == {"llama3.2:1b", "llama3.1:8b", "qwen2.5:0.5b"}
    assert models["qwen2.5:0.5b"].params_b == pytest.approx(0.494) and models["llama3.1:8b"].params_b == 8.0
    only_v1 = getter_for({"http://localhost:11434/v1/models": listing(["llama3.2:1b", "llama3.1:8b"])})
    assert {m.id for m in list_models(PRESETS["ollama"], "", only_v1)} == {"llama3.2:1b", "llama3.1:8b"}


def models_of(*ids, provider="groq"):
    return [ModelInfo(i, provider) for i in ids]


def test_assign_tiers_and_stable_aliases():
    pool = models_of("llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3-32b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b")
    plan = assign_tiers(pool)
    assert [(r, m.id) for r, m in plan] == [("fast", "llama-3.1-8b-instant"), ("balanced", "llama-3.3-70b-versatile"),
                                           ("frontier", "openai/gpt-oss-120b")]     # plain 70B beats a thinking 32B
    assert [r for r, _ in assign_tiers(pool, 2)] == ["fast", "frontier"]
    assert [r for r, _ in assign_tiers(pool[:2])] == ["fast", "frontier"]
    with pytest.raises(ConfigError):
        assign_tiers(pool[:1])
    flash = models_of("gemini-2.5-flash-preview-05-20", "gemini-flash-latest", "gemini-2.5-flash-001")
    assert rank_models(flash)[0].id == "gemini-flash-latest"                         # alias beats previews and snapshots


def test_candidate_order_offers_alternatives():
    pool = rank_models(models_of("a-1b", "b-8b", "c-32b", "d-70b", "e-120b"))
    low, high = pool[0].score, pool[-1].score
    assert [m.id for m in candidate_order("frontier", pool, [], low, high)][:2] == ["e-120b", "d-70b"]
    assert [m.id for m in candidate_order("fast", pool, ["a-1b"], low, high)][0] == "b-8b"
    assert candidate_order("balanced", pool, [], low, high)[0].id == "b-8b"       # log-scale midpoint of 1B..120B is ~11B
    assert len(candidate_order("frontier", pool, [], low, high, limit=2)) == 2


def test_reasoning_models_get_room_to_think():
    groq = tier_settings("frontier", ModelInfo("openai/gpt-oss-120b", "groq"), PRESETS["groq"], "GROQ_API_KEY")
    assert groq["max_tokens"] == 512 and groq["extra_body"] == {"reasoning_effort": "low"}
    plain = tier_settings("fast", ModelInfo("llama-3.1-8b-instant", "groq"), PRESETS["groq"], "GROQ_API_KEY")
    assert "max_tokens" not in plain and "extra_body" not in plain and plain["rpm"] == 20


def test_detect_uses_env_keys_and_probes_local_servers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("GROQ_API_KEY", "  ")                                          # blank counts as missing
    found = detect(PRESETS, getter=getter_for({"http://localhost:11434/v1/models": listing(["m"])}))
    assert [(p.key, k, e) for p, k, e in found] == [("gemini", "g-key", "GEMINI_API_KEY"), ("ollama", "", "")]
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "alt")                                       # alias accepted
    assert [(p.key, e) for p, k, e in detect(PRESETS, ["gemini"], getter_for({}))] == [("gemini", "GOOGLE_API_KEY")]


def test_setup_writes_a_valid_config_and_detects_logprobs(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    handler = upstream(logprob_models={"openai/gpt-oss-120b"})
    out, lines = tmp_path / "config.yaml", []
    code = run_setup(assume_yes=True, out_path=out, say=lines.append, getter=getter_for({GROQ_URL: listing(GROQ)}),
                     transport_for=lambda role: httpx.MockTransport(handler), env_path=tmp_path / ".env")
    assert code == 0 and out.exists() and any("[ ok ] fast" in ln for ln in lines)
    s = load_settings(str(out))
    assert [t.name for t in s.tiers] == ["fast", "balanced", "frontier"] and not s.all_sim
    assert [t.model for t in s.tiers] == ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    assert s.tiers[0].api_key_env == "GROQ_API_KEY" and s.tiers[0].rpm == 20 and s.tiers[0].logprobs is False
    assert s.tiers[2].logprobs is True and s.tiers[2].max_tokens == 512 and s.tiers[2].extra_body == {"reasoning_effort": "low"}
    assert "gk" not in out.read_text(encoding="utf-8")                                # keys never go into config.yaml
    run_setup(assume_yes=True, out_path=out, say=lambda m: None, getter=getter_for({GROQ_URL: listing(GROQ)}),
              transport_for=lambda role: httpx.MockTransport(handler), env_path=tmp_path / ".env")
    assert (tmp_path / "config.yaml.bak").exists()


def test_setup_falls_back_when_the_largest_model_is_not_available_to_you(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    handler = upstream(bad={"openai/gpt-oss-120b"})
    out, lines = tmp_path / "config.yaml", []
    code = run_setup(assume_yes=True, out_path=out, say=lines.append, getter=getter_for({GROQ_URL: listing(GROQ)}),
                     transport_for=lambda role: httpx.MockTransport(handler), env_path=tmp_path / ".env")
    s = load_settings(str(out))
    assert code == 0 and s.tiers[2].model == "llama-3.3-70b-versatile"
    assert any("[FAIL] frontier  openai/gpt-oss-120b" in ln for ln in lines)
    assert [t.profile for t in s.tiers] == ["fast", "balanced", "frontier"]
    assert len({t.model for t in s.tiers}) == 3


def test_setup_refuses_to_write_a_broken_config_unless_forced(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    dead = lambda request: httpx.Response(401, json={"error": {"message": "invalid api key"}})
    out = tmp_path / "config.yaml"
    kw = dict(assume_yes=True, out_path=out, say=lambda m: None, getter=getter_for({GROQ_URL: listing(GROQ)}),
              transport_for=lambda role: httpx.MockTransport(dead), env_path=tmp_path / ".env")
    assert run_setup(**kw) == 1 and not out.exists()
    assert run_setup(force=True, **kw) == 0 and out.exists()


def test_setup_with_nothing_available(tmp_path):
    lines = []
    assert run_setup(assume_yes=True, out_path=tmp_path / "c.yaml", say=lines.append, getter=getter_for({}),
                     env_path=tmp_path / ".env") == 2
    assert any("ollama" in ln.lower() and "groq" in ln.lower() for ln in lines)
    one = getter_for({GROQ_URL: listing(["llama-3.1-8b-instant", "whisper-large-v3"])})
    import os

    os.environ["GROQ_API_KEY"] = "gk"                                                  # restored by the autouse fixture
    assert run_setup(assume_yes=True, out_path=tmp_path / "c.yaml", say=lines.append, getter=one, env_path=tmp_path / ".env") == 2
    assert not (tmp_path / "c.yaml").exists()


def test_setup_asks_for_a_key_and_stores_it_in_dotenv_only(tmp_path):
    answers = iter(["2"])                                                              # menu choice: Gemini
    lines = []
    code = run_setup(
        out_path=tmp_path / "config.yaml", env_path=tmp_path / ".env", say=lines.append,
        input_fn=lambda prompt: next(answers, "y"), secret_fn=lambda prompt: "pasted-key",
        getter=getter_for({GEMINI_URL: listing(GEMINI)}), transport_for=lambda role: httpx.MockTransport(upstream()))
    assert code == 0
    assert "GEMINI_API_KEY=pasted-key" in (tmp_path / ".env").read_text(encoding="utf-8")
    cfg = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "pasted-key" not in cfg and "GEMINI_API_KEY" in cfg and "generativelanguage.googleapis.com" in cfg
    models = [t.model for t in load_settings(str(tmp_path / "config.yaml")).tiers]
    assert models[0].endswith("lite-latest") or "lite" in models[0] and "pro" in models[-1]


def test_setup_list_only_prints_models_without_writing(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    lines = []
    assert run_setup(assume_yes=True, list_only=True, out_path=tmp_path / "c.yaml", say=lines.append,
                     getter=getter_for({GROQ_URL: listing(GROQ)})) == 0
    assert any("llama-3.1-8b-instant" in ln for ln in lines) and not (tmp_path / "c.yaml").exists()


def test_ping_gives_thinking_models_more_room(monkeypatch):
    from finops_router.setup_wizard import ping_tier

    monkeypatch.setenv("GROQ_API_KEY", "gk")

    def handler(request):
        body = json.loads(request.content)
        content = "ok" if (body.get("max_tokens") or 0) >= 1024 else ""
        msg = {"role": "assistant", "content": content, **({"reasoning": "..."} if not content else {})}
        return httpx.Response(200, json={"usage": {"prompt_tokens": 9, "completion_tokens": 1}, "choices": [{"message": msg}]})

    cfg = tier_settings("fast", ModelInfo("mystery-model", "groq"), PRESETS["groq"], "GROQ_API_KEY")
    assert "max_tokens" not in cfg
    res = ping_tier(cfg, httpx.MockTransport(handler))
    assert res["ok"] and cfg["max_tokens"] == 1024                       # tuned in place, then written to config.yaml


def test_ping_drops_a_reasoning_effort_the_endpoint_rejects(monkeypatch):
    from finops_router.setup_wizard import ping_tier

    monkeypatch.setenv("GEMINI_API_KEY", "gk")

    def handler(request):
        body = json.loads(request.content)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown name \"reasoning_effort\": Cannot find field."}})
        return httpx.Response(200, json={"usage": {"prompt_tokens": 9, "completion_tokens": 1},
                                         "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    cfg = tier_settings("frontier", ModelInfo("gemini-2.5-flash", "gemini"), PRESETS["gemini"], "GEMINI_API_KEY")
    assert cfg["max_tokens"] == 1024 and cfg["extra_body"] == {"reasoning_effort": "low"}
    assert ping_tier(cfg, httpx.MockTransport(handler))["ok"] and "extra_body" not in cfg


def test_cheap_tiers_avoid_thinking_models_when_a_plain_one_exists():
    pool = models_of("openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b")
    plan = dict(assign_tiers(pool))
    assert plan["fast"].id == "llama-3.1-8b-instant" and plan["balanced"].id == "llama-3.3-70b-versatile"
    assert plan["frontier"].id == "openai/gpt-oss-120b"
    only_thinking = models_of("qwen/qwen3-32b", "openai/gpt-oss-120b")
    assert [m.id for _, m in assign_tiers(only_thinking)] == ["qwen/qwen3-32b", "openai/gpt-oss-120b"]   # still works


def test_local_servers_get_long_timeouts():
    cfg = tier_settings("fast", ModelInfo("llama3.2:1b", "ollama", 1.2), PRESETS["ollama"], "")
    assert cfg["timeout_s"] == 300.0 and cfg["rpm"] == 0 and cfg["api_key_env"] == ""
    assert "timeout_s" not in tier_settings("fast", ModelInfo("m-8b", "groq"), PRESETS["groq"], "GROQ_API_KEY")


def test_setup_finds_keys_saved_in_a_dotenv_file_without_exporting_them(tmp_path):
    import os

    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=gsk_from_file   # pasted from the console\n", encoding="utf-8")
    assert "GROQ_API_KEY" not in os.environ
    out = tmp_path / "config.yaml"
    code = run_setup(assume_yes=True, out_path=out, env_path=env, say=lambda m: None,
                     getter=getter_for({GROQ_URL: listing(GROQ)}),
                     transport_for=lambda role: httpx.MockTransport(upstream()))
    assert code == 0 and out.exists() and os.environ["GROQ_API_KEY"] == "gsk_from_file"
    assert load_settings(str(out)).tiers[0].api_key_env == "GROQ_API_KEY"
