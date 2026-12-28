import pytest

from finops_router.config import ConfigError, Settings, TierConfig, default_tiers, load_dotenv, load_settings


def test_defaults_validate():
    s = Settings().validate()
    assert [t.name for t in s.tiers] == ["fast", "balanced", "frontier"]
    assert s.all_sim and s.cascade == "auto"
    assert s.cache_path.endswith("cache.sqlite")


def test_tier_rules():
    with pytest.raises(ConfigError):
        TierConfig(name="custom")  # custom names need an explicit profile
    with pytest.raises(ConfigError):
        TierConfig(name="fast", provider="openai_compat")  # live tiers need base_url and model
    with pytest.raises(ConfigError):
        TierConfig(name="fast", price_in=-1)
    with pytest.raises(ConfigError):
        TierConfig(name="fast", escalate_below=1.5)
    assert TierConfig(name="mini", profile="fast").model == "sim-fast"


def test_validate_rejects_bad_settings():
    with pytest.raises(ConfigError):
        Settings(tiers=[]).validate()
    t = default_tiers()
    with pytest.raises(ConfigError):  # wrong order
        Settings(tiers=[t[2], t[0]]).validate()
    with pytest.raises(ConfigError):  # duplicate names
        Settings(tiers=[t[0], TierConfig(name="fast")]).validate()
    for bad in ({"router_mode": "nope"}, {"embedder": "nope"}, {"target_retention": 0.1},
                {"cache_threshold": 5.0}, {"port": 0}, {"cascade": "maybe"}):
        with pytest.raises(ConfigError):
            Settings(**bad).validate()


def test_env_and_overrides(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no stray .env in cwd
    monkeypatch.setenv("FINOPS_PORT", "9001")
    monkeypatch.setenv("FINOPS_CACHE_THRESHOLD", "0.93")
    monkeypatch.setenv("FINOPS_CASCADE", "off")
    monkeypatch.setenv("FINOPS_API_KEYS", "a, b")
    s = load_settings(overrides={"seed": 7})
    assert (s.port, s.cache_threshold, s.cascade, s.api_keys, s.seed) == (9001, 0.93, "off", ["a", "b"], 7)
    monkeypatch.setenv("FINOPS_PORT", "not-a-number")
    with pytest.raises(ConfigError):
        load_settings()


def test_yaml_config_with_live_tier(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "cache_enabled: false\n"
        "tiers:\n"
        "  - {name: fast, provider: openai_compat, base_url: 'http://x/v1', model: m1, api_key_env: K1}\n"
        "  - {name: frontier, price_in: 2.5, price_out: 10}\n", encoding="utf-8")
    s = load_settings(str(cfg))
    assert s.cache_enabled is False and not s.all_sim
    assert s.tiers[0].provider == "openai_compat" and s.tiers[1].price_out == 10
    bad = tmp_path / "bad.yaml"
    bad.write_text("not_a_setting: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(str(bad))
    bad.write_text("tiers:\n  - {name: fast, bogus: 1}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(str(bad))
    with pytest.raises(ConfigError):
        load_settings(str(tmp_path / "missing.yaml"))


def test_example_configs_load(monkeypatch, tmp_path):
    from finops_router.config import PROJECT_ROOT

    monkeypatch.chdir(tmp_path)
    for name in ("live.example.yaml", "ollama.example.yaml", "two_tier.example.yaml"):
        s = load_settings(str(PROJECT_ROOT / "configs" / name))
        assert len(s.tiers) >= 2
        assert s.all_sim == (name == "two_tier.example.yaml")


def test_dotenv_does_not_override(monkeypatch, tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nFOO_A=1\nexport FOO_B='two'\nFOO_C=\"3\"\nbroken line\n", encoding="utf-8")
    monkeypatch.setenv("FOO_A", "keep")
    for k in ("FOO_B", "FOO_C"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(f)
    import os

    assert os.environ["FOO_A"] == "keep" and os.environ["FOO_B"] == "two" and os.environ["FOO_C"] == "3"
    monkeypatch.delenv("FOO_B")
    monkeypatch.delenv("FOO_C")
    load_dotenv(tmp_path / "does-not-exist")  # silently ignored


def test_live_by_default_needs_a_config_but_demo_does_not(monkeypatch, tmp_path):
    from finops_router import config as config_mod

    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FINOPS_CONFIG", raising=False)
    with pytest.raises(ConfigError, match="setup"):
        load_settings(require_live=True)
    assert load_settings(require_live=True, demo=True).all_sim            # explicit opt-in to the simulation
    assert load_settings().all_sim                                       # library callers are unaffected
    (tmp_path / "config.yaml").write_text(
        "tiers:\n  - {name: fast, provider: openai_compat, base_url: 'http://x/v1', model: a}\n"
        "  - {name: frontier, provider: openai_compat, base_url: 'http://x/v1', model: b}\n", encoding="utf-8")
    live = load_settings(require_live=True)                              # picks up the config written by `setup`
    assert not live.all_sim and [t.model for t in live.tiers] == ["a", "b"]
    assert load_settings(require_live=True, demo=True).all_sim            # --demo ignores it
    assert load_settings().all_sim                                       # still not read implicitly by library calls
    monkeypatch.setenv("FINOPS_CONFIG", str(tmp_path / "config.yaml"))
    assert load_settings(demo=True).all_sim


def test_real_provider_tier_options():
    from finops_router.config import TierConfig

    t = TierConfig(name="fast", provider="openai_compat", base_url="http://x/v1", model="m", rpm=20, logprobs=True,
                   max_tokens=512, temperature=0.0, extra_body={"reasoning_effort": "low"})
    assert (t.rpm, t.logprobs, t.max_tokens, t.extra_body) == (20, True, 512, {"reasoning_effort": "low"})
    for bad in ({"rpm": -1}, {"max_tokens": 0}, {"extra_body": ["x"]}):
        with pytest.raises(ConfigError):
            TierConfig(name="fast", provider="openai_compat", base_url="http://x/v1", model="m", **bad)
    for bad in ({"train_sample": 5}, {"test_sample": 1}, {"shortlist_k": -1}, {"cascade": "nope"}):
        with pytest.raises(ConfigError):
            Settings(**bad).validate()
    assert Settings(cascade="agreement").validate().cascade == "agreement"


def test_dotenv_handles_comments_quotes_bom_and_blanks(monkeypatch, tmp_path):
    import os

    names = ["DE_KEY1", "DE_BLANK", "DE_QUOTED", "DE_SINGLE", "DE_HASH", "DE_FIRST", "DE_EXPORT"]
    for n in names:
        monkeypatch.setenv(n, "x")
        monkeypatch.delenv(n)
    f = tmp_path / ".env"
    f.write_bytes(
        b"\xef\xbb\xbfDE_FIRST=bom-ok\r\n"                              # Notepad saves UTF-8 with a BOM and CRLF
        b"DE_KEY1=gsk_abc123            # https://console.groq.com/keys\r\n"
        b"DE_BLANK=                     # leave blank\r\n"
        b'DE_QUOTED="has # inside"\r\n'
        b"DE_SINGLE='abc'   # note\r\n"
        b"DE_HASH=abc#def\r\n"
        b"export DE_EXPORT=yes\r\n")
    load_dotenv(f)
    assert os.environ["DE_FIRST"] == "bom-ok" and os.environ["DE_KEY1"] == "gsk_abc123"
    assert "DE_BLANK" not in os.environ
    assert os.environ["DE_QUOTED"] == "has # inside" and os.environ["DE_SINGLE"] == "abc"
    assert os.environ["DE_HASH"] == "abc#def" and os.environ["DE_EXPORT"] == "yes"
