"""Shared fixtures. Tests are hermetic: they build Settings() directly (no .env, no FINOPS_* env)."""
import pytest

from finops_router.config import Settings
from finops_router.data import load_banking77
from finops_router.factory import build_gateway
from finops_router.training import load_or_train

SYSTEM = "You are a helpful banking support assistant."


@pytest.fixture(scope="session")
def data():
    return load_banking77()


@pytest.fixture(scope="session")
def settings():
    return Settings(cache_path=":memory:").validate()


@pytest.fixture(scope="session")
def artifacts(settings, data):
    # trains once (about 40 s on one core), then is reused from ./artifacts on later runs
    return load_or_train(settings, data)


@pytest.fixture()
def gateway(settings, artifacts):
    gw = build_gateway(settings, artifacts, cache_path=":memory:")
    yield gw
    gw.close()


@pytest.fixture()
def msgs():
    def make(query, system=SYSTEM):
        out = [{"role": "user", "content": query}]
        return ([{"role": "system", "content": system}] + out) if system else out

    return make


@pytest.fixture()
def restore_router(artifacts):
    """Tests that recalibrate mutate the session-wide router; put it back afterwards."""
    r = artifacts.router
    saved = (dict(r.taus), dict(r.taus_cascade))
    yield r
    r.taus, r.taus_cascade = saved


# --------------------------------------------------------------------------- real-provider test helpers
@pytest.fixture()
def llm(artifacts):
    """Start local OpenAI-compatible test servers (see fake_llm.py). Stopped automatically after the test."""
    from fake_llm import RunningServer, create_fake_llm, default_models

    started = []

    def start(models=None, api_key=""):
        app = create_fake_llm(models or default_models(1.0), artifacts.standins, artifacts.labels, api_key)
        srv = RunningServer(app)
        srv.__enter__()
        srv.app = app
        started.append(srv)
        return srv

    yield start
    for srv in started:
        srv.__exit__(None, None, None)


def live_tiers(base_url, models=("tiny-1b", "mid-8b", "big-70b"), key_env="FAKE_KEY", rpm=0.0, **kw):
    from finops_router.config import TierConfig

    prices = ((0.05, 0.20), (0.30, 1.20), (2.50, 10.00))
    names = ("fast", "balanced", "frontier")
    return [TierConfig(name=n, profile=n, provider="openai_compat", base_url=base_url, model=m, api_key_env=key_env,
                       price_in=pi, price_out=po, rpm=rpm, **kw)
            for n, m, (pi, po) in zip(names, models, prices)]


@pytest.fixture(scope="session")
def live_artifacts_dir(tmp_path_factory):
    # shared so the embedder/cache calibration (a few seconds) is built once, not once per test
    return str(tmp_path_factory.mktemp("live_artifacts"))


@pytest.fixture()
def live_settings(tmp_path, monkeypatch, live_artifacts_dir):
    """Settings for live tiers that talk to a local test server; recordings and reports live in tmp_path."""
    monkeypatch.setenv("FAKE_KEY", "k")

    def make(srv, **kw):
        tier_kw = kw.pop("tier_kw", {})
        return Settings(tiers=live_tiers(srv.base_url, **tier_kw), recordings_dir=str(tmp_path / "rec"),
                        artifacts_dir=kw.pop("artifacts_dir", live_artifacts_dir), reports_dir=str(tmp_path / "rep"),
                        cache_path=":memory:", **kw).validate()

    return make
