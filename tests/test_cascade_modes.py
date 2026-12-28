import pytest

from finops_router.cache import SemanticCache
from finops_router.config import default_tiers
from finops_router.gateway import BadRequest, Gateway, RuntimeConfig
from finops_router.metrics import MetricsCollector
from finops_router.providers import ProviderResult
from finops_router.router import HeuristicRouter, StaticRouter

LABELS = ["card_arrival", "lost_or_stolen_card", "pin_blocked"]
CLASSIFY = [{"role": "system", "content": "Pick one.\n\nCandidate intents:\n- card_arrival\n- pin_blocked"},
            {"role": "user", "content": "where is my card"}]


class Scripted:
    """A provider that replays a fixed list of (text, confidence) answers."""

    simulated = False

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def complete(self, messages, **params):
        text, conf = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return ProviderResult(text=text, prompt_tokens=100, completion_tokens=5, latency_ms=10.0, model="m", confidence=conf)


@pytest.fixture()
def build(artifacts):
    def make(fast, balanced, frontier, mode, esc=None, two_tiers=False):
        tiers = default_tiers()
        provs = {"fast": Scripted(fast), "balanced": Scripted(balanced), "frontier": Scripted(frontier)}
        if two_tiers:
            tiers = [tiers[0], tiers[2]]
            provs = {k: v for k, v in provs.items() if k != "balanced"}
        routers = {"frontier": StaticRouter(tiers, "frontier"), "cheapest": StaticRouter(tiers, "cheapest"),
                   "heuristic": HeuristicRouter(tiers)}
        rt = RuntimeConfig(router_mode="cheapest", cascade_mode=mode, escalate_below=esc or {})
        gw = Gateway(tiers, provs, artifacts.embedder, SemanticCache(dim=artifacts.embedder.dim), routers,
                     MetricsCollector(), LABELS, rt, guards=artifacts.guards)
        return gw, provs

    return make


def test_agreement_accepts_when_two_cheap_tiers_agree(build):
    gw, p = build([("card_arrival", None)], [("card_arrival", None)], [("pin_blocked", None)], "agreement")
    r = gw.handle(CLASSIFY, task="classify", truth="card_arrival")
    assert [c.tier for c in r.calls] == ["fast", "balanced"] and r.served_by == "balanced" and r.escalations == 1
    assert r.label == "card_arrival" and r.correct is True and p["frontier"].calls == 0
    assert r.cost_usd == pytest.approx(sum(c.cost_usd for c in r.calls))


def test_agreement_escalates_to_the_top_tier_on_disagreement(build):
    gw, p = build([("card_arrival", None)], [("pin_blocked", None)], [("pin_blocked", None)], "agreement")
    r = gw.handle(CLASSIFY, task="classify", truth="pin_blocked")
    assert [c.tier for c in r.calls] == ["fast", "balanced", "frontier"] and r.served_by == "frontier"
    assert r.escalations == 2 and r.correct is True


def test_unusable_answers_never_count_as_agreement(build):
    gw, _ = build([("I am not sure", None)], [("I am not sure", None)], [("card_arrival", None)], "agreement")
    r = gw.handle(CLASSIFY, task="classify")
    assert r.served_by == "frontier" and r.label == "card_arrival"


def test_agreement_only_verifies_classification_requests(build):
    gw, p = build([("hello", None)], [("hello", None)], [("hello", None)], "agreement")
    r = gw.handle([{"role": "user", "content": "tell me a joke"}])       # free-form chat: nothing to compare
    assert len(r.calls) == 1 and r.served_by == "fast" and p["balanced"].calls == 0


def test_guards_send_hard_prompts_straight_to_the_top_tier(build):
    gw, p = build([("card_arrival", None)], [("card_arrival", None)], [("card_arrival", None)], "agreement")
    hard = [{"role": "system", "content": "- card_arrival"},
            {"role": "user", "content": "Explain step by step and analyze why ```def f(): pass``` fails, then debug it"}]
    r = gw.handle(hard, task="classify")
    assert [c.tier for c in r.calls] == ["frontier"] and r.router_guard == "heuristic"


def test_forced_tier_skips_verification(build):
    gw, p = build([("card_arrival", None)], [("pin_blocked", None)], [("pin_blocked", None)], "agreement")
    r = gw.handle(CLASSIFY, task="classify", model="fast")
    assert [c.tier for c in r.calls] == ["fast"] and r.escalations == 0


def test_agreement_needs_three_tiers(build):
    gw, p = build([("card_arrival", None)], [], [("pin_blocked", None)], "agreement", two_tiers=True)
    assert gw._effective_cascade() == "off"
    assert len(gw.handle(CLASSIFY, task="classify").calls) == 1
    with pytest.raises(BadRequest):
        gw.update_runtime({"cascade_mode": "agreement"})


def test_confidence_mode_treats_unparseable_answers_as_untrustworthy(build):
    esc = {"fast": 0.5, "balanced": 0.5, "frontier": 0.0}
    gw, _ = build([("gibberish", None)], [("pin_blocked", None)], [("pin_blocked", None)], "confidence", esc)
    r = gw.handle(CLASSIFY, task="classify")
    assert [c.tier for c in r.calls] == ["fast", "balanced"] and r.calls[0].confidence == 0.0
    assert r.label == "pin_blocked"
    gw2, _ = build([("gibberish", None)], [("pin_blocked", None)], [("pin_blocked", None)], "confidence", esc)
    assert len(gw2.handle([{"role": "user", "content": "free text"}]).calls) == 1      # not a classification request


def test_logprob_confidence_drives_escalation(build):
    esc = {"fast": 0.5, "balanced": 0.5, "frontier": 0.0}
    gw, _ = build([("card_arrival", 0.3)], [("card_arrival", 0.9)], [("pin_blocked", 0.99)], "confidence", esc)
    r = gw.handle(CLASSIFY, task="classify")
    assert [c.tier for c in r.calls] == ["fast", "balanced"] and r.served_by == "balanced"
    gw_off, _ = build([("card_arrival", 0.3)], [("card_arrival", 0.9)], [("x", None)], "off", esc)
    assert len(gw_off.handle(CLASSIFY, task="classify").calls) == 1                   # cascade switched off


def test_unparseable_classification_answers_are_not_cached(build):
    gw, _ = build([("???", None)], [("???", None)], [("???", None)], "off")
    gw.runtime.router_mode = "frontier"
    gw.handle(CLASSIFY, task="classify", namespace="t")
    assert gw.handle(CLASSIFY, task="classify", namespace="t").cache_status == "MISS"
    gw2, _ = build([("pin_blocked", None)], [("x", None)], [("pin_blocked", None)], "off")
    gw2.runtime.router_mode = "frontier"
    gw2.handle(CLASSIFY, task="classify", namespace="t")
    assert gw2.handle(CLASSIFY, task="classify", namespace="t").cache_status == "HIT-EXACT"


def test_runtime_validation_of_cascade_mode(build):
    gw, _ = build([("a", None)], [("a", None)], [("a", None)], "off")
    with pytest.raises(BadRequest):
        gw.update_runtime({"cascade_mode": "magic"})
    assert gw.update_runtime({"cascade_mode": "agreement"})["cascade_mode"] == "agreement"
    assert gw.describe()["runtime"]["cascade_mode"] == "agreement"
