import os
from pathlib import Path

import pytest
import yaml

from finops_router import config as config_mod
from finops_router.cli import main


@pytest.fixture()
def project(tmp_path, llm, monkeypatch, live_artifacts_dir):
    srv = llm()
    monkeypatch.setenv("FAKE_KEY", "k")
    tiers = [{"name": n, "profile": n, "provider": "openai_compat", "base_url": srv.base_url, "api_key_env": "FAKE_KEY",
              "model": m, "price_in": pi, "price_out": po}
             for n, m, pi, po in (("fast", "tiny-1b", 0.05, 0.2), ("balanced", "mid-8b", 0.3, 1.2), ("frontier", "big-70b", 2.5, 10))]
    cfg = {"recordings_dir": str(tmp_path / "rec"), "artifacts_dir": live_artifacts_dir, "reports_dir": str(tmp_path / "rep"),
           "cache_path": ":memory:", "tiers": tiers}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path), srv, tmp_path


def run(capsys, *argv):
    code = main(list(argv))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_the_whole_real_model_workflow_through_the_command_line(project, capsys):
    path, srv, tmp = project
    code, out, _ = run(capsys, "status", "--config", path)
    assert code == 0 and "LIVE MODE" in out and "big-70b" in out and "collect" in out
    code, out, _ = run(capsys, "collect", "--config", path, "--train", "90", "--test", "40")
    assert code == 0 and "Answered by every tier so far: 90 train, 40 test" in out and "Next: python -m finops_router train" in out
    code, out, _ = run(capsys, "status", "--config", path)
    assert "90 train" in out and "python -m finops_router train" in out
    code, out, _ = run(capsys, "train", "--config", path)
    assert code == 0 and "Router learned from real outcomes" in out and "<- chosen" in out and "Shortlist recall" in out
    code, out, _ = run(capsys, "benchmark", "--config", path, "--scenario", "unique")
    assert code == 0 and "SELF-CHECKS: ALL PASSED" in out and "real model data" in out.lower()
    assert (tmp / "rep" / "benchmark_real.md").exists() and (tmp / "rep" / "benchmark_real.json").exists()
    code, out, _ = run(capsys, "providers", "--config", path)
    assert code == 0 and out.count("[ ok ]") == 3
    before = sum(srv.app.state.counts.values())
    code, out, _ = run(capsys, "benchmark", "--config", path, "--live", "--n", "6")
    assert code == 0 and "Live A/B" in out and sum(srv.app.state.counts.values()) > before


def test_providers_reports_missing_models_and_keys(project, capsys, monkeypatch):
    path, srv, tmp = project
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["tiers"][1]["model"] = "does-not-exist"
    Path(path).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, out, _ = run(capsys, "providers", "--config", path)
    assert code == 1 and "[FAIL] balanced" in out and "does-not-exist" in out
    monkeypatch.delenv("FAKE_KEY")
    code, out, _ = run(capsys, "providers", "--config", path)
    assert code == 1 and "FAKE_KEY" in out
    code, out, _ = run(capsys, "status", "--config", path)
    assert "FAKE_KEY MISSING" in out and "set FAKE_KEY" in out


def test_real_mode_is_the_default_and_demo_is_opt_in(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)          # no config.yaml here
    monkeypatch.delenv("FINOPS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    for cmd in ("serve", "status", "collect", "benchmark", "train"):
        code, out, err = run(capsys, cmd)
        assert code == 2 and "setup" in err and "--demo" in err, cmd
    (tmp_path / "config.yaml").write_text("tiers:\n  - {name: fast, price_in: 1}\n  - {name: frontier, price_in: 2}\n", encoding="utf-8")
    code, out, err = run(capsys, "status")                              # a config with only simulated tiers is not "real"
    assert code == 2 and "setup" in err


def test_demo_command_is_clearly_labelled(capsys):
    code, out, _ = run(capsys, "demo")
    assert code == 0 and "DEMO MODE: simulated models" in out and "setup" in out and "% saved" in out


def test_collect_and_train_guidance_without_enough_data(project, capsys):
    path, srv, tmp = project
    code, out, _ = run(capsys, "train", "--config", path)
    assert code == 0 and "No router yet" in out and "collect" in out
    code, out, _ = run(capsys, "benchmark", "--config", path, "--scenario", "faq")
    assert code == 2 or "collect" in out


def test_verify_proves_real_models_and_audits_the_recordings(project, capsys):
    path, srv, tmp = project
    run(capsys, "collect", "--config", path, "--train", "70", "--test", "30")
    run(capsys, "train", "--config", path)
    run(capsys, "benchmark", "--config", path, "--scenario", "unique")
    before = sum(srv.app.state.counts.values())
    code, out, _ = run(capsys, "verify", "--config", path)
    assert code == 0 and out.count("[ real ]") == 3 and "All live checks passed" in out
    assert sum(srv.app.state.counts.values()) == before + 3              # exactly one fresh request per tier
    assert "MATCHES" in out and "per 1M requests" in out and "accuracy" in out
    for line in [ln for ln in out.splitlines() if "sent " in ln]:       # the random code really went out and came back
        code_sent = line.split("sent ")[1].split(",")[0]
        assert code_sent in line.split("got ")[1]


def test_verify_flags_a_responder_that_cannot_follow_a_fresh_instruction(artifacts, llm, tmp_path, monkeypatch, capsys):
    from fake_llm import default_models

    models = default_models(1.0)
    models[1].echo = False                                               # behaves like a canned responder
    srv = llm(models)
    monkeypatch.setenv("FAKE_KEY", "k")
    tiers = [{"name": n, "profile": n, "provider": "openai_compat", "base_url": srv.base_url, "api_key_env": "FAKE_KEY",
              "model": m, "price_in": 1.0, "price_out": 2.0}
             for n, m in (("fast", "tiny-1b"), ("balanced", "mid-8b"), ("frontier", "big-70b"))]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"recordings_dir": str(tmp_path / "rec"), "cache_path": ":memory:", "tiers": tiers}),
                   encoding="utf-8")
    code, out, _ = run(capsys, "verify", "--config", str(cfg))
    assert code == 1 and "[FAIL] balanced" in out and out.count("[ real ]") == 2 and "1 live check(s) failed" in out


def test_verify_refuses_in_demo_mode(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("tiers:\n  - {name: fast}\n  - {name: frontier}\n", encoding="utf-8")
    code, out, err = run(capsys, "verify", "--config", str(tmp_path / "config.yaml"))
    assert code == 2 and "setup" in err                                   # same refusal as every real-model command
