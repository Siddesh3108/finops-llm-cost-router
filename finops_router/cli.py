"""Command line entry point:  python -m finops_router <command>

Real-model workflow (the default):
  setup        find free models (Groq / Gemini / OpenRouter keys, or local Ollama) and write config.yaml
  status       what is configured, what has been collected, what to do next
  collect      ask every tier the same labelled questions and record the real answers (resumable)
  train        learn the router and the verification policy from those real answers
  serve        run the gateway + dashboard on the real models
  benchmark    cost / quality / latency report replayed from the real recordings (or --live)
  verify       prove the models are real (random-code test) and audit the numbers behind the benchmark

Offline / helpers:
  demo         simulated models, no keys: shows the mechanism (also: add --demo to train/serve/benchmark)
  providers    check keys and model names of the configured providers
  check        run the automated test-suite
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import PROJECT_ROOT, ConfigError, Settings, load_dotenv, load_settings
from .data import DataError


def _setup_console(verbose: bool) -> None:
    try:  # avoid UnicodeEncodeError on legacy Windows consoles
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "urllib3", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _settings(args: argparse.Namespace, overrides: Optional[dict] = None, demo: Optional[bool] = None) -> Settings:
    is_demo = bool(getattr(args, "demo", False)) if demo is None else demo
    return load_settings(getattr(args, "config", None), overrides, demo=is_demo, require_live=not is_demo)


def _banner(settings: Settings) -> str:
    if settings.all_sim:
        return "DEMO MODE: simulated models (no real API calls)"
    return "LIVE MODE: " + ", ".join(f"{t.name}={t.model}" for t in settings.tiers)


# --------------------------------------------------------------------------------------------- setup
def cmd_setup(args: argparse.Namespace) -> int:
    from .setup_wizard import PRESETS, run_setup

    load_dotenv(Path.cwd() / ".env")
    unknown = [p for p in (args.provider or []) if p not in PRESETS]
    if unknown:
        print(f"Unknown provider(s) {unknown}; choose from {sorted(PRESETS)}", file=sys.stderr)
        return 2
    return run_setup(providers=args.provider, assume_yes=args.yes, force=args.force, tiers_wanted=args.tiers,
                     list_only=args.list, out_path=Path(args.out) if args.out else None)


# --------------------------------------------------------------------------------------------- status
def cmd_status(args: argparse.Namespace) -> int:
    from .data import load_banking77
    from .recordings import RecordingStore, complete_qids
    from .tasks import IntentTask

    settings = _settings(args)
    print(_banner(settings))
    if settings.all_sim:
        print("Nothing to collect in demo mode. Run: python -m finops_router serve --demo")
        return 0
    data = load_banking77(settings.data_dir)
    task = IntentTask(data.labels, None, None, settings.shortlist_k)
    records = RecordingStore(settings.recordings_dir).load(settings.tiers, task.signature)
    print("\nTiers:")
    missing_keys = []
    for t in settings.tiers:
        has_key = (not t.api_key_env) or bool(os.environ.get(t.api_key_env, "").strip())
        if not has_key:
            missing_keys.append(t.api_key_env)
        key_txt = "no key needed" if not t.api_key_env else (f"{t.api_key_env} set" if has_key else f"{t.api_key_env} MISSING")
        print(f"  {t.name:9s} {t.model:42s} {t.base_url.split('//')[-1].split('/')[0]:30s} {key_txt}; "
              f"{t.rpm:g} req/min; shadow ${t.price_in}/${t.price_out} per 1M tokens")
    if all(t.price_in == 0 and t.price_out == 0 for t in settings.tiers):
        print("  WARNING: all shadow prices are 0, so every saving will read as $0. Set price_in/price_out in config.yaml.")
    print("\nRecordings of real answers:")
    for t in settings.tiers:
        mine = [r for (tn, _), r in records.items() if tn == t.name]
        ok = [r for r in mine if r.ok]
        print(f"  {t.name:9s} {sum(r.split == 'train' for r in ok):4d} train, {sum(r.split == 'test' for r in ok):4d} test, "
              f"{len(mine) - len(ok)} failed; accuracy "
              + (f"{sum(r.correct for r in ok) / len(ok):.0%}" if ok else "n/a"))
    tr, te = len(complete_qids(records, settings.tiers, "train")), len(complete_qids(records, settings.tiers, "test"))
    print(f"  answered by every tier: {tr} train, {te} test questions")
    adir = Path(settings.artifacts_dir)
    metas = sorted(adir.glob("artifacts-*.json"), key=lambda p: p.stat().st_mtime) if adir.is_dir() else []
    meta = None
    for p in reversed(metas):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if m.get("mode") == "live":
            meta = m
            break
    print("\nTrained artifacts: " + ("none yet" if meta is None else
          f"router {'trained' if meta.get('router') else 'not trained'}; policy: "
          f"{(meta.get('policy') or {}).get('cascade', 'off')}; shortlist recall {meta.get('shortlist_recall', 0):.0%}"))
    print("\nNext step:")
    if missing_keys:
        print(f"  set {', '.join(sorted(set(missing_keys)))} (in .env or your environment), or run setup again")
    elif te < 20 or tr < 60:
        print("  python -m finops_router collect      # gather real answers (resumable; try --quick first)")
    elif meta is None or not meta.get("router") or (meta.get("recordings") or {}).get("train_complete", 0) < tr:
        print("  python -m finops_router train        # learn the router and policy from the real answers")
    else:
        print("  python -m finops_router benchmark    # real-data report;  python -m finops_router serve   # run it")
    return 0


# --------------------------------------------------------------------------------------------- collect
def cmd_collect(args: argparse.Namespace) -> int:
    import threading

    from .collect import collect
    from .data import load_banking77
    from .tasks import IntentTask
    from .training import load_or_train

    settings = _settings(args)
    if settings.all_sim:
        print("collect needs real providers (run setup first).")
        return 2
    n_train = args.train or (100 if args.quick else settings.train_sample)
    n_test = args.test or (60 if args.quick else settings.test_sample)
    data = load_banking77(settings.data_dir)
    art = load_or_train(settings, data)  # embedder + train embeddings for the shortlist prompts
    task = IntentTask(art.labels, art.train_emb, art.train_labels, settings.shortlist_k)
    calls = n_train + n_test
    print(_banner(settings))
    for t in settings.tiers:
        eta = f"about {calls / t.rpm:.0f} min at {t.rpm:g} requests/min" if t.rpm else "no rate limit configured"
        print(f"  {t.name:9s} up to {calls} requests, {eta}")
    stop = threading.Event()
    try:
        res = collect(settings, data, task, art.embedder, n_train=n_train, n_test=n_test, seed=args.seed,
                      progress=print, stop=stop, retry_errors=not args.no_retry)
    except KeyboardInterrupt:  # collect() already saved what finished
        print("Interrupted. Progress is saved; run collect again to continue.")
        return 130
    print("\nDone for this run:")
    bad = 0
    for name, st in res["tiers"].items():
        line = f"  {name:9s} {st['ok']} new answers, {st['errors']} errors"
        if st["exhausted"]:
            line += f"; daily quota used up ({st['message'][:90]}). Run collect again later to continue."
        if st["aborted"]:
            line += f"; STOPPED: {st['aborted']}"
            bad += 1
        print(line)
    print(f"Answered by every tier so far: {res['complete_train']} train, {res['complete_test']} test questions "
          f"(recordings: {res['recordings_file']})")
    if res["complete_train"] < 60 or res["complete_test"] < 20:
        print("Need at least 60 train and 20 test questions answered by every tier: run collect again.")
    else:
        print("Next: python -m finops_router train")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------- train
def cmd_train(args: argparse.Namespace) -> int:
    from .training import load_or_train

    settings = _settings(args)
    art = load_or_train(settings, force=args.force)
    m = art.meta
    print(_banner(settings))
    if m.get("mode") == "demo":
        print("\nStand-in tier accuracy on the held-out test split:")
        for prof, acc in m["standin_test_accuracy"].items():
            print(f"  {prof:9s} {acc:6.1%}")
        r = m["router"]
        print(f"Router ({r.get('backend')}): thresholds {r['taus']}, expected accuracy {r['expected_accuracy']:.1%} "
              f"at {r['expected_relative_cost']:.0%} of all-frontier cost")
    else:
        rec = m["recordings"]
        print(f"\nReal answers available: {rec['train_complete']} train, {rec['test_complete']} test questions "
              f"answered by every tier.")
        for name, st in rec["tier_stats"].items():
            if st["n"]:
                print(f"  {name:9s} accuracy {st['accuracy']:.1%}, {st['mean_prompt_tokens']:.0f} prompt + "
                      f"{st['mean_completion_tokens']:.1f} completion tokens, mean latency {st['mean_latency_ms']:.0f} ms")
        pol = m.get("policy") or {}
        if m.get("router"):
            print(f"\nRouter learned from real outcomes ({m['router'].get('model_kinds')}); verification policy: "
                  f"{pol.get('cascade')}  [{pol.get('source', '')}]")
            for k, v in (pol.get("candidates") or {}).items():
                flag = " <- chosen" if k == pol.get("cascade") else ""
                print(f"  {k:11s} expected accuracy {v['expected_accuracy']:.1%} at "
                      f"{v['expected_relative_cost']:.0%} of all-frontier cost{flag}")
        else:
            print(f"\nNo router yet: {pol.get('reason', 'collect more answers')}. The gateway still works "
                  "(heuristic routing, semantic cache).")
        print(f"Shortlist recall (true intent is among the {m.get('shortlist_k')} candidates): {m.get('shortlist_recall', 0):.1%}")
    print(f"Cache similarity threshold {art.cache_threshold:.2f}; embedder {m['embedder']}")
    print(f"Artifacts: {settings.artifacts_dir}")
    return 0


# --------------------------------------------------------------------------------------------- serve
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .factory import build_gateway
    from .server import create_app
    from .training import load_or_train

    overrides = {}
    if args.host:
        overrides["host"] = args.host
    if args.port:
        overrides["port"] = args.port
    settings = _settings(args, overrides)
    art = load_or_train(settings)
    gateway = build_gateway(settings, art)
    app = create_app(settings, gateway=gateway)
    print(f"\n{_banner(settings)}")
    rt = gateway.runtime
    print(f"  router: {rt.router_mode}   verification cascade: {rt.cascade_mode}   "
          f"cache similarity threshold: {rt.cache_threshold:.2f}")
    if not settings.all_sim and art.router is None:
        print("  (no learned router yet: using heuristic routing. Run `collect` then `train` to learn it from real answers)")
    print(f"  Dashboard : http://{settings.host}:{settings.port}/")
    print(f"  OpenAI API: http://{settings.host}:{settings.port}/v1   (model='auto')")
    print(f"  Metrics   : http://{settings.host}:{settings.port}/metrics\n")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    return 0


# --------------------------------------------------------------------------------------------- benchmark
def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import (render_report, run_benchmark, run_live_benchmark, run_replay_benchmark, write_reports)
    from .training import load_or_train

    settings = _settings(args)
    out_dir = Path(args.out or settings.reports_dir)
    art = load_or_train(settings)
    print(_banner(settings))
    if args.live:
        if settings.all_sim:
            print("--live needs real providers (run setup first).")
            return 2
        res = run_live_benchmark(settings, n=args.n or 40, seed=args.seed, art=art)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "benchmark_live.json"
        path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        c = res["comparison"]
        print(f"\nLive A/B ({res['requests']} requests sent to the real endpoints right now; policy {c['policy']})")
        print(f"  shadow-price savings : {c['savings_pct']:.1f}%")
        print(f"  accuracy             : all-frontier {c['accuracy_baseline']:.1%} vs gateway {c['accuracy_gateway']:.1%}")
        print(f"  p95 latency          : all-frontier {c['p95_ms_baseline']:.0f} ms vs gateway {c['p95_ms_gateway']:.0f} ms")
        print(f"  details saved to {path}")
        return 0

    scenarios = ["unique", "faq", "heavy"] if args.scenario == "all" else [args.scenario]
    results = []
    if settings.all_sim:
        defaults = {"unique": None, "faq": 4000, "heavy": 4000}
        for sc in scenarios:
            n = args.n if args.n else (1000 if args.quick else defaults[sc])
            results.append(run_benchmark(settings, scenario=sc, n=n, seed=args.seed, art=art))
        stem = "benchmark_demo"
    else:
        for sc in scenarios:
            n = args.n if args.n else None  # replay is fast; --quick only shortens the demo benchmark
            try:
                results.append(run_replay_benchmark(settings, scenario=sc, n=n, seed=args.seed, art=art))
            except ValueError as exc:  # e.g. not enough recordings yet: say what to do, not a traceback
                print(f"\n{exc}")
                return 2
        stem = "benchmark_real"
    paths = write_reports(results, out_dir, stem)
    print(render_report(results))
    print(f"Saved: {paths['markdown']}  and  {paths['json']}")
    ok = all(r["invariants"]["all_passed"] for r in results)
    print("SELF-CHECKS: " + ("ALL PASSED" if ok else "FAILED (see the report)"))
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- verify
def cmd_verify(args: argparse.Namespace) -> int:
    """Prove the tiers are real models, then audit the recordings behind the benchmark numbers."""
    import secrets

    from .cache import normalize_query
    from .data import load_banking77
    from .providers import ProviderError, build_provider
    from .recordings import RecordingStore, replay_tables
    from .tasks import IntentTask

    settings = _settings(args)
    if settings.all_sim:
        print("DEMO MODE: the models are simulated, so there is nothing real to verify. Run setup first.")
        return 2
    print(_banner(settings))
    print("\n1. LIVE TEST: each tier gets a random code it cannot know in advance and must repeat it back.")
    print("   A canned or simulated responder cannot do this; a real language model can.")
    failures = 0
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for t in settings.tiers:
        raw = "".join(secrets.choice(alphabet) for _ in range(8))
        code = f"{raw[:4]}-{raw[4:]}"
        host = t.base_url.split("//")[-1].split("/")[0]
        try:
            prov = build_provider(t)
        except ConfigError as exc:
            print(f"   [FAIL] {t.name:9s} {exc}")
            failures += 1
            continue
        try:
            res = prov.complete([{"role": "user", "content": f"Repeat this code exactly and write nothing else: {code}"}],
                                max_tokens=24, temperature=0)
            echoed = code in res.text.upper().replace(" ", "")
            tag = " real " if echoed else "FAIL"
            failures += 0 if echoed else 1
            print(f"   [{tag}] {t.name:9s} {t.model} @ {host}: sent {code}, got {res.text.strip()[:40]!r} in "
                  f"{res.latency_ms:.0f} ms ({res.prompt_tokens} prompt + {res.completion_tokens} completion tokens, as billed by the API)")
        except ProviderError as exc:
            failures += 1
            print(f"   [FAIL] {t.name:9s} {t.model} @ {host}: {str(exc)[:160]}")
        finally:
            prov.close()
    print("   Cross-check: open each provider's usage / activity page; the request counts should have just gone up.")

    print("\n2. RECORDINGS AUDIT: recomputed here from the raw lines in the recordings file, independent of the benchmark code.")
    data = load_banking77(settings.data_dir)
    task = IntentTask(data.labels, None, None, settings.shortlist_k)
    store = RecordingStore(settings.recordings_dir)
    records = store.load(settings.tiers, task.signature)
    tables, items = replay_tables(records, settings.tiers, "test")
    print(f"   file: {store.path}")
    top = settings.tiers[-1]
    cost = 0.0
    if not items:
        print("   no complete recordings yet. Run: python -m finops_router collect")
    for t in settings.tiers if items else []:
        rows = [tables[t.name][normalize_query(q)] for q, _ in items]
        n = len(rows)
        print(f"   {t.name:9s} {t.model:38s} {n} questions: accuracy {sum(r.correct for r in rows) / n:.1%}, "
              f"mean {sum(r.prompt_tokens for r in rows) / n:.0f} prompt + {sum(r.completion_tokens for r in rows) / n:.1f} "
              f"completion tokens, mean latency {sum(r.latency_ms for r in rows) / n:.0f} ms")
        if t.name == top.name:
            cost = sum((r.prompt_tokens * t.price_in + r.completion_tokens * t.price_out) / 1e6 for r in rows) / n * 1e6
    if items:
        print(f"   sending these questions only to the top tier costs ${cost:,.2f} per 1M requests at your shadow prices")
    report = Path(settings.reports_dir) / "benchmark_real.json"
    if items and report.is_file():
        try:
            for res in json.loads(report.read_text(encoding="utf-8")):
                if res["meta"]["scenario"] == "unique":
                    theirs = res["strategies"]["all_frontier"]["cost_per_million_usd"]
                    same = abs(theirs - cost) <= 1e-6 * max(cost, 1e-12)
                    print(f"   benchmark report says ${theirs:,.2f}: " + ("MATCHES" if same else
                          "differs (the recordings changed since that report; run benchmark again)"))
        except (OSError, ValueError, KeyError):
            pass
    print("\n" + ("All live checks passed: these tiers are real models answering real requests." if not failures
                  else f"{failures} live check(s) failed: see the lines marked FAIL above."))
    return 1 if failures else 0


# --------------------------------------------------------------------------------------------- demo
DEMO_QUERIES = [
    "How do I activate my new card?",
    "How do I activate my new card?",
    "hi, how can i activate the card i just received",
    "My card payment was declined at the shop but the money left my account",
    "I want to change my PIN",
    "i want to change my pin",
    "Explain step by step how to compare two mortgage offers and analyze the trade-offs of fixed vs variable rates",
    "Write a Python function to merge two sorted lists ```def merge(a, b): pass```",
    "Why was I charged a fee when I used a cash machine abroad?",
]


def cmd_demo(args: argparse.Namespace) -> int:
    from .factory import build_gateway
    from .training import load_or_train

    settings = _settings(args, {"cache_path": ":memory:"}, demo=True)
    art = load_or_train(settings)
    gw = build_gateway(settings, art)
    print("\nDEMO MODE: simulated models (no real API calls). For real models run: python -m finops_router setup")
    print(f"\n{'served by':14s} {'cache':13s} {'cost':>11s} {'baseline':>11s} {'latency':>9s}  query")
    for q in DEMO_QUERIES:
        r = gw.handle([{"role": "system", "content": "You are a helpful banking support assistant."},
                       {"role": "user", "content": q}])
        print(f"{r.served_by:14s} {r.cache_status:13s} ${r.cost_usd:10.7f} ${r.baseline_cost_usd:10.7f} "
              f"{r.latency_ms:7.1f}ms  {q[:60]}")
        if r.router_reason:
            print(f"{'':14s} -> {r.router_reason}")
    snap = gw.metrics.snapshot()
    print(f"\nTotal cost ${snap['cost']['actual_usd']:.6f} vs ${snap['cost']['baseline_usd']:.6f} all-frontier "
          f"({snap['cost']['savings_pct']:.1f}% saved), cache hit rate {snap['cache']['hit_rate']:.0%}")
    gw.close()
    return 0


# --------------------------------------------------------------------------------------------- providers / check
def cmd_providers(args: argparse.Namespace) -> int:
    from .providers import ProviderError, build_provider

    settings = _settings(args)
    bad = 0
    for tier in settings.tiers:
        if tier.provider == "sim":
            print(f"[sim ] {tier.name:10s} simulated stand-in (no key needed)")
            continue
        try:
            prov = build_provider(tier)
        except ConfigError as exc:
            print(f"[FAIL] {tier.name:10s} {exc}")
            bad += 1
            continue
        try:
            ids = prov.list_models()
            norm = {i.split("/", 1)[1] if i.startswith("models/") else i for i in ids}
            if tier.model in norm or tier.model in ids:
                print(f"[ ok ] {tier.name:10s} {tier.model} is available at {tier.base_url}")
            else:
                near = [i for i in sorted(norm) if tier.model.split("-")[0].lower() in i.lower()][:8]
                print(f"[FAIL] {tier.name:10s} model '{tier.model}' not found. Similar ids: {near or sorted(norm)[:8]}")
                bad += 1
        except (ProviderError, Exception) as exc:  # network / auth problems
            print(f"[FAIL] {tier.name:10s} {type(exc).__name__}: {exc}")
            bad += 1
        finally:
            prov.close()
    return 1 if bad else 0


def cmd_check(args: argparse.Namespace) -> int:
    try:
        import pytest
    except ImportError:
        print("pytest is not installed. Run:  pip install -r requirements-dev.txt")
        return 2
    targets = list(args.pytest_args) or [str(PROJECT_ROOT / "tests")]
    return int(pytest.main(["-q"] + targets))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m finops_router",
                                description="Semantic FinOps & tiered model-routing gateway (real models by default)")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="cmd")

    def common(sp: argparse.ArgumentParser, demo_flag: bool = True) -> None:
        sp.add_argument("--config", help="YAML config (default: config.yaml written by `setup`)")
        if demo_flag:
            sp.add_argument("--demo", action="store_true", help="use the simulated offline models instead of real ones")

    sp = sub.add_parser("setup", help="find free real models and write config.yaml")
    sp.add_argument("--provider", action="append", help="limit to one provider (groq, gemini, openrouter, ollama, "
                                                        "lmstudio, llamacpp); repeatable")
    sp.add_argument("--yes", action="store_true", help="accept the proposed tiers without asking")
    sp.add_argument("--force", action="store_true", help="write config.yaml even if a tier fails its test call")
    sp.add_argument("--tiers", type=int, choices=[2, 3], default=3)
    sp.add_argument("--list", action="store_true", help="only list the models each provider offers")
    sp.add_argument("--out", help="where to write the config (default: config.yaml in the project)")
    sp.set_defaults(fn=cmd_setup)

    sp = sub.add_parser("status", help="show configuration, recordings and the next step")
    common(sp)
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("collect", help="record real answers from every tier on labelled questions")
    common(sp, demo_flag=False)
    sp.add_argument("--train", type=int, help="train questions per tier (default from config: 200)")
    sp.add_argument("--test", type=int, help="test questions per tier (default from config: 150)")
    sp.add_argument("--quick", action="store_true", help="100 train + 60 test questions")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--no-retry", action="store_true", help="do not retry questions that previously failed")
    sp.set_defaults(fn=cmd_collect)

    sp = sub.add_parser("train", help="learn the router and policy from the real answers")
    common(sp)
    sp.add_argument("--force", action="store_true", help="rebuild even if artifacts exist")
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("serve", help="run the gateway and dashboard")
    common(sp)
    sp.add_argument("--host")
    sp.add_argument("--port", type=int)
    sp.set_defaults(fn=cmd_serve)

    sp = sub.add_parser("benchmark", help="cost / quality / latency report")
    common(sp)
    sp.add_argument("--scenario", choices=["unique", "faq", "heavy", "all"], default="all")
    sp.add_argument("--n", type=int, help="requests per scenario")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--quick", action="store_true", help="smaller run")
    sp.add_argument("--out", help="report directory (default: reports/)")
    sp.add_argument("--live", action="store_true", help="send real requests to the live endpoints now (small n!)")
    sp.set_defaults(fn=cmd_benchmark)

    sp = sub.add_parser("verify", help="prove the models are real (live nonce test) and audit the recordings")
    common(sp, demo_flag=False)
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("demo", help="simulated models: print how example requests are handled")
    common(sp, demo_flag=False)
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("providers", help="check keys and model names of the configured providers")
    common(sp, demo_flag=False)
    sp.set_defaults(fn=cmd_providers)

    sp = sub.add_parser("check", help="run the test-suite")
    sp.add_argument("pytest_args", nargs="*")
    sp.set_defaults(fn=cmd_check)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_console(getattr(args, "verbose", False))
    if not getattr(args, "cmd", None):
        parser.print_help()
        return 0
    try:
        return int(args.fn(args))
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except DataError as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
