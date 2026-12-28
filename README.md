# Semantic FinOps Gateway (real models, real measurements)

An OpenAI-compatible gateway that sits in front of several LLMs and cuts what you spend on them:

1. **Semantic cache**: repeated and reworded questions are answered from memory (exact match, then cosine similarity, SQLite-backed).
2. **Tiered routing**: a router learned from **real model outcomes** sends each request to the cheapest tier likely to answer it well, with safety guards for hard or unfamiliar prompts.
3. **Verification cascade**: a cheap answer is accepted only when it is verified, by **agreement** between two cheap models or by **log-probability confidence**; otherwise the request escalates. Provider errors and rate limits fail over to the next tier automatically.
4. **FinOps accounting**: every request is priced from the **real token usage** the API returns, against an "everything to the top tier" baseline, live on a dashboard, in Prometheus metrics, and in a reproducible benchmark.

It runs on one CPU core and costs nothing: the models are free-tier APIs (Groq, Google AI Studio, OpenRouter) or a local Ollama server. No GPU, no OpenAI key.

## What is real, and what is not

| Part | Status |
|---|---|
| The models behind each tier | **Real.** Whatever `setup` finds for you (free-tier API models or Ollama). Nothing is simulated in the default mode. |
| Answers, token counts, latency | **Real and measured**: recorded from your own API calls by `collect`. |
| Quality (accuracy, retention) | **Real**: each real answer is checked against the Banking77 ground-truth intent. |
| Router, verification policy, cache and guard thresholds | **Learned from your recordings**, not hardcoded. A different model set gives different thresholds. |
| Prices | **Shadow prices** you set (what the same tokens would cost on a paid plan). Free tiers bill $0, so without them every saving would read $0. `setup` uses OpenRouter's real list prices when it can and labelled defaults otherwise. Edit `config.yaml` to match your rate card. |
| Request repetition in the benchmark | **Modelled** (three scenarios: no repeats, 50% repeats, 75% repeats). Your real cache hit rate depends on your real traffic. |
| `--demo` mode | Offline **simulation** with stand-in classifiers. It exists to show the mechanism without keys. Never quote its numbers as evidence of real savings. |

## How to check that it is real, not fake

Do not take this on trust. Any of these checks can be done without reading any code:

1. **`python -m finops_router verify`**: each tier is sent a random code it cannot know in advance (for example `K7QX-92ZP`) and must repeat it back. A simulation or canned responder cannot do that; a real language model can. It prints the model name, the provider's host, the real latency and the token counts the API billed. It then recomputes accuracy, tokens, latency and the "everything to the top tier" cost **from the raw recordings file** and compares them with the benchmark report.
2. **The provider's own dashboard**: after `setup`, `collect` or `verify`, open the usage / activity page of Groq, Google AI Studio or OpenRouter. The request counts there should have gone up by about what the tool reported. Nobody can fake that from this side.
3. **Break it on purpose**: put a wrong key in `.env` and you get `HTTP 401`; switch off your internet (or stop Ollama) and requests fail with connection errors. A simulation never fails like that.
4. **Read the raw evidence**: `data/recordings/recordings.jsonl` has one line per real answer with the model's exact reply, token counts and latency.
5. **Ask something outside banking** in the dashboard playground (for example "What is the capital of France?"). A real model answers "Paris"; the demo's canned stand-ins cannot.
6. **Look at the banner**: real runs say `LIVE MODE: fast=<model>, ...` (the dashboard shows `LIVE: real models` and the model ids). Simulated runs say `DEMO` everywhere.

What the automated tests prove is different: they check the program's logic against a local test server. They cannot prove that Groq, Google or Ollama behave as expected; checks 1 to 3 do.

## Quick start (about 10 minutes of your time)

You need Python 3.9+ and **one** of: a free API key, or Ollama.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Option A: free API keys (no install, no GPU).** Create a free key at one or more of
[console.groq.com/keys](https://console.groq.com/keys), [aistudio.google.com/apikey](https://aistudio.google.com/apikey),
[openrouter.ai/keys](https://openrouter.ai/keys). Put it in a file called `.env` in this folder (copy `.env.example`) or let `setup` ask for it:

```
GROQ_API_KEY=your-key-here
```

**Option B: Ollama (fully local, no account).** Install [ollama.com](https://ollama.com), then `ollama pull llama3.2:1b`, `ollama pull llama3.2:3b` and `ollama pull llama3.1:8b` (use `qwen2.5:3b` as the largest if you have under 8 GB free RAM).

Then:

```bash
python -m finops_router setup        # finds your models, tests each with a real request, writes config.yaml
python -m finops_router status       # shows what exists and what to do next, at any time
python -m finops_router collect --quick   # real answers from every tier on 160 labelled questions (resumable)
python -m finops_router train        # learns the router and verification policy from those answers
python -m finops_router benchmark    # cost / quality / latency report from your real recordings
python -m finops_router verify       # proves the models are real and re-checks the numbers behind the report
python -m finops_router serve        # dashboard at http://127.0.0.1:8000/ and an OpenAI-compatible API at /v1
```

`setup` asks each provider which models it offers *today* (model ids on free tiers change every few months, so nothing is hardcoded), assigns the smallest to `fast` and the largest to `frontier`, falls back to the next model if one is not available to you, and prints the real latency of its test request.

### How long does `collect` take, and what do free tiers allow?

Every tier answers the same questions, paced by its own `rpm` so quotas are respected. Tiers run in parallel.

| | Questions per tier | Time |
|---|---|---|
| `collect --quick` | 100 train + 60 test | about 8 to 20 min on free APIs (at 8 to 20 requests/min) |
| `collect` (default) | 200 train + 150 test | about 20 to 45 min on free APIs |
| Ollama on a laptop CPU | same | 1B: 2 to 4 s per request, 3B: 5 to 10 s, 8B: 15 to 40 s. Use `--quick` first, or smaller models. |

* It is **safe to interrupt (Ctrl+C) and re-run**: recorded answers are kept and only the missing ones are requested.
* Free tiers have daily caps that change over time. When a tier's daily quota is used up, `collect` stops that tier cleanly and tells you to run it again later; the other tiers continue.
* You need at least 60 train and 20 test questions answered by every tier before `train` can learn a router and `benchmark` can run. More data gives steadier thresholds and tighter confidence intervals.

## What `benchmark` tells you

`python -m finops_router benchmark` replays your **recorded real answers** (tokens, latency, correctness) through the actual gateway code (cache, router, cascade, accounting). It makes no API calls, so it is free and repeatable. Strategies compared on the same traffic:

* `all_frontier`: every request to the top tier (the baseline)
* `cache_only`, `router_only`, and `gateway` (cache + router + the verification policy that scored best on your training recordings)
* `gateway_no_cascade`, `gateway_agreement`, `gateway_confidence` where applicable, so you can see the alternatives

Per strategy you get: cost per 1M requests at your shadow prices and the saving, cache hit rate and precision, mean / p50 / p95 latency, accuracy, and **retention** (gateway accuracy divided by baseline accuracy) with a paired bootstrap 95% interval. The run also checks its own accounting (cost reconciliation, baseline integrity, deterministic replay) and prints `SELF-CHECKS: ALL PASSED`; the **quality gate** (retention at least 95%) is reported separately because it is a *measured result about your models*, not a bug check.

For a real, live end-to-end check, `python -m finops_router benchmark --live --n 30` sends 30 fresh requests to the real endpoints right now (it spends free-tier quota).

Things to know when reading the numbers:

* **Latency**: cache hits answer in about a millisecond. A verification cascade makes escalated requests wait for several sequential calls, so tail latency (p95) can get worse while cost drops; `FINOPS_CASCADE=off` trades savings for lower tail latency. The report shows both.
* **The verification policy is chosen from your data.** With three tiers, *agreement* (two cheap models answering the same intent) needs no special provider support. *Confidence* needs the provider to return log-probabilities (`setup` detects this and sets `logprobs: true`). If neither keeps quality at your target (`FINOPS_TARGET_RETENTION`, default 0.98), the policy is `off` and savings come from the router and the cache only. That is the honest answer for those models.
* **Prompts use a shortlist.** Each classification prompt lists the 10 most plausible intents (found by embedding similarity to labelled training questions), not all 77, which keeps prompts short and cheap. Measured accuracy includes the shortlist's recall (printed by `train`).
* **Small samples are noisy.** With 60 test questions, one mistake moves accuracy by almost 2 points; read the confidence interval, not just the mean.

## Use it as a drop-in OpenAI endpoint

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "auto",
  "messages": [{"role": "user", "content": "How do I activate my new card?"}]}'
```

```python
from openai import OpenAI          # pip install openai ; the key only matters if FINOPS_API_KEYS is set
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="anything")
r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "I lost my card"}])
print(r.choices[0].message.content)
```

* `model="auto"` (or any unknown name) routes; `"fast"`, `"balanced"` or `"frontier"` forces a tier.
* Every response carries `X-FinOps-Served-By`, `X-FinOps-Cache` (`HIT-EXACT`, `HIT-SEMANTIC`, `MISS`, `REFRESH`, `BYPASS`), `X-FinOps-Cost-USD`, `X-FinOps-Latency-Ms`, plus an `x_finops` JSON block (router reasoning, per-call tokens, cost, baseline).
* Request headers: `X-Cache-Control: no-cache | no-store`, `X-Finops-Namespace: tenant-7` (separate cache per tenant), `X-Finops-Truth: <label>` (log correctness for labelled traffic), `X-Finops-Task: classify` (the request is a classification whose answer is a label: enables verification by agreement or validity).
* Free-form chat gets caching, routing, failover and cost accounting. **Verification (agreement / confidence cascade) only applies to classification requests**, where the answer can be compared; for open-ended text there is nothing to compare, so the router decides alone.
* Only single-turn requests are cached; requests with `tools`, `functions`, `response_format` or `n > 1` bypass the cache; different system prompts never share cache entries (unless you set one namespace explicitly).
* `stream: true` is supported: the upstream call is non-streaming (so the full answer can be cached and priced) and is replayed as server-sent events.

## Dashboard and admin API

`http://127.0.0.1:8000/` shows the real models in use, savings against the baseline, cache hit rate, cost per 1M requests, p50/p95 latency, accuracy on labelled traffic, who answered, cumulative spend, and recent requests, with live controls for router mode, cache, similarity threshold, verification mode, and a quality-target recalibration. The traffic simulator is disabled in live mode (it would spend your quota); use `benchmark` instead.

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /metrics` | liveness; Prometheus text format |
| `GET /stats` | JSON snapshot behind the dashboard |
| `GET/PATCH /admin/config` | change threshold, router mode, verification mode, TTL, guards at runtime (validated, atomic) |
| `POST /admin/calibrate` `{"target_retention": 0.95}` | re-derive routing and cascade thresholds live from the stored real outcomes |
| `GET /admin/cache`, `POST /admin/cache/clear`, `POST /admin/metrics/reset` | housekeeping |

`FINOPS_API_KEYS` requires a bearer token on `/v1/*`; `FINOPS_ADMIN_TOKEN` protects `/stats` and `/admin/*`. The server binds to 127.0.0.1 by default.

## Configuration

`setup` writes `config.yaml`; edit it freely (see `configs/live.example.yaml` and `configs/ollama.example.yaml`). Keys live in `.env` or the environment, never in `config.yaml`. Per tier: `provider`, `base_url`, `api_key_env`, `model`, `price_in`/`price_out` (shadow USD per 1M tokens), `rpm` (requests per minute), `logprobs`, `max_tokens`, `temperature`, `extra_body` (e.g. `{reasoning_effort: low}` for thinking models), `timeout_s`, `max_retries`.

| Variable | Default | Meaning |
|---|---|---|
| `FINOPS_TARGET_RETENTION` | `0.98` | keep at least this share of the top tier's accuracy; sets router and policy thresholds |
| `FINOPS_CASCADE` | `auto` | `auto` uses the policy that won on your data; or `off`, `confidence`, `agreement` |
| `FINOPS_CACHE_THRESHOLD` | calibrated | cosine similarity needed for a semantic hit; raise it for safety |
| `FINOPS_CACHE_TTL_S` | none | expire cached answers after this many seconds |
| `FINOPS_EMBEDDER` | `tfidf_svd` | `fastembed` (ONNX sentence embeddings on CPU, downloads a model once) matches paraphrases better; falls back automatically |
| `FINOPS_TRAIN_SAMPLE` / `FINOPS_TEST_SAMPLE` | 200 / 150 | questions per tier for `collect` |
| `FINOPS_SHORTLIST_K` | 10 | candidate intents per prompt (0 = all 77) |

## Troubleshooting

| You see | What it means / what to do |
|---|---|
| `No real model providers are configured yet` | Run `python -m finops_router setup` (or add `--demo` for the offline simulation). |
| `setup` finds nothing | Put a key in `.env` (see `.env.example`), or start Ollama and `ollama pull` two models of different sizes. |
| `HTTP 401` / `invalid api key` | The key is wrong or not loaded. `python -m finops_router status` shows `MISSING` keys. |
| `HTTP 404 ... model not found` | Free-tier model ids change. Run `python -m finops_router providers`, or `setup` again. |
| `daily quota used up` during `collect` | A free-tier daily cap was reached. Run `collect` again later; progress is kept. |
| `empty completion (... hidden reasoning ...)` | A "thinking" model used its token budget. Set `max_tokens: 1024` for that tier (`setup` does this for known models). |
| Timeouts with Ollama | The first request loads the model into memory and can take minutes on a CPU; `timeout_s` is 300 by default for local servers. Try a smaller model. |
| `train` says `No router yet` | Fewer than 60 questions are answered by every tier. Run `collect` again. |
| Windows PowerShell blocks `activate` | Use `cmd`, or run `Set-ExecutionPolicy -Scope Process Bypass` first. |

## Offline demo (simulated models, no keys)

`python -m finops_router demo` (or `serve --demo`, `benchmark --demo`) runs the whole gateway on simulated stand-in classifiers so you can see the mechanism with no keys at all. The dashboard and reports are labelled DEMO. It shows how the pieces behave; it is **not** evidence of what real models will save.

## How this was verified

`python -m finops_router check` runs the automated test-suite (about 2 minutes). It covers the cache (expiry, eviction, persistence, thread safety), the router and its calibration, the verification modes, failover, authentication, streaming, accounting, and the whole real-model workflow (`setup`, `collect`, `train`, `benchmark`, `serve`) over real HTTP against a local server that speaks the Groq / Gemini / OpenRouter / Ollama protocol, including 429 rate limits, daily quotas, 5xx errors, thinking models and rejected parameters (`tests/fake_llm.py`, a test fixture only). The real OpenAI Python SDK and the dashboard's JavaScript were also run against the server.

**Not verified by the author:** the code has not been run against the live Groq, Google AI Studio, OpenRouter or Ollama services (the build environment had no access to them). Provider quirks that the protocol tests cannot reveal may need small fixes on first contact; `setup` tests every tier with a real request and `providers` checks model ids so problems show up early.

## Project layout

```
finops_router/   config, data, embeddings, cache, router, providers (+ratelimit), tasks, recordings, collect,
                 training, factory, gateway, metrics, benchmark, setup_wizard, server (+dashboard.html), cli,
                 standins (demo only)
tests/           the test-suite; fake_llm.py is the local test server
configs/         example configs (Groq+Gemini, Ollama, simulated two-tier demo)
data/banking77/  bundled dataset, CC BY 4.0 (Casanueva et al., 2020), see data/banking77/README.txt
data/recordings/ your recorded real answers (created by `collect`)
reports/         benchmark reports (created by `benchmark`)
```
