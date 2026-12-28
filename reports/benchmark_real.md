# Benchmark report (real model data)

Every answer, token count and latency below was recorded from **real API calls** (2026-12-28 11:54 to 2026-12-28 12:29) and is replayed through the actual gateway code (cache, router, cascade, accounting); no API call is made during the benchmark. Models, thresholds and the router were fit on the Banking77 train split; the 25 recorded test questions are the held-out traffic.

| Tier | Model | Accuracy | Prompt tokens | Completion tokens | Mean latency | Shadow price in/out per 1M |
|---|---|---:|---:|---:|---:|---|
| fast | `openai/gpt-oss-20b` | 88.0% | 188 | 31.6 | 6,978 ms | $0.05/$0.2 |
| frontier | `gemini-flash-lite-latest` | 84.0% | 137 | 6.1 | 8,158 ms | $0.3/$1.2 |

Verification policy chosen on the training recordings: **off** (off: 75.7% accuracy at 33% of all-frontier cost).
Prompts show the 10 most plausible intents (shortlist recall 98.0% on training questions); accuracy includes that recall.
Embedder: `tfidf_svd:256:b6e36c917f6c`; router backend: `sklearn`; cache similarity threshold 0.87.

Prices are shadow prices (what the same tokens would cost on a paid plan). Request repetition is a modelled assumption (see each scenario); cost, quality and latency per answer are measured.

## Scenario `unique`: 25 requests (seed 42)

Traffic model: repeat probability 0%, of which reworded 0%; intent popularity Zipf s=0.0.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $48.53 | - | 0.0% | 8,159 | 7,544 | 12,747 | - | 84.0% | baseline |
| cache_only | $48.53 | 0.0% | 0.0% | 8,161 | 7,545 | 12,748 | -1 ms (-0%) | 84.0% | 100.0% (+0.0 to +0.0) |
| router_only | $15.71 | 67.6% | 0.0% | 6,980 | 3,070 | 12,206 | +540 ms (4%) | 88.0% | 104.8% (+0.0 to +12.0) |
| gateway | $15.71 | 67.6% | 0.0% | 6,980 | 3,068 | 12,206 | +541 ms (4%) | 88.0% | 104.8% (+0.0 to +12.0) |

Gateway detail:

- Served by: fast 100.0%, frontier 0.0%
- Cache hits 0.0% (exact 0.0%, semantic 0.0%); accuracy of answers served from cache: n/a
- `fresh` requests (25): hit rate 0.0%, accuracy 88.0%
- Gateway overhead per request (measured): p50 1.95 ms, p95 2.63 ms; safety-guard escalations: 0.0%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 104.8%, met.

## Scenario `faq`: 50 requests (seed 42)

Traffic model: repeat probability 50%, of which reworded 50%; intent popularity Zipf s=1.0.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $47.07 | - | 0.0% | 6,950 | 7,374 | 12,001 | - | 90.0% | baseline |
| cache_only | $24.26 | 48.5% | 50.0% | 4,080 | 1,832 | 12,001 | +0 ms (0%) | 90.0% | 100.0% (+0.0 to +0.0) |
| router_only | $14.61 | 69.0% | 0.0% | 5,515 | 2,964 | 12,196 | -195 ms (-2%) | 94.0% | 104.4% (+0.0 to +10.0) |
| gateway | $7.86 | 83.3% | 50.0% | 3,492 | 1,400 | 12,140 | -140 ms (-1%) | 94.0% | 104.4% (+0.0 to +10.0) |

Gateway detail:

- Served by: fast 50.0%, cache_semantic 18.0%, cache_exact 32.0%, frontier 0.0%
- Cache hits 50.0% (exact 32.0%, semantic 18.0%); accuracy of answers served from cache: 100.0%
- `fresh` requests (25): hit rate 0.0%, accuracy 88.0%
- `repeat` requests (14): hit rate 100.0%, accuracy 100.0%
- `variant` requests (11): hit rate 100.0%, accuracy 100.0%
- Gateway overhead per request (measured): p50 2.65 ms, p95 6.60 ms; safety-guard escalations: 0.0%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 104.4%, met.

## Scenario `heavy`: 100 requests (seed 42)

Traffic model: repeat probability 75%, of which reworded 50%; intent popularity Zipf s=1.2.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $50.80 | - | 0.0% | 7,750 | 7,501 | 11,943 | - | 87.0% | baseline |
| cache_only | $12.13 | 76.1% | 75.0% | 2,041 | 1 | 10,796 | +1,147 ms (10%) | 87.0% | 100.0% (+0.0 to +0.0) |
| router_only | $15.90 | 68.7% | 0.0% | 8,745 | 12,086 | 12,172 | -230 ms (-2%) | 92.0% | 105.7% (+1.0 to +10.0) |
| gateway | $3.93 | 92.3% | 75.0% | 1,746 | 1 | 12,083 | -140 ms (-1%) | 92.0% | 105.7% (+1.0 to +10.0) |

Gateway detail:

- Served by: fast 25.0%, cache_semantic 31.0%, cache_exact 44.0%, frontier 0.0%
- Cache hits 75.0% (exact 44.0%, semantic 31.0%); accuracy of answers served from cache: 93.3%
- `fresh` requests (25): hit rate 0.0%, accuracy 88.0%
- `repeat` requests (37): hit rate 100.0%, accuracy 91.9%
- `variant` requests (38): hit rate 100.0%, accuracy 94.7%
- Gateway overhead per request (measured): p50 1.16 ms, p95 2.23 ms; safety-guard escalations: 0.0%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 105.7%, met.

## Cache threshold sweep (ideal-answer cache, scenario `unique`)

| Similarity threshold | Hit rate | Same-intent precision |
|---:|---:|---:|
| 0.70 | 0.0% | 100.0% |
| 0.75 | 0.0% | 100.0% |
| 0.80 | 0.0% | 100.0% |
| 0.85 | 0.0% | 100.0% |
| 0.90 | 0.0% | 100.0% |
| 0.95 | 0.0% | 100.0% |
| 0.99 | 0.0% | 100.0% |

## Router sweep (test split, shared threshold on every cheap tier, no cache, no guards)

| tau | Accuracy | Retention | Cost vs all-frontier | Traffic share |
|---:|---:|---:|---:|---|
| 0.00 | 88.0% | 104.8% | 33.2% | fast 100%, frontier 0% |
| 0.50 | 88.0% | 104.8% | 33.2% | fast 100%, frontier 0% |
| 0.70 | 88.0% | 104.8% | 41.2% | fast 88%, frontier 12% |
| 0.80 | 88.0% | 104.8% | 51.9% | fast 72%, frontier 28% |
| 0.85 | 88.0% | 104.8% | 67.9% | fast 48%, frontier 52% |
| 0.90 | 88.0% | 104.8% | 84.0% | fast 24%, frontier 76% |
| 0.95 | 88.0% | 104.8% | 94.7% | fast 8%, frontier 92% |
| 0.99 | 84.0% | 100.0% | 100.0% | fast 0%, frontier 100% |
| 1.01 | 84.0% | 100.0% | 100.0% | fast 0%, frontier 100% |
