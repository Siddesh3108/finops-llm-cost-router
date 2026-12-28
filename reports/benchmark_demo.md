# Benchmark report (DEMO: simulated models)

Dataset: Banking77 (77 banking intents). Traffic comes from the held-out test split; every model, threshold and calibration was fit on the train split only.

Tiers and shadow prices: fast ($0.05/$0.2 per 1M tokens in/out), balanced ($0.3/$1.2 per 1M tokens in/out), frontier ($2.5/$10.0 per 1M tokens in/out).
Stand-in tier accuracy on the test split: fast 70.4%, balanced 82.2%, frontier 91.0%.
Embedder: `tfidf_svd:256:8972da9aad01`; router backend: `lightgbm`; cache similarity threshold 0.87.

These tiers are simulated stand-ins, so this report demonstrates the mechanism, not real-model savings. Latency adds the *measured* gateway overhead on your machine to *modelled* tier latencies.

## Scenario `unique`: 3,080 requests (seed 42)

Traffic model: repeat probability 0%, of which reworded 0%; intent popularity Zipf s=0.0.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $1,371.63 | - | 0.0% | 2,290 | 2,246 | 2,807 | - | 91.0% | baseline |
| cache_only | $1,237.27 | 9.8% | 9.9% | 2,063 | 2,216 | 2,777 | +30 ms (1%) | 90.8% | 99.8% (-0.4 to +0.0) |
| router_only | $1,052.16 | 23.3% | 0.0% | 1,902 | 2,145 | 2,759 | +48 ms (2%) | 89.9% | 98.7% (-1.6 to -0.8) |
| cascade_only | $518.61 | 62.2% | 0.0% | 1,625 | 1,196 | 3,810 | -1,002 ms (-36%) | 89.1% | 97.9% (-2.6 to -1.4) |
| gateway_no_cascade | $954.91 | 30.4% | 9.9% | 1,721 | 2,105 | 2,726 | +81 ms (3%) | 89.8% | 98.6% (-1.7 to -0.9) |
| gateway | $501.81 | 63.4% | 9.9% | 1,502 | 1,140 | 3,738 | -931 ms (-33%) | 89.0% | 97.7% (-2.8 to -1.5) |

Gateway detail:

- Served by: fast 27.1%, frontier 30.5%, balanced 32.5%, cache_semantic 9.9%
- Cache hits 9.9% (exact 0.0%, semantic 9.9%); accuracy of answers served from cache: 93.8%
- `fresh` requests (3,080): hit rate 9.9%, accuracy 89.0%
- Gateway overhead per request (measured): p50 1.59 ms, p95 2.35 ms; safety-guard escalations: 1.8%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 97.7%, met.

## Scenario `faq`: 4,000 requests (seed 42)

Traffic model: repeat probability 50%, of which reworded 50%; intent popularity Zipf s=1.0.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $1,374.67 | - | 0.0% | 2,283 | 2,244 | 2,782 | - | 88.3% | baseline |
| cache_only | $647.93 | 52.9% | 52.8% | 1,078 | 2 | 2,621 | +160 ms (6%) | 88.4% | 100.1% (-0.1 to +0.4) |
| router_only | $1,065.81 | 22.5% | 0.0% | 1,908 | 2,155 | 2,744 | +38 ms (1%) | 87.0% | 98.5% (-1.7 to -0.9) |
| cascade_only | $537.01 | 60.9% | 0.0% | 1,635 | 1,188 | 3,799 | -1,018 ms (-37%) | 86.4% | 97.8% (-2.4 to -1.4) |
| gateway_no_cascade | $491.58 | 64.2% | 52.8% | 889 | 2 | 2,561 | +221 ms (8%) | 87.0% | 98.6% (-1.8 to -0.8) |
| gateway | $259.67 | 81.1% | 52.8% | 780 | 2 | 3,563 | -781 ms (-28%) | 86.5% | 98.0% (-2.3 to -1.2) |

Gateway detail:

- Served by: fast 14.7%, cache_exact 29.8%, frontier 15.8%, cache_semantic 23.0%, balanced 16.8%
- Cache hits 52.8% (exact 29.8%, semantic 23.0%); accuracy of answers served from cache: 85.3%
- `fresh` requests (1,969): hit rate 6.5%, accuracy 88.5%
- `repeat` requests (1,035): hit rate 100.0%, accuracy 85.1%
- `variant` requests (996): hit rate 95.1%, accuracy 84.1%
- Gateway overhead per request (measured): p50 1.53 ms, p95 2.38 ms; safety-guard escalations: 1.0%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 98.0%, met.

## Scenario `heavy`: 4,000 requests (seed 42)

Traffic model: repeat probability 75%, of which reworded 50%; intent popularity Zipf s=1.2.

| Strategy | Cost / 1M req | Savings | Cache hit | Mean ms | p50 ms | p95 ms | p95 drop | Accuracy | Retention (95% CI of diff, pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all_frontier | $1,367.03 | - | 0.0% | 2,250 | 2,206 | 2,760 | - | 93.2% | baseline |
| cache_only | $341.24 | 75.0% | 75.1% | 569 | 1 | 2,472 | +287 ms (10%) | 93.7% | 100.5% (+0.3 to +0.8) |
| router_only | $1,083.70 | 20.7% | 0.0% | 1,918 | 2,104 | 2,717 | +43 ms (2%) | 92.5% | 99.2% (-1.0 to -0.4) |
| cascade_only | $462.74 | 66.2% | 0.0% | 1,465 | 1,120 | 3,751 | -991 ms (-36%) | 91.7% | 98.4% (-1.9 to -1.1) |
| gateway_no_cascade | $259.63 | 81.0% | 75.1% | 470 | 1 | 2,413 | +346 ms (13%) | 92.9% | 99.7% (-0.6 to +0.1) |
| gateway | $141.29 | 89.7% | 75.1% | 422 | 1 | 3,341 | -581 ms (-21%) | 92.4% | 99.1% (-1.3 to -0.3) |

Gateway detail:

- Served by: fast 7.2%, cache_exact 44.0%, cache_semantic 31.1%, frontier 8.6%, balanced 9.0%
- Cache hits 75.1% (exact 44.0%, semantic 31.1%); accuracy of answers served from cache: 93.9%
- `fresh` requests (1,009): hit rate 5.5%, accuracy 88.4%
- `repeat` requests (1,494): hit rate 100.0%, accuracy 94.2%
- `variant` requests (1,497): hit rate 97.3%, accuracy 93.2%
- Gateway overhead per request (measured): p50 1.33 ms, p95 2.34 ms; safety-guard escalations: 0.5%

Self-checks: **PASS** (all_requests_answered=ok, cost_matches_metrics_collector=ok, cost_matches_independent_recomputation=ok, baseline_never_uses_cache_or_cheaper_tiers=ok, baseline_cost_equals_baseline_estimate=ok, repeats_always_hit_cache=ok, repeats_of_stored_queries_hit_exact=ok, gateway_not_more_expensive_than_baseline=ok, deterministic_replay=ok)

Quality gate (gateway keeps at least 95% of baseline accuracy): 99.1%, met.

## Cache threshold sweep (ideal-answer cache, scenario `unique`)

| Similarity threshold | Hit rate | Same-intent precision |
|---:|---:|---:|
| 0.70 | 42.9% | 83.8% |
| 0.75 | 32.3% | 87.3% |
| 0.80 | 22.4% | 88.7% |
| 0.85 | 13.2% | 92.2% |
| 0.90 | 7.2% | 95.0% |
| 0.95 | 2.6% | 95.1% |
| 0.99 | 0.3% | 100.0% |

## Router sweep (test split, shared threshold on every cheap tier, no cache, no guards)

| tau | Accuracy | Retention | Cost vs all-frontier | Traffic share |
|---:|---:|---:|---:|---|
| 0.00 | 70.4% | 77.3% | 0.8% | fast 100%, balanced 0%, frontier 0% |
| 0.50 | 74.1% | 81.4% | 3.6% | fast 87%, balanced 11%, frontier 2% |
| 0.70 | 81.2% | 89.2% | 19.7% | fast 51%, balanced 33%, frontier 16% |
| 0.80 | 87.5% | 96.1% | 46.8% | fast 23%, balanced 33%, frontier 44% |
| 0.85 | 89.1% | 97.9% | 67.5% | fast 12%, balanced 23%, frontier 65% |
| 0.90 | 90.8% | 99.7% | 88.2% | fast 3%, balanced 9%, frontier 87% |
| 0.95 | 91.0% | 100.0% | 98.6% | fast 1%, balanced 1%, frontier 99% |
| 0.99 | 91.0% | 100.0% | 100.0% | fast 0%, balanced 0%, frontier 100% |
| 1.01 | 91.0% | 100.0% | 100.0% | fast 0%, balanced 0%, frontier 100% |
