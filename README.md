# FinOps LLM Cost Router

An OpenAI-compatible AI cost-optimization gateway that sits in front of multiple LLMs to cut API spend and latency without sacrificing answer quality.

Instead of sending every prompt to an expensive, slower model, **FinOps LLM Cost Router** acts as a smart traffic controller: it serves repeated or semantically similar questions for free from cache, routes straightforward queries to a fast low-cost model, and reserves the frontier model for harder cases or automatic failover.

---

## System Architecture

```mermaid
flowchart LR
    U[User / Client App] -->|POST /v1/chat/completions| G[FastAPI Gateway]
    G --> C{Exact & Semantic Cache\ntfidf_svd · threshold 0.87}
    C -->|Cache HIT| R1[Instant Response\n$0 cost · ~1-3 ms]
    C -->|Cache MISS| M[Learned Router\nscikit-learn]
    M -->|P fast >= threshold| F[Fast Tier\nopenai/gpt-oss-20b via Groq]
    M -->|Complex / Uncertain| T[Frontier Tier\ngemini-flash-lite-latest via Gemini]
    F -->|HTTP 429 / Error Failover| T
    F --> S[(Metrics & Cache Store)]
    T --> S
    S --> D[Live Dashboard\n[http://127.0.0.1:8000/](http://127.0.0.1:8000/)]
```

---

## Dashboard Preview

> Save your dashboard screenshot as `docs/dashboard.png` and it will render automatically below.

![Semantic FinOps Gateway Dashboard](docs/dashboard.png)

---

## Real-Model Benchmark Results

Benchmarked using real API calls on the `banking77` intent classification dataset (`74` train / `25` held-out test questions answered by both tiers) with shadow pricing:

| Traffic Scenario | What It Simulates | Cost Savings vs. All-Frontier | Accuracy (vs. Baseline) | Median Latency |
|---|---|---:|---:|---:|
| **`unique`** (0% repeats) | Every question is brand new | **67.6% saved** (`$15.71` vs `$48.53` / 1M req) | **88.0%** (vs 84.0%) | `3,068 ms` (vs `7,544 ms`) |
| **`faq`** (50% repeats/variants) | Typical support traffic with similar questions | **83.3% saved** (`$7.86` vs `$47.07` / 1M req) | **94.0%** (vs 90.0%) | **`1,400 ms`** (vs `7,374 ms`) |
| **`heavy`** (75% repeats/variants) | High-volume FAQ / helpdesk traffic | **92.3% saved** (`$3.93` vs `$50.80` / 1M req) | **92.0%** (vs 87.0%) | **`1 ms`** (vs `7,501 ms`) |

* **Full report:** See [`reports/benchmark_real.md`](reports/benchmark_real.md) and [`reports/benchmark_real.json`](reports/benchmark_real.json).
* **Verification:** All self-checks passed (`ALL PASSED`), with gateway overhead averaging **~1–3 ms** per request.
* **Note on pricing:** Free-tier APIs bill `$0`, so shadow prices reflect equivalent paid-tier rates (`fast`: `$0.05 / $0.20` per 1M tokens; `frontier`: `$0.30 / $1.20` per 1M tokens). Edit `config.yaml` to match your own rate card.

---

## Key Features

1. **Exact & Semantic Caching (`tfidf_svd`)** — Detects exact repeats and reworded questions (cosine similarity `0.87`) and returns SQLite-backed cached answers instantly at `$0` cost.
2. **Learned Query Routing (`scikit-learn`)** — Predicts whether the `fast` tier can answer accurately based on real recorded model outcomes, with configurable safety guards.
3. **Automatic Failover & Verification** — If the `fast` tier hits a rate limit (`HTTP 429`) or error, the gateway transparently fails over to `frontier`. Supports verification cascades (agreement / log-prob confidence) for classification tasks.
4. **OpenAI-Compatible API & Live Dashboard** — Drop-in `/v1/chat/completions` endpoint with per-request FinOps headers (`X-FinOps-Served-By`, `X-FinOps-Cache`, `X-FinOps-Cost-USD`, `X-FinOps-Latency-Ms`), Prometheus metrics (`/metrics`), and a real-time monitoring dashboard at `http://127.0.0.1:8000/`.

---

## Benchmark Setup

- **`fast` tier:** `openai/gpt-oss-20b` (Groq API)
- **`frontier` tier:** `gemini-flash-lite-latest` (Google Gemini API)
- **Dataset:** `banking77` (bundled, CC BY 4.0)
- **Shortlist recall:** `98.0%` across 10 candidate intents

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure API keys (never commit .env)
cp .env.example .env

# 3. Auto-detect models & verify live connectivity
python -m finops_router setup
python -m finops_router verify

# 4. Collect real responses, train router, and run benchmark
python -m finops_router collect --quick
python -m finops_router train
python -m finops_router benchmark

# 5. Launch API gateway & live dashboard
python -m finops_router serve
```

### Drop-In OpenAI SDK Example

```python
from openai import OpenAI

client = OpenAI(base_url="[http://127.0.0.1:8000/v1](http://127.0.0.1:8000/v1)", api_key="anything")
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "How do I activate my new card?"}],
)
print(response.choices[0].message.content)
```

---

## Project Layout

```text
finops_router/   Core gateway, cache, learned router, providers, CLI, metrics, server & dashboard
configs/         Example YAML configs (Groq + Gemini, Ollama, two-tier demo)
data/banking77/  Bundled Banking77 dataset (CC BY 4.0)
reports/         Reproducible benchmark reports (benchmark_real.md, benchmark_real.json)
tests/           Automated test suite and local protocol test server (fake_llm.py)
```

---

## Tech Stack

- **Backend & Gateway:** Python, FastAPI, Uvicorn, HTTPX, Pydantic
- **ML & Routing:** scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, classification models), NumPy, SciPy
- **LLM Providers:** Groq API, Google Gemini API (OpenAI-compatible format; Ollama supported)
- **Observability:** Built-in real-time dashboard (`dashboard.html`) and Prometheus `/metrics`

---

## Author

**Siddesh Lohkare**  
[GitHub](https://github.com/Siddesh3108) · [LinkedIn](https://www.linkedin.com/in/siddesh-lohkare/) · [Portfolio](https://siddesh-portfolio-delta.vercel.app/)
