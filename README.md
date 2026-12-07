# 📊 InsightPilot: a multi-agent AI data analyst

> Ask a business question in plain English. A team of AI agents plans the analysis, writes and runs SQL against a warehouse, checks its own work, and delivers an evidence-backed executive report with charts.

[![CI](https://github.com/Gagandeep254/insightpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Gagandeep254/insightpilot/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![LLM](https://img.shields.io/badge/LLM-Gemini%20(free)%20%7C%20Groq%20%7C%20Claude%20%7C%20Ollama-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![Tests](https://img.shields.io/badge/tests-53%20passing-brightgreen) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

A real run on the free Gemini tier (the first model returned a server error, so the
failover moved to the next one mid-run):

```text
$ insightpilot ask "Which region had the highest net revenue in 2025?"
[plan] Planning the analysis
[failover] gemini:gemini-flash-latest unavailable (InternalServerError); switching to gemini:gemini-flash-lite-latest
[analyze] Investigating the data
  [sql] Calculate 2025 net revenue by region
  [sql] Check segment breakdown within the North region vs other regions in 2025
  [sql] Check monthly trend of net revenue by region in 2025
  [sql] Check average order value (AOV) by region in 2025
  [sql] Check return rates by region in 2025
  [sql] Check marketing spend by region in 2025
  [chart] 2025 Net Revenue by Region
  [chart] 2025 Monthly Net Revenue Trend by Region
  [finding] The North region achieved the highest net revenue in 2025 at $2.35M.
  [finding] North region's revenue lead is driven by higher customer acquisition and order volume rather than higher average order value.
  [finding] Regional marketing spend correlates strongly with 2025 net revenue rankings.
[review] Reviewing findings against the evidence
[report] Writing the executive report
[done] Analysis complete

## Answer
The North region achieved the highest net revenue in 2025, generating $2.35M across 5,312
completed orders. This performance outpaced all other regions, driven by strong customer
acquisition and order volume.
...
run 20261205-113932-74237f | gemini-flash-lite-latest | 96.58s | 6 queries | 15 LLM calls | 60,026 tokens | free tier
```

I checked every number in that report against the database by hand: North $2.35M, East
$1.93M, South $1.79M, West $1.64M, 5,312 North orders and $332.7k North marketing spend.

---

## Screenshots

From a run of the web app on the free Gemini tier, for "Which channel and category combinations have the worst return rates?". The agents found the pattern planted in the data: Home goods bought on mobile come back far more often than anything else. The channel-level numbers (mobile 8.66%, marketplace 4.14%, web 4.09%) match the database exactly.

![The chart the analyst built, with the run's numbers above it](docs/images/charts.png)

| Findings, each with its evidence | Every SQL query the analyst ran |
|---|---|
| ![Findings](docs/images/findings.png) | ![SQL queries](docs/images/sql.png) |

![The executive report](docs/images/report.png)

## Why this project

Most "chat with your data" demos are one prompt and one SQL query. Real analysis is a **process**: form hypotheses, query, compare against a baseline, rule out alternatives, and have someone check the numbers. InsightPilot implements that process as a multi-agent system with production concerns built in: **guard-railed SQL, self-review, evaluation, cost tracking, tests, CI and Docker**.

## Architecture

```mermaid
flowchart LR
    U([User question]) --> P[🧭 Planner<br/><sub>structured output</sub>]
    P -->|not answerable| C1([Clarification])
    P -->|AnalysisPlan| A[🔎 Analyst<br/><sub>tool-use loop</sub>]
    A <-->|describe_table · run_sql<br/>create_chart · record_finding| T[(SQLite warehouse<br/><sub>read-only + guardrails</sub>)]
    A -->|findings + query log| R{🧐 Critic<br/><sub>LLM-as-judge</sub>}
    R -->|issues → revise| A
    R -->|approved| W[📝 Reporter]
    W --> O([Report · charts · SQL · trace])
```

| Agent | Responsibility | Technique |
|---|---|---|
| **Planner** | Turns a vague question into hypotheses and concrete steps; rejects questions the data can't answer | Structured outputs (Pydantic schema → constrained JSON) |
| **Analyst** | Investigates with SQL, adapts to what it finds, records findings, builds charts | Agentic tool-use loop with strict tool schemas, error recovery and a step budget |
| **Critic** | Checks every number against the actual query results; flags unsupported causal claims | LLM-as-a-judge with the full evidence log; bounded revision loop |
| **Reporter** | Writes a concise executive summary using only verified findings | Grounded generation |

### Engineering highlights

- **Defence-in-depth SQL safety**: static validation (single `SELECT`/`WITH` only) → SQLite read-only connection → an SQLite *authorizer* that denies every non-read operation → per-query timeout → row caps. Tested even when validation is bypassed.
- **Semantic layer**: the agents get documented columns and business-metric definitions (e.g. what "net revenue" means), not just raw table names. This is the biggest single driver of correct SQL.
- **Self-correction**: SQL errors are returned to the model as `tool_result` errors so it can fix its query; the critic can send the analyst back for a revision.
- **Hallucination control**: findings must cite query results; the critic verifies them against the logged evidence before anything reaches the report.
- **Observability**: every run is saved as a JSON trace (plan, every SQL query + preview, findings, review, token usage, estimated cost, latency).
- **Cost control**: prompt caching on the large, static system prompts; configurable model and effort level; per-run cost reporting.
- **Provider-agnostic with automatic failover, runs for free**: agents depend on a small `LLM` protocol with two backends: the Anthropic SDK (Claude) and any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, Ollama). A translation layer maps tool calls and tool results between the two formats, and free-tier rate limits are handled with request spacing, backoff retries and token-capped tool results. A failover chain (e.g. Gemini → local Ollama) switches providers mid-run when one hits its quota or goes offline.
- **Testable by design**: the same protocol lets the full pipeline be unit-tested offline with a scripted fake model (no API key, no cost).
- **Reproducible evaluation**: the synthetic data has planted ground truth, and `evals/` grades end-to-end answers against it.

## The data

`insightpilot init-data` generates a realistic e-commerce warehouse (18 months, ~5k customers, ~28k orders, ~48k order lines, daily marketing spend) with **stories planted for the agents to discover**:

1. From March 2026, North-region Electronics prices rise ~18% and North marketing spend is cut 40% → North Electronics revenue drops ~35% while other regions grow.
2. Home-category orders on the mobile channel are returned far more often.
3. Strong Nov/Dec seasonality and a late-November promotion.

Data-quality tests make sure these patterns exist, so the evals always have ground truth.

## Quickstart

```bash
git clone https://github.com/Gagandeep254/insightpilot.git
cd insightpilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env          # then add a free GEMINI_API_KEY (see below)

insightpilot init-data        # build the demo warehouse
pytest -q                     # 53 offline tests, no API key needed
insightpilot setup-ollama     # optional: local fallback (starts Ollama, downloads the model)
insightpilot status           # readiness of every provider in the failover chain
insightpilot check            # send one test request through the chain
```

### Choose an LLM provider (free options included)

| `INSIGHTPILOT_PROVIDER` | Cost | Key | Notes |
|---|---|---|---|
| `gemini` *(default)* | **Free tier** | `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) | No credit card. Largest free token limits. |
| `groq` | **Free tier** | `GROQ_API_KEY` from [Groq Console](https://console.groq.com/keys) | Very fast; low tokens-per-minute on the free tier. |
| `ollama` | **Free, local** | none | Needs a machine with enough RAM/GPU for a tool-calling model. |
| `openrouter` | Free models available | `OPENROUTER_API_KEY` | Set `INSIGHTPILOT_MODEL` to a `:free` model. |
| `anthropic` | Paid | `ANTHROPIC_API_KEY` | Highest analysis quality. |

Free tiers have per-minute and per-day request limits (check your provider's dashboard), and one analysis makes about 10–25 model calls. The app spaces out requests and retries rate-limit errors automatically. `insightpilot models` lists the models your key can use.

### Automatic failover (Gemini → Gemini Flash-Lite → local Ollama)

```bash
# .env
INSIGHTPILOT_PROVIDER=gemini
GEMINI_API_KEY=...
INSIGHTPILOT_FALLBACK_PROVIDERS=gemini:gemini-flash-lite-latest,ollama:qwen3:4b   # comma-separated chain
```

If the primary provider runs out of quota, the network is down, or the provider has an outage, calls move to the next provider in the chain, even in the middle of an analysis. The UI shows a 🔀 event when this happens. The failed provider is then skipped for 10 minutes so later runs don't wait on it. Gemini's free tier has a daily request limit per model (about 20 a day for Flash when I tested it, and one analysis makes about 15 calls), which is why the chain tries a second Gemini model before going local. Two models from the same provider get separate cool-downs, so running out of Flash doesn't also skip Flash-Lite. Bad requests are not failed over, because they would fail on any provider. Provider-specific tool-call data (such as Gemini thought signatures) is only sent back to the provider that produced it. If the primary has no key configured, the chain starts with the next provider. For Ollama: install it and run `insightpilot setup-ollama` once. After that you don't need to start it yourself: if the Ollama server is down when a failover happens, the app starts `ollama serve` in the background. Provider readiness is reported by `insightpilot status`, by the UI sidebar and by `GET /health`, which returns `degraded` when no provider is ready. On low-RAM machines, set `OLLAMA_CONTEXT_LENGTH=16384` so the agents' prompts aren't cut off.

**Use it three ways:**

```bash
# 1. Web UI
streamlit run app/streamlit_app.py                 # http://localhost:8501

# 2. REST API
uvicorn insightpilot.api:app --reload              # docs at http://localhost:8000/docs
curl -X POST localhost:8000/analyze -H "content-type: application/json" \
     -d '{"question": "Why did revenue in the North region drop in 2026?"}'

# 3. CLI
insightpilot ask "Which channel has the worst return rate, and why?"
```

**Docker:** `cp .env.example .env`, then `docker compose up --build` → API on `:8000`, UI on `:8501`. The containers reach an Ollama server running on your machine through `host.docker.internal`, so the local fallback keeps working inside Docker.

## Evaluation

```bash
python evals/run_evals.py
```

Each case in [`evals/cases.json`](evals/cases.json) is graded on whether the final report reaches the planted conclusion (keyword groups or a SQL-computed ground-truth answer), plus whether out-of-scope questions are correctly declined. The runner reports pass rate, critic approval rate, SQL error rate, average latency and average cost, and saves a JSON result file.

My last run, on the free Gemini tier (Flash hit its daily limit partway through, so most
cases ran on Flash-Lite through the failover chain):

| Case | Result | Queries | SQL errors | Time (s) |
|---|---|---|---|---|
| north_revenue_drop | ❌ | 17 | 0 | 168 |
| return_rate_driver | ✅ | 11 | 0 | 148 |
| seasonality | ✅ | 12 | 0 | 167 |
| top_region_2025 | ✅ | 7 | 0 | 132 |
| out_of_scope | ✅ | 0 | 0 | 15 |

**4 of 5 passed, with no SQL errors.** The one miss is the hardest case: the analyst found
the North marketing cut but used up its 14-step budget before it got to the Electronics
price rise. Raising `INSIGHTPILOT_MAX_AGENT_STEPS` or using a stronger model should close
that gap; I'd rather show the real result than tune the evals until they pass.

| Case | What it tests |
|---|---|
| `north_revenue_drop` | Root-cause analysis across price, volume and marketing |
| `return_rate_driver` | Finding an interaction effect (channel × category) |
| `seasonality` | Time-series aggregation |
| `top_region_2025` | Exact answer checked against SQL ground truth |
| `out_of_scope` | Declining questions the data can't answer |

## Project structure

```text
insightpilot/
├── src/insightpilot/
│   ├── agents/
│   │   ├── planner.py      # question -> AnalysisPlan (structured output)
│   │   ├── analyst.py      # tool-use loop: SQL, charts, findings
│   │   ├── critic.py       # verifies findings against evidence
│   │   ├── reporter.py     # executive report
│   │   └── tools.py        # strict JSON-schema tool definitions
│   ├── data/
│   │   ├── generate.py     # synthetic warehouse with planted ground truth
│   │   └── schema.py       # semantic layer: column docs + metric definitions
│   ├── orchestrator.py     # plan -> analyze -> review -> revise -> report
│   ├── database.py         # read-only, guard-railed SQL execution
│   ├── llm.py              # LLM protocol + Claude backend, usage & cost tracking
│   ├── llm_openai.py       # OpenAI-compatible backend (Gemini, Groq, Ollama...)
│   ├── llm_fallback.py     # automatic failover between providers
│   ├── ollama.py           # auto-start + readiness checks for the local fallback
│   ├── providers.py        # provider presets and factory
│   ├── models.py           # Pydantic domain models
│   ├── charts.py           # ChartSpec -> Vega-Lite
│   ├── api.py              # FastAPI service
│   └── cli.py              # command-line interface
├── app/streamlit_app.py    # web UI
├── evals/                  # end-to-end evaluation suite
├── tests/                  # offline unit + integration tests (fake LLM)
├── Dockerfile · docker-compose.yml · .github/workflows/ci.yml
```

## Configuration

All settings can be overridden with environment variables (or `.env`):

| Variable | Default | Purpose |
|---|---|---|
| `INSIGHTPILOT_PROVIDER` | `gemini` | `gemini`, `groq`, `ollama`, `openrouter`, `anthropic`, `openai_compatible` |
| `INSIGHTPILOT_MODEL` | provider default | Model for all agents |
| `INSIGHTPILOT_FALLBACK_PROVIDERS` | empty | Failover chain, e.g. `gemini:gemini-flash-lite-latest,ollama:qwen3:4b` |
| `INSIGHTPILOT_MIN_SECONDS_BETWEEN_CALLS` | provider default | Request spacing for free-tier rate limits |
| `INSIGHTPILOT_EFFORT` | `medium` | Claude only: `low` … `max`; trades depth for cost/latency |
| `INSIGHTPILOT_MAX_AGENT_STEPS` | `14` | Tool-call budget for the analyst |
| `INSIGHTPILOT_MAX_REVISIONS` | `1` | Critic → analyst revision rounds |
| `INSIGHTPILOT_MAX_RESULT_ROWS` | `200` | Row cap per query returned to the model |

## Design decisions

- **Explicit agent loop instead of a framework.** The orchestration is about 150 lines of plain Python. Every step is visible, debuggable and unit-tested, and there is no framework lock-in.
- **SQLite for the demo.** It needs no server, so anyone can clone and run the project. The `Database` class is the only component that touches SQL, so it can be swapped for Postgres, DuckDB or Snowflake.
- **Critic as a separate agent.** A reviewer that only sees the evidence log catches mistakes that the analyst, anchored on its own reasoning, tends to miss.

## Roadmap

- [ ] Connectors for Postgres / BigQuery / DuckDB-on-Parquet
- [ ] Streaming agent progress over Server-Sent Events in the API
- [ ] Python sandbox tool for statistical tests (t-tests, regressions)
- [ ] Multi-turn follow-up questions with conversation memory
- [ ] Larger eval set + regression tracking in CI

## License

MIT
