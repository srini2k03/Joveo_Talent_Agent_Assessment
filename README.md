# Talent Market Scout 🔎

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore", or a vague one like "Engineer, Texas") into an **evidence-backed talent
market brief**: how many jobs are open, what they pay, which skills employers want, and how hard the
role will be to hire. Every number in the brief traces back to real job postings from the
[Adzuna API](https://developer.adzuna.com/).

```
python -m scout "Engineer, Texas"
⏸  The agent needs clarification (round 1):
   Q1. Which kind of engineer: software, civil, mechanical or electrical?
   Q2. All of Texas, or one metro such as Austin, Dallas or Houston?
...
# Talent Market Brief: Software Engineer, Austin, Texas
```

- **Live demo:** https://joveotalentagentassessment-cbdxmtl2mmhjptgekpxdtc.streamlit.app/ (Streamlit Community Cloud, free tier: if it's asleep, click to wake it; a run uses the shared free Gemini quota)
- **Write-up (1 page):** [WRITEUP.md](WRITEUP.md)
- **Sample runs:** [samples/](samples/): one clear request, one ambiguous request (JSON + Markdown + transcript of the questions asked)

---

## What it does

1. **Intake:** accepts a role, a location and optional details (seniority, work mode, currency, pay period) into a typed graph state, and loads the user's saved preferences.
2. **Clarify (human-in-the-loop):** an LLM judges whether the request is clear. If not, the graph **pauses with `interrupt()`**, shows 1–3 targeted questions, and **resumes on the same thread with `Command(resume=answers)`**. Vague answers trigger at most one more round, then the agent proceeds on explicit, recorded assumptions.
3. **Plan & gather:** drafts a search plan (title variants, location, date window, target). Optionally pauses again so the user can **approve or edit the plan**. The model then **decides the `search_jobs` tool calls** (a LangChain `@tool` bound to the model); postings are de-duplicated and screened for relevance. **Too few? Broaden and fetch again, at most twice**, then continue and say so in the brief.
4. **Analyse:** postings are split into batches that run **in parallel via LangGraph's `Send` API** (LLM extracts skills, seniority, work mode and pay stated in text); results are merged and **all statistics are computed in code**.
5. **Brief:** the LLM writes the narrative through a **Pydantic schema**, citing numbered facts; code attaches the numbers, caps each insight's confidence at what the evidence supports, and renders JSON + Markdown.
6. **Remember:** explicit preferences (e.g. "show pay in USD") are saved to a **LangGraph `Store`** and reused in later runs.

![LangGraph graph](docs/graph.png)

<details><summary>Graph as Mermaid (auto-exported from the compiled graph)</summary>

See [docs/graph.mmd](docs/graph.mmd). Solid arrows are fixed edges; dotted arrows are conditional edges.
</details>

## Requirements coverage

| Requirement | Where |
|---|---|
| `StateGraph` with a typed state schema | [`scout/state.py`](scout/state.py) (`ScoutState` TypedDict, reducers documented field by field), [`scout/graph.py`](scout/graph.py) |
| Step 2 pause with `interrupt()` + `Command(resume=...)` | `clarify` node in [`scout/nodes.py`](scout/nodes.py); resumed in [`scout/runner.py`](scout/runner.py) and [`app.py`](app.py) |
| Checkpointer so a paused run resumes on the same thread | `InMemorySaver` (MemorySaver) in `make_checkpointer()`, keyed by `thread_id` |
| Conditional edges for both decisions | `route_after_assess` (clarify vs skip), `route_after_collect` (enough vs broaden, max 2 retries) |
| Jobs API as a LangChain `@tool` bound to the model | `search_jobs` in [`scout/tools/adzuna.py`](scout/tools/adzuna.py), bound in `fetch_agent` via `bind_tools` |
| Structured output via Pydantic (JSON + Markdown) | [`scout/schemas.py`](scout/schemas.py) → `MarketBrief`; [`scout/render.py`](scout/render.py) |
| Two sample runs | [`samples/`](samples/) |
| ➕ Minimal web UI handling the pause | [`app.py`](app.py) (Streamlit) |
| ➕ Second pause: approve/edit the search plan | `review_plan` node (enable with `--review-plan` or the UI checkbox) |
| ➕ Parallel batch analysis with `Send` | `route_after_collect` → `analyse_batch` × N → `merge_analysis` |
| ➕ Retries / fallback model for malformed output | `invoke_structured` in [`scout/llm.py`](scout/llm.py): self-repair retry, then fallback model, then a deterministic fallback per node |
| ⭐ Long-term memory with a LangGraph `Store` | [`scout/memory.py`](scout/memory.py) (`SqliteStore`, namespace `("scout", user_id)`) |

## Setup

Requires **Python 3.11+** (developed on 3.13).

```bash
git clone https://github.com/srini2k03/Joveo_Talent_Agent_Assessment.git
```

```bash
cd Joveo_Talent_Agent_Assessment && python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Then fill in `.env`:

| Variable | Notes |
|---|---|
| `GOOGLE_API_KEY` | Free Gemini key from [Google AI Studio](https://aistudio.google.com/apikey). Default model `gemini-flash-latest`, fallback `gemini-flash-lite-latest`. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free from [developer.adzuna.com](https://developer.adzuna.com/). |
| `LLM_PROVIDER`, `LLM_MODEL` | Optional. `openai` or `anthropic` also work (set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`); Gemini is the tested default. |

## Run

**CLI** (pauses in the terminal and asks you the questions):

```bash
python -m scout "Data Analyst, Bangalore"
```

```bash
python -m scout "Engineer, Texas" --review-plan --out runs/engineer_texas
```

Useful flags: `--role/--location/--seniority/--work-mode/--currency/--pay-period` for structured input,
`--answer "..."` (repeatable) to script answers to clarifying questions, `--plan-decision approve`,
`--target 250` (postings to aim for), `--min-postings 25` (the "enough postings" threshold),
`--user-id alice` (whose remembered preferences to use), `--json`, `-v`.

**Web UI:**

```bash
streamlit run app.py
```

The UI shows clarifying questions as a form, lets you approve or edit the plan, streams node-by-node
progress, and offers the brief as Markdown/JSON downloads. It can be deployed on Streamlit Community
Cloud: point it at `app.py` and paste the keys from `.streamlit/secrets.toml.example` into the app's Secrets.

**Reproduce the samples:**

```bash
python -m scout "Data Analyst, Bangalore" --out samples/01_clear_data_analyst_bangalore
```

```bash
python -m scout "Engineer, Texas" --out samples/02_ambiguous_engineer_texas
```

**Tests** (offline: scripted LLM + fake Adzuna, no keys needed):

```bash
pytest -q
```

**LangGraph Studio** (optional, to inspect the graph and step through pauses): `pip install "langgraph-cli[inmem]"` then `langgraph dev`.

## Design

### State (field by field: [`scout/state.py`](scout/state.py))

| Step | Fields | Why |
|---|---|---|
| Intake | `request` (HiringRequest), `request_text`, `preferences` | The typed request; preferences loaded from the Store. |
| Clarify | `assessment` (RequestAssessment), `clarifications` (append), `clarify_rounds` | The LLM's reading + questions; every Q&A round is kept for the run notes; the round counter bounds the loop. |
| Plan/fetch | `plan`, `plan_review`, `fetch_messages` (add_messages), `raw_postings` (append), `fetch_log` (append), `api_calls`, `market_total`, `fatal_error`, `fetch_attempts`, `broadening` (append), `relevance`, `postings_unique`, `postings` | The tool-calling conversation lives in its own message channel (reset on broadening); postings travel as tool *artifacts* so the model never sees hundreds of ads; counters drive the retry decision. |
| Analyse | `batch_results` (append: merged from parallel `Send` branches), `stats`, `facts` | Each branch appends one `BatchResult`; the reducer is what makes fan-in work. |
| Brief | `brief` (MarketBrief), `brief_markdown` | The final outputs. |
| Cross-cutting | `assumptions` (append), `warnings` (append) | Anything assumed or degraded is surfaced in the brief's run notes, never hidden. |

Per-run settings (thresholds, limits, which pauses are on, user id) are **not** state: they are the
graph's `context_schema` (`RunContext` in [`scout/config.py`](scout/config.py)), read via `runtime.context`.

### Routing decisions (made in the graph, not in prompts)

- **Request clear?** `route_after_assess`: clear → `plan_search`; unclear and rounds left → `clarify` (pause); rounds exhausted → `plan_search` with assumptions flagged. A deterministic guard also forces a question when the role is missing or the country isn't covered by the jobs API.
- **Enough postings?** `route_after_collect`: ≥ `min_postings` relevant postings → fan out to `analyse_batch` with `Send`; too few and fewer than 2 retries used → `broaden_search` → fetch again; retries used up → analyse what we have (shortfall noted); zero postings → `write_brief` (explicit "no data" brief). Fatal API errors (bad credentials) skip pointless retries.

### "The LLM writes words, code owns numbers"

The LLM extracts per-posting facts and writes the narrative; **all counts, medians, percentiles and
shares are computed in [`scout/analysis.py`](scout/analysis.py)**. Statistics are turned into numbered
`Fact`s (D = demand, C = compensation, S = skills, T = titles). The brief-writer must cite fact IDs for every insight;
insights citing nothing valid are dropped, lead skills must be skills that were actually counted, and the
salary band is filled from the computed P25–P75, never from the model.

### Confidence thresholds

An insight inherits the **minimum** confidence ceiling of the facts it cites; the LLM can lower it but never raise it.

| Tag | Rule | Reasoning |
|---|---|---|
| High | ≥ 30 postings behind the finding (pay: ≥ 20 disclosed salaries **and** middle-50% spread ≤ 60% of median) | A share's 95% margin of error is ≤ ±18 pts at n = 30 |
| Medium | 10–29 postings (pay: ≥ 8) | ≤ ±31 pts: right direction, numbers may move |
| Low | fewer | anecdotal / directional only |

Pay converted between currencies is capped at Medium; Adzuna's *predicted* salaries are always Low and never mixed into the disclosed-pay median.

### Compensation normalisation

One value per posting (midpoint of min/max), annualised then converted to the requested period.
Sources: employer-disclosed Adzuna fields first, then pay stated in the description (read by the LLM with
its period, e.g. "₹6–8 LPA", "$45/hr"). Pay with no stated period is classified by magnitude per currency
(e.g. USD ≤ 150 → hourly, ≤ 12,000 → monthly) and annualised at 2,080 h/yr or ×12. Implausible values and
outliers beyond 4× the median are dropped and counted.

### Edge cases

| Case | Handling |
|---|---|
| > 200 postings | Batches of 40 analysed in parallel (`Send`), merged deterministically; postings are never sent to the model in one prompt. |
| Niche role / small location | Up to 2 broadening rounds (location → date window → titles), then a brief with a **shortfall note**, capped confidence; zero results → explicit "no data" brief. |
| Vague request / vague answer | Bounded clarification loop (default 2 rounds), then proceeds with assumptions listed in run notes. |
| Hourly vs annual, missing pay | Normalisation above; disclosure rate reported; band omitted below 5 disclosed salaries (Adzuna estimate shown, labelled). |
| Rate limits, timeouts, errors | HTTP retries with backoff + `Retry-After`; auth errors are fatal (no retry storm); per-run API call budget; the tool returns errors to the model instead of raising. |
| Malformed LLM output | Self-repair retry → fallback model → deterministic node fallback, each recorded in warnings. |
| Prompt injection in job ads | Ads are fenced as data; the model only emits structured fields; numbers come from code. |

### Project structure

```
scout/
  graph.py      StateGraph wiring (nodes, edges, routers)
  nodes.py      node functions + routing decisions
  state.py      typed state schema
  schemas.py    Pydantic models (domain, LLM outputs, MarketBrief)
  prompts.py    every prompt
  llm.py        model factory, structured output with repair + fallback
  analysis.py   dedupe, pay normalisation, skill merging, stats, facts, confidence
  tools/adzuna.py  Adzuna client + search_jobs @tool
  memory.py     LangGraph Store helpers (long-term preferences)
  render.py     Markdown renderer
  runner.py     stream / pause / resume loop, saving outputs
  __main__.py   CLI
app.py          Streamlit UI
tests/          offline tests (graph paths, analysis, API client, LLM repair)
samples/        two real runs
```

## Known limitations

- **Demand-side only.** Job ads show demand, not candidate supply, so the hiring outlook is inferred from demand intensity, freshness, employer spread, pay and skill specialisation.
- **Snippets, not full ads.** Adzuna returns truncated descriptions (~500 chars), so skill counts are lower bounds and skills listed late in an ad are missed.
- **Pay coverage varies by market.** In some countries (e.g. India) few ads disclose pay; the band is then omitted or Low confidence, and Adzuna's own estimates are shown separately.
- **Period inference is heuristic.** Pay without a stated period is classified by magnitude; edge cases (e.g. high monthly vs low annual) can be misread. They are bounded by outlier filtering and noted.
- **Adzuna coverage:** 19 countries; title-only matching can miss creatively titled roles. Relevance screening is LLM-based on titles and can be wrong at the margin.
- **FX rates are fixed approximations** (only used when a different reporting currency is requested; flagged and capped at Medium).
- **In-memory checkpointer:** a paused run survives within a process (CLI session / Streamlit server), not a restart. Swapping in `SqliteSaver` would make pauses durable.
- **Free-tier quotas.** Everything runs on free keys, but the Gemini free tier caps requests per day per model (20/day for the Flash models when this was built). One run uses roughly 8–12 LLM calls. When the primary model is exhausted the agent switches to the fallback model, which has its own quota. After that the agent falls back to rule-based steps and says so in the run notes. Adzuna calls are capped per run (`max_api_calls`, default 20).
