# Talent Market Scout: Write-up

**Repo:** https://github.com/srini2k03/Joveo_Talent_Agent_Assessment · Stack: LangGraph 1.3, LangChain 1.6, Gemini (`gemini-flash-latest`), Adzuna API, Pydantic, Streamlit

## Architecture

The agent is one explicit `StateGraph` with 13 nodes ([diagram](docs/graph.png)):
`intake → assess_request ⇄ clarify → plan_search → (review_plan) → fetch_agent ⇄ run_tools → collect_postings → (broaden_search ↺) → analyse_batch ×N → merge_analysis → write_brief → save_memory`.

**State** is a typed `TypedDict` grouped by step. Channels that accumulate use reducers: Q&A rounds,
the fetch log, raw postings, assumptions/warnings (`operator.add`), the tool-calling conversation
(`add_messages`, reset with `RemoveMessage` when the search is broadened), and `batch_results`, which is
how parallel `Send` branches fan back in. Run settings (thresholds, retry limits, pause switches, user id)
are the graph's **context schema**, not state, so state only holds what the agent learned.

**Both decisions are routers in the graph**, not hidden in prompts: `route_after_assess` (clear → plan,
unclear → pause, rounds exhausted → proceed on stated assumptions) and `route_after_collect` (enough
relevant postings → `Send` one branch per batch; too few → broaden, at most twice; zero → "no data" brief).

**Tool calling:** `search_jobs` is a LangChain `@tool` bound to the model. The model chooses queries and
how many results per title variant; a small `run_tools` node executes calls. The tool uses
`content_and_artifact`: the model sees a one-line summary while the full postings go straight into state,
so hundreds of ads never enter the prompt.

**Key design choice: the LLM writes words, code owns numbers.** The LLM does judgement work: clarity,
title variants, relevance screening, per-posting skill/pay extraction, narrative. All statistics (counts,
recency, employer share, pay median/P25–P75, skill shares counted once per posting with alias merging)
are computed in Python and turned into numbered facts. The brief must cite fact IDs; an insight's
confidence is capped by its evidence (High ≥ 30 postings, Medium 10–29, Low below; pay needs ≥ 20
consistent salaries for High), and uncited insights are dropped. This is what makes every number traceable.

## Human-in-the-loop

**Pause 1 (clarify):** when the request is ambiguous ("Engineer, Texas"), the `clarify` node calls
`interrupt({...questions})`. LangGraph checkpoints state (`InMemorySaver`, keyed by `thread_id`) and
returns the questions to the caller (CLI prompt or Streamlit form). The caller resumes with
`Command(resume=answers)` on the **same thread**; LangGraph re-runs `clarify` from the top, `interrupt()`
returns the answers, they are appended to state, and the graph loops back to `assess_request` to re-judge
with the answers. The node has no side effects before `interrupt()`, so the re-run is safe. Vague answers
get at most one more round; after that the agent proceeds on explicit assumptions written into the run
notes. Clear requests skip the pause entirely.
**Pause 2 (optional, `--review-plan`):** `review_plan` interrupts with the search plan; the user approves,
edits fields, or describes a change in words (applied by the LLM).

## Failure modes (honest)

- **Outlook is a demand-side judgement.** We see job ads, not candidates, so "Hard to fill" vs "Competitive" is the LLM's reading of demand signals, not a measured supply/demand ratio.
- **Skills are undercounted.** Adzuna gives ~500-character snippets, so later-listed skills are missed; counts are lower bounds. Extraction quality depends on the model and occasionally merges or splits skills the alias map does not know.
- **Pay is thin in some markets.** In India few ads disclose pay; the band is then omitted or Low confidence. Pay without a stated period is classified by magnitude, which can misread edge cases (filtered as outliers, but not perfectly).
- **Relevance screening can err at the margin** (e.g. keeping "Data Engineer" in a Data Analyst search), and title-only search misses unusually titled ads.
- **Clarity judgement is model-dependent:** it may occasionally ask about something a recruiter would consider clear, or miss an ambiguity. The deterministic guard only covers missing roles and unsupported countries.
- **Pauses are not durable across restarts** with the in-memory checkpointer, and FX conversion uses fixed approximate rates (flagged in the brief).

## What's next

1. **Supply-side signal** (e.g. candidate-profile or job-seeker search volume) to make the outlook evidence-based, plus historical snapshots to show trends.
2. **Full job descriptions** for skills (where terms allow), and embedding-based skill clustering instead of an alias map.
3. **Evaluation set:** a few dozen labelled requests and postings to measure clarity decisions, relevance precision and extraction accuracy across models, and tune thresholds.
4. **Durable runs:** `SqliteSaver`/Postgres checkpointer and a FastAPI service so pauses survive restarts and several CSMs can share runs; a cache for repeated Adzuna queries.
5. **Richer memory:** remember per-client defaults (preferred titles, regions) and past briefs for comparison.
