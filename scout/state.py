"""Typed graph state.

Fields are grouped by the step that writes them. ``Annotated[..., reducer]``
marks channels that *accumulate* across node runs (or across parallel Send
branches) instead of being overwritten:

* ``operator.add`` appends lists (log-style channels, parallel batch results);
* ``add_messages`` appends/removes chat messages by id (the fetch conversation).

Everything else is last-write-wins.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import (
    BatchResult,
    ClarificationRound,
    Fact,
    FetchLogEntry,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    RequestAssessment,
    SearchPlan,
)


class ScoutInput(TypedDict, total=False):
    """What a caller passes in: structured fields and/or free text."""

    request: HiringRequest | dict
    request_text: str


class ScoutState(TypedDict, total=False):
    # ---- Step 1: intake -------------------------------------------------- #
    request: HiringRequest            # normalised request (structured fields)
    request_text: str                 # original free text, if any
    preferences: dict                 # long-term memory loaded from the Store

    # ---- Step 2: clarify (human-in-the-loop) ----------------------------- #
    assessment: RequestAssessment     # LLM reading: role, location, is_clear, questions
    clarifications: Annotated[list[ClarificationRound], operator.add]  # Q&A per pause
    clarify_rounds: int               # pauses so far (bounded by RunContext.max_clarify_rounds)

    # ---- Step 3: plan & fetch -------------------------------------------- #
    plan: SearchPlan                  # current search plan (rewritten when broadened)
    plan_review: str                  # outcome of the optional plan-approval pause
    fetch_messages: Annotated[list[AnyMessage], add_messages]  # tool-calling conversation (per attempt)
    raw_postings: Annotated[list[Posting], operator.add]       # every posting fetched, incl. duplicates
    fetch_log: Annotated[list[FetchLogEntry], operator.add]    # one entry per tool call
    api_calls: int                    # Adzuna HTTP calls used (budget)
    market_total: int | None          # Adzuna's total match count for the primary query
    fatal_error: str | None           # non-retryable fetch error (e.g. bad credentials)
    fetch_attempts: int               # initial fetch = 1; each broadening adds 1
    broadening: Annotated[list[str], operator.add]             # what each retry changed
    relevance: dict[str, bool]        # posting id -> relevant? (screened once per posting)
    postings_unique: int              # unique postings after de-duplication
    postings: list[Posting]           # unique AND relevant postings: the analysis input

    # ---- Step 4: analyse (parallel batches via Send) ---------------------- #
    batch_results: Annotated[list[BatchResult], operator.add]  # one per batch, merged by reducer
    stats: MarketStats                # deterministic statistics
    facts: list[Fact]                 # numbered statements the brief must cite

    # ---- Step 5: brief ---------------------------------------------------- #
    brief: MarketBrief
    brief_markdown: str

    # ---- cross-cutting ---------------------------------------------------- #
    assumptions: Annotated[list[str], operator.add]  # surfaced in run notes
    warnings: Annotated[list[str], operator.add]     # degradations/fallbacks, surfaced in run notes


class BatchTask(TypedDict):
    """Private input of one ``analyse_batch`` branch (sent via the Send API)."""

    batch_id: int
    role: str
    postings: list[Posting]
