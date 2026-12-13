"""Graph nodes and routing functions.

Each node is a plain function ``(state, runtime) -> partial state update``.
Routers (``route_*``) are the graph's decisions; they read state and the run
context and return the next node name (or a list of ``Send`` objects).

Failure policy: a node never lets an LLM or API failure crash the run. It
falls back to a deterministic behaviour and appends a human-readable line to
``warnings``, which ends up in the brief's run notes.
"""

from __future__ import annotations

import logging
import math
import uuid
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

import scout.llm as llm
from scout import analysis, memory, prompts
from scout.config import ADZUNA_COUNTRIES, COUNTRY_NAMES, FX_PER_USD, RunContext
from scout.render import render_markdown
from scout.schemas import (
    BatchExtraction,
    BatchResult,
    BriefDraft,
    BroadenedPlan,
    ClarificationRound,
    FetchLogEntry,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    Posting,
    Recommendations,
    RelevanceScreen,
    RequestAssessment,
    RunNotes,
    SalaryBand,
    SearchPlan,
    SearchPlanDraft,
)
from scout.state import BatchTask, ScoutState
from scout.tools import adzuna

log = logging.getLogger(__name__)

MIN_SALARIES_FOR_BAND = 5
SCREEN_CHUNK = 120


def _ctx(runtime: Runtime[RunContext] | None) -> RunContext:
    ctx = getattr(runtime, "context", None)
    return ctx if isinstance(ctx, RunContext) else RunContext()


def _store(runtime: Runtime | None):
    return getattr(runtime, "store", None)


# =========================================================================== #
# Step 1: intake
# =========================================================================== #
def intake(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Normalise the input into a typed ``HiringRequest`` and load user memory."""
    ctx = _ctx(runtime)
    raw = state.get("request")
    text = (state.get("request_text") or "").strip()
    if isinstance(raw, HiringRequest):
        req = raw.model_copy()
    elif isinstance(raw, dict):
        req = HiringRequest(**raw)
    else:
        req = HiringRequest()
    if text:
        req.raw_text = req.raw_text or text
        if not req.role and not req.location:
            head, _, tail = text.partition(",")
            req.role, req.location = head.strip(), tail.strip()
    prefs = memory.load_preferences(_store(runtime), ctx.user_id)
    return {
        "request": req,
        "request_text": text,
        "preferences": prefs,
        "clarify_rounds": 0,
        "fetch_attempts": 0,
        "api_calls": 0,
        "market_total": None,
        "fatal_error": None,
        "relevance": {},
    }


# =========================================================================== #
# Step 2: assess clarity -> (clarify pause) -> re-assess
# =========================================================================== #
_COUNTRY_HINTS = {
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "pune": "in",
    "hyderabad": "in", "chennai": "in", "london": "gb", "uk": "gb", "england": "gb", "manchester": "gb",
    "germany": "de", "berlin": "de", "france": "fr", "paris": "fr", "canada": "ca", "toronto": "ca",
    "australia": "au", "sydney": "au", "singapore": "sg", "netherlands": "nl", "amsterdam": "nl",
}


def _fallback_assessment(req: HiringRequest) -> RequestAssessment:
    """Rule-based reading used only if the LLM is unavailable."""
    loc = req.location or ""
    country = next((c for k, c in _COUNTRY_HINTS.items() if k in loc.lower()), "us")
    return RequestAssessment(
        role=req.role or (req.raw_text or ""), role_is_ambiguous=False, location=loc,
        location_is_ambiguous=False, country_code=country, search_location=loc,
        seniority=req.seniority, work_mode=req.work_mode, currency=req.currency,
        pay_period=req.pay_period, is_clear=bool(req.role and loc), ambiguities=[],
        questions=[] if (req.role and loc) else ["Which role and which location (city or country) should I research?"],
        assumptions=[f"Rule-based reading (LLM unavailable): role '{req.role}', location '{loc}', country {country}."],
    )


def _guard_assessment(a: RequestAssessment, req: HiringRequest, rounds_done: int) -> RequestAssessment:
    """Deterministic consistency checks on the LLM's assessment."""
    a = a.model_copy(deep=True)
    a.country_code = (a.country_code or "").strip().lower()
    a.country_code = {"uk": "gb"}.get(a.country_code, a.country_code)
    # Explicit user values always win over the model's reading.
    a.seniority = req.seniority or a.seniority
    a.work_mode = req.work_mode or a.work_mode
    a.currency = (req.currency or a.currency or None)
    a.pay_period = req.pay_period or a.pay_period
    questions = [q.strip() for q in a.questions if q and q.strip()]

    if not a.role.strip():
        a.is_clear = False
        questions.insert(0, "Which role are you hiring for?")
    if a.country_code not in ADZUNA_COUNTRIES:
        a.is_clear = False
        a.location_is_ambiguous = True
        supported = ", ".join(COUNTRY_NAMES[c] for c in sorted(ADZUNA_COUNTRIES))
        questions.append(f"The jobs data covers: {supported}. Which country (and city or region) should I search?")
    # A flagged ambiguity overrides a contradictory "clear" on the first pass;
    # after the user has answered once, trust the model to avoid nagging.
    if rounds_done == 0 and (a.role_is_ambiguous or a.location_is_ambiguous):
        a.is_clear = False
    if not a.is_clear and not questions:
        questions = [f"Could you clarify: {amb}?" for amb in a.ambiguities[:3]] or [
            "Could you be more specific about the role and the location?"
        ]
    a.questions = [] if a.is_clear else list(dict.fromkeys(questions))[:3]
    return a


def assess_request(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """LLM judges whether the request is clear; proposes 1-3 questions if not."""
    req = state["request"]
    rounds = state.get("clarifications", [])
    warnings: list[str] = []
    try:
        res = llm.invoke_structured(
            RequestAssessment,
            prompts.assess_messages(req, rounds, state.get("preferences", {})),
            label="assess_request",
        )
        assessment = res.value
        warnings += res.notes
    except llm.LLMError as e:
        assessment = _fallback_assessment(req)
        warnings.append(f"Request assessment fell back to rules (LLM error: {str(e)[:120]}).")
    return {
        "assessment": _guard_assessment(assessment, req, state.get("clarify_rounds", 0)),
        "warnings": warnings,
    }


def route_after_assess(state: ScoutState, runtime: Runtime[RunContext]) -> str:
    """Decision 1, request clear? -> plan; unclear -> ask (bounded rounds)."""
    if state["assessment"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) < _ctx(runtime).max_clarify_rounds:
        return "clarify"
    return "plan_search"  # proceed on the stated assumptions; flagged in run notes


def normalize_answers(reply, questions: list[str]) -> list[str]:
    """Accept a list, a {question|index: answer} dict, {'answers': [...]}, or one string."""
    n = len(questions)
    if isinstance(reply, dict) and "answers" in reply:
        reply = reply["answers"]
    if isinstance(reply, dict):
        out = []
        for i, q in enumerate(questions):
            out.append(str(reply.get(q, reply.get(str(i), reply.get(i, ""))) or ""))
        return out
    if isinstance(reply, (list, tuple)):
        vals = [str(x or "").strip() for x in reply][:n]
        return vals + [""] * (n - len(vals))
    text = str(reply or "").strip()
    if not text:
        return [""] * n
    if n <= 1:
        return [text]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == n:
        return lines
    return [text] + ["(see combined reply above)"] * (n - 1)


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP pause #1.

    ``interrupt()`` saves a checkpoint and returns control to the caller with
    the questions. When the caller invokes ``Command(resume=answers)`` on the
    same thread, LangGraph re-runs this node from the top and ``interrupt()``
    returns the answers. (So nothing before ``interrupt()`` has side effects.)
    """
    a = state["assessment"]
    rnd = state.get("clarify_rounds", 0) + 1
    questions = a.questions or ["Could you be more specific about the role and the location?"]
    reply = interrupt(
        {
            "type": "clarification",
            "round": rnd,
            "questions": questions,
            "ambiguities": a.ambiguities,
            "default_assumptions": a.assumptions,
        }
    )
    answers = normalize_answers(reply, questions)
    return {
        "clarifications": [ClarificationRound(round=rnd, questions=questions, answers=answers)],
        "clarify_rounds": rnd,
    }


# =========================================================================== #
# Step 3: plan -> (optional review pause) -> fetch loop -> collect -> broaden?
# =========================================================================== #
def _clean_list(items: list[str], limit: int) -> list[str]:
    seen: dict[str, str] = {}
    for it in items or []:
        it = (it or "").strip()
        if it and it.lower() not in seen:
            seen[it.lower()] = it
    return list(seen.values())[:limit]


#: Seniority words are an analysis dimension, not a different occupation: excluding
#: them (e.g. "Entry") would silently skew the seniority mix the brief reports.
_SENIORITY_WORDS = {
    "entry", "junior", "jr", "mid", "senior", "sr", "lead", "principal", "staff", "head",
    "intern", "internship", "trainee", "graduate", "fresher", "associate", "manager",
}


def _safe_excludes(excludes: list[str], titles: list[str]) -> list[str]:
    """Never exclude a word from our own title variants, or a seniority word."""
    title_words = {w.lower() for t in titles for w in t.split()}
    kept = [e for e in excludes or []
            if (e or "").strip() and e.strip().lower() not in title_words
            and e.strip().lower().strip(".") not in _SENIORITY_WORDS and " " not in e.strip()]
    return _clean_list(kept, 4)


def _build_plan(draft: SearchPlanDraft, a: RequestAssessment, ctx: RunContext) -> SearchPlan:
    titles = _clean_list(draft.title_variants, 4) or [a.role]
    return SearchPlan(
        title_variants=titles,
        country=a.country_code if a.country_code in ADZUNA_COUNTRIES else "us",
        location=(a.search_location or "").strip(),
        max_days_old=max(7, min(int(draft.max_days_old or 30), 60)),
        exclude_keywords=_safe_excludes(draft.exclude_keywords, titles),
        target_postings=ctx.target_postings,
        min_postings=ctx.min_postings,
        rationale=draft.rationale,
    )


def plan_search(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Draft the search plan: title variants, location, date window, target."""
    ctx = _ctx(runtime)
    a, req = state["assessment"], state["request"]
    warnings: list[str] = []
    try:
        res = llm.invoke_structured(SearchPlanDraft, prompts.plan_messages(a, req), label="plan_search")
        draft = res.value
        warnings += res.notes
    except llm.LLMError as e:
        draft = SearchPlanDraft(title_variants=[a.role], exclude_keywords=[], max_days_old=30,
                                rationale="Fallback plan: search the role title as given.")
        warnings.append(f"Search planning fell back to the plain role title (LLM error: {str(e)[:120]}).")
    assumptions = list(a.assumptions)
    if not a.is_clear:
        assumptions.insert(0, "The request was still ambiguous after "
                              f"{state.get('clarify_rounds', 0)} clarification round(s); proceeded on these assumptions.")
    if a.country_code not in ADZUNA_COUNTRIES:
        warnings.append(f"Country '{a.country_code}' is not covered by the jobs API; defaulted to US.")
    return {"plan": _build_plan(draft, a, ctx), "assumptions": assumptions, "warnings": warnings}


def route_after_plan(state: ScoutState, runtime: Runtime[RunContext]) -> str:
    return "review_plan" if _ctx(runtime).review_plan else "fetch_agent"


def _parse_plan_decision(decision) -> tuple[str, dict, str | None]:
    if decision is None or decision is True:
        return "approve", {}, None
    if isinstance(decision, str):
        d = decision.strip()
        if d.lower() in {"", "y", "yes", "ok", "approve", "approved", "go", "lgtm"}:
            return "approve", {}, None
        return "edit", {}, d
    if isinstance(decision, dict):
        action = str(decision.get("action", "edit")).lower()
        if action in {"approve", "approved", "yes"}:
            return "approve", {}, None
        return "edit", dict(decision.get("plan") or decision.get("edits") or {}), decision.get("feedback")
    return "approve", {}, None


def review_plan(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """HUMAN-IN-THE-LOOP pause #2 (optional): approve or edit the plan before fetching."""
    plan = state["plan"]
    decision = interrupt({"type": "plan_review", "plan": plan.model_dump(), "summary": plan.summary()})
    action, edits, feedback = _parse_plan_decision(decision)
    if action == "approve" and not edits and not feedback:
        return {"plan_review": "approved as proposed"}

    update: dict = {}
    warnings: list[str] = []
    if feedback:
        try:
            res = llm.invoke_structured(
                SearchPlanDraft,
                prompts.plan_messages(state["assessment"], state["request"], feedback=feedback, current=plan),
                label="review_plan",
            )
            d = res.value
            update.update(title_variants=_clean_list(d.title_variants, 5) or plan.title_variants,
                          exclude_keywords=d.exclude_keywords, max_days_old=d.max_days_old)
        except llm.LLMError:
            warnings.append("Could not apply the free-text plan feedback (LLM error); kept the plan.")
    for key in ("title_variants", "exclude_keywords"):
        if key in edits:
            v = edits[key]
            update[key] = _clean_list(v.split(",") if isinstance(v, str) else list(v), 5)
    for key in ("location", "country"):
        if key in edits and isinstance(edits[key], str):
            update[key] = edits[key].strip().lower() if key == "country" else edits[key].strip()
    for key in ("max_days_old", "target_postings"):
        if key in edits:
            try:
                update[key] = int(edits[key])
            except (TypeError, ValueError):
                warnings.append(f"Ignored invalid plan edit {key}={edits[key]!r}.")
    if "country" in update and update["country"] not in ADZUNA_COUNTRIES:
        warnings.append(f"Ignored unsupported country '{update.pop('country')}'.")
    if "max_days_old" in update:
        update["max_days_old"] = max(1, min(update["max_days_old"], 90))
    if "target_postings" in update:
        update["target_postings"] = max(10, min(update["target_postings"], 600))
    new_plan = plan.model_copy(update=update)
    new_plan.exclude_keywords = _safe_excludes(new_plan.exclude_keywords, new_plan.title_variants)
    desc = f"edited by user ({feedback or ', '.join(sorted(update)) or 'no effective change'}) -> {new_plan.summary()}"
    return {"plan": new_plan, "plan_review": desc, "warnings": warnings,
            "assumptions": [f"Search plan {desc}"]}


def _planned_tool_calls(plan: SearchPlan) -> list[dict]:
    """Deterministic fallback: one search per title variant, target split across them."""
    n = len(plan.title_variants)
    first = math.ceil(plan.target_postings * (0.5 if n > 1 else 1.0))
    rest = math.ceil((plan.target_postings - first) / max(1, n - 1)) if n > 1 else 0
    calls = []
    for i, title in enumerate(plan.title_variants):
        calls.append({
            "name": adzuna.search_jobs.name,
            "args": {
                "query": title, "country": plan.country, "location": plan.location,
                "max_results": max(20, min(200, first if i == 0 else rest)),
                "max_days_old": plan.max_days_old, "exclude_keywords": plan.exclude_keywords,
            },
            "id": f"planned_{uuid.uuid4().hex[:12]}",
            "type": "tool_call",
        })
    return calls


def fetch_agent(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """The model decides which ``search_jobs`` calls to make (tool calling).

    Loops with ``run_tools`` until the model stops calling tools, the per-attempt
    turn limit or the run's API budget is hit, or a fatal API error occurs.
    """
    ctx = _ctx(runtime)
    plan = state["plan"]
    msgs = state.get("fetch_messages", [])
    attempt = state.get("fetch_attempts", 0) + 1
    turns = sum(isinstance(m, AIMessage) for m in msgs)
    synthetic = any(isinstance(m, AIMessage) and m.additional_kwargs.get("scout_planned") for m in msgs)
    if (state.get("fatal_error") or synthetic or turns >= ctx.max_fetch_turns
            or state.get("api_calls", 0) >= ctx.max_api_calls):
        return {}  # router -> collect_postings

    history = [
        f"attempt {e.attempt}: '{e.query}' in '{e.location or 'whole country'}' -> {e.returned} postings"
        + (f" (error: {e.error})" if e.error else "")
        for e in state.get("fetch_log", [])
    ]
    prompt = [SystemMessage(prompts.FETCH_SYSTEM), prompts.fetch_task(plan, attempt, history), *msgs]
    warnings: list[str] = []
    ai: AIMessage | None = None
    try:
        ai = llm.get_tool_model([adzuna.search_jobs]).invoke(prompt)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Tool-calling model failed ({type(e).__name__}); ran the planned searches directly.")
    if turns == 0 and (ai is None or not getattr(ai, "tool_calls", None)):
        if ai is not None:
            warnings.append("The model issued no tool calls; ran the planned searches directly.")
        ai = AIMessage(content="", tool_calls=_planned_tool_calls(plan),
                       additional_kwargs={"scout_planned": True})
    elif ai is None:
        ai = AIMessage(content="Stopping: model unavailable.")
    return {"fetch_messages": [ai], "warnings": warnings}


def route_after_fetch_agent(state: ScoutState) -> str:
    msgs = state.get("fetch_messages", [])
    last = msgs[-1] if msgs else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "run_tools"
    return "collect_postings"


def run_tools(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Execute the model's tool calls; route postings (artifacts) into state."""
    ctx = _ctx(runtime)
    last: AIMessage = state["fetch_messages"][-1]
    attempt = state.get("fetch_attempts", 0) + 1
    used = state.get("api_calls", 0)
    fatal = state.get("fatal_error")
    market_total = state.get("market_total")
    have_total = any(e.attempt == attempt and e.total_available is not None for e in state.get("fetch_log", []))
    tool_msgs, postings, entries = [], [], []

    for tc in last.tool_calls:
        if tc["name"] != adzuna.search_jobs.name:
            tool_msgs.append(ToolMessage(f"ERROR: unknown tool {tc['name']}", tool_call_id=tc["id"], status="error"))
            continue
        remaining = ctx.max_api_calls - used
        if fatal or remaining <= 0:
            why = f"fetching stopped after a fatal error ({fatal})" if fatal else "the API call budget is used up"
            tool_msgs.append(ToolMessage(f"Skipped: {why}.", tool_call_id=tc["id"], status="error"))
            continue
        args = dict(tc.get("args") or {})
        try:
            args["max_results"] = max(1, min(int(args.get("max_results") or 50), remaining * adzuna.PAGE_SIZE))
        except (TypeError, ValueError):
            args["max_results"] = 50
        try:
            msg = adzuna.search_jobs.invoke({**tc, "args": args, "type": "tool_call"})
        except Exception as e:  # invalid arguments from the model
            tool_msgs.append(ToolMessage(f"ERROR: invalid arguments: {str(e)[:200]}",
                                         tool_call_id=tc["id"], status="error"))
            continue
        art = msg.artifact or {}
        used += int(art.get("api_calls", 0))
        got = [Posting(**p) for p in art.get("postings", [])]
        postings.extend(got)
        if art.get("total_available") is not None and not have_total:
            market_total, have_total = art["total_available"], True
        if art.get("fatal"):
            fatal = art.get("error")
        entries.append(FetchLogEntry(
            attempt=attempt, query=str(art.get("query", args.get("query", ""))),
            location=str(art.get("location", args.get("location", ""))),
            country=str(art.get("country", args.get("country", ""))), returned=len(got),
            total_available=art.get("total_available"), api_calls=int(art.get("api_calls", 0)),
            error=art.get("error"),
        ))
        tool_msgs.append(msg)
    return {"fetch_messages": tool_msgs, "raw_postings": postings, "fetch_log": entries,
            "api_calls": used, "market_total": market_total, "fatal_error": fatal}


def _screen_relevance(role: str, plan: SearchPlan, postings: list[Posting]) -> tuple[dict[str, bool], list[str]]:
    verdicts: dict[str, bool] = {}
    warnings: list[str] = []
    for start in range(0, len(postings), SCREEN_CHUNK):
        chunk = postings[start:start + SCREEN_CHUNK]
        refs = {f"P{i + 1}": p for i, p in enumerate(chunk)}
        try:
            res = llm.invoke_structured(RelevanceScreen, prompts.screen_messages(role, refs), label="screen")
            bad = {r.strip().upper().strip("[]") for r in res.value.irrelevant_refs}
            for r, p in refs.items():
                verdicts[p.id] = r not in bad
        except llm.LLMError:
            warnings.append("Relevance screen fell back to keyword matching (LLM error).")
            for p in chunk:
                verdicts[p.id] = analysis.keyword_relevant(p, plan.title_variants, plan.exclude_keywords)
    return verdicts, warnings


def collect_postings(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """De-duplicate everything fetched so far and screen new postings for relevance."""
    plan = state["plan"]
    unique, _ = analysis.dedupe_postings(state.get("raw_postings", []))
    relevance = dict(state.get("relevance", {}))
    pending = [p for p in unique if p.id not in relevance]
    warnings: list[str] = []
    if pending:
        verdicts, warnings = _screen_relevance(state["assessment"].role, plan, pending)
        relevance.update(verdicts)
    relevant = [p for p in unique if relevance.get(p.id, True)]
    return {"postings": relevant, "postings_unique": len(unique), "relevance": relevance,
            "fetch_attempts": state.get("fetch_attempts", 0) + 1, "warnings": warnings}


def route_after_collect(state: ScoutState, runtime: Runtime[RunContext]):
    """Decision 2, enough postings? -> analyse in parallel batches (Send);
    too few -> broaden and fetch again (max ``max_fetch_retries`` times)."""
    ctx = _ctx(runtime)
    postings = state.get("postings", [])
    retries_used = state.get("fetch_attempts", 1) - 1
    can_retry = (retries_used < ctx.max_fetch_retries and not state.get("fatal_error")
                 and state.get("api_calls", 0) < ctx.max_api_calls)
    if len(postings) < ctx.min_postings and can_retry:
        return "broaden_search"
    if not postings:
        return "write_brief"
    role = state["assessment"].role
    size = max(1, ctx.batch_size)
    return [
        Send("analyse_batch", BatchTask(batch_id=i, role=role, postings=postings[s:s + size]))
        for i, s in enumerate(range(0, len(postings), size))
    ]


def _ladder_broaden(plan: SearchPlan, retry: int) -> tuple[SearchPlan, str]:
    """Deterministic broadening used if the LLM fails or proposes no real change."""
    if retry <= 1 and plan.location:
        parts = [p.strip() for p in plan.location.split(",") if p.strip()]
        loc = parts[-1] if len(parts) > 1 else ""
        days = min(plan.max_days_old * 2, 90)
        return (plan.model_copy(update={"location": loc, "max_days_old": days}),
                f"widened location '{plan.location}' -> '{loc or 'whole country'}' and window to {days} days")
    days = 90
    return (plan.model_copy(update={"location": "", "max_days_old": days, "exclude_keywords": []}),
            f"searched the whole country, last {days} days, without exclusions")


def broaden_search(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Widen the plan (location -> window -> titles) and reset the fetch conversation."""
    ctx = _ctx(runtime)
    plan = state["plan"]
    n = len(state.get("postings", []))
    retry = state.get("fetch_attempts", 1)  # this will be retry number `retry`
    lines = [f"attempt {e.attempt}: '{e.query}' in '{e.location or 'whole country'}' -> {e.returned}"
             + (f" (error: {e.error})" if e.error else "") for e in state.get("fetch_log", [])]
    warnings: list[str] = []
    try:
        res = llm.invoke_structured(BroadenedPlan, prompts.broaden_messages(plan, n, ctx.min_postings, lines),
                                    label="broaden_search")
        bp = res.value
        titles = _clean_list(bp.title_variants, 5) or plan.title_variants
        new = plan.model_copy(update={
            "title_variants": titles,
            "location": (bp.location or "").strip(),
            "max_days_old": max(plan.max_days_old, min(int(bp.max_days_old or plan.max_days_old), 90)),
            "exclude_keywords": _safe_excludes(bp.exclude_keywords, titles),
        })
        summary = bp.change_summary
    except llm.LLMError:
        new, summary = _ladder_broaden(plan, retry)
        warnings.append("Broadening fell back to the rule-based ladder (LLM error).")
    unchanged = (new.location == plan.location and new.max_days_old == plan.max_days_old
                 and set(map(str.lower, new.title_variants)) <= set(map(str.lower, plan.title_variants))
                 and len(new.exclude_keywords) >= len(plan.exclude_keywords))
    if unchanged:
        new, summary = _ladder_broaden(plan, retry)
    return {
        "plan": new,
        "broadening": [f"Retry {retry}: {summary} (had {n} relevant postings; need {ctx.min_postings})"],
        "fetch_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],  # fresh tool conversation
        "warnings": warnings,
    }


# =========================================================================== #
# Step 4: analyse (one branch per batch, in parallel) -> merge
# =========================================================================== #
def analyse_batch(task: BatchTask) -> dict:
    """Extract skills/seniority/work mode/stated pay for one batch of postings."""
    refs = {f"P{i + 1}": p for i, p in enumerate(task["postings"])}
    extractions: dict = {}
    notes: list[str] = []
    error: str | None = None
    todo = dict(refs)
    for _pass in range(2):  # second pass only for postings the model skipped
        if not todo:
            break
        try:
            res = llm.invoke_structured(BatchExtraction, prompts.extract_messages(task["role"], todo),
                                        label=f"analyse_batch[{task['batch_id']}]")
        except llm.LLMError as e:
            error = str(e)[:300]
            break
        notes += res.notes
        for ex in res.value.postings:
            ref = (ex.ref or "").strip().strip("[]").upper()
            if ref in todo and todo[ref].id not in extractions:
                extractions[todo[ref].id] = ex
        todo = {r: p for r, p in todo.items() if p.id not in extractions}
    return {"batch_results": [BatchResult(
        batch_id=task["batch_id"], extractions=extractions,
        missing_ids=[p.id for p in refs.values() if p.id not in extractions], error=error, notes=notes,
    )]}


def _report_settings(state: ScoutState) -> tuple[str, str, list[str]]:
    """Reporting currency/period: explicit request > stated in answers > saved preference > local."""
    req, a, prefs = state["request"], state.get("assessment"), state.get("preferences", {})
    local = ADZUNA_COUNTRIES.get(state["plan"].country, "USD")
    notes: list[str] = []
    cur = (req.currency or (a.currency if a else None) or "").upper()
    if not cur and prefs.get("currency"):
        cur = prefs["currency"].upper()
        notes.append(f"Reporting currency {cur} comes from your saved preferences (long-term memory).")
    cur = cur or local
    if cur not in FX_PER_USD:
        notes.append(f"Currency '{cur}' is not supported; pay shown in {local}.")
        cur = local
    period = req.pay_period or (a.pay_period if a else None)
    if not period and prefs.get("pay_period"):
        period = prefs["pay_period"]
        notes.append(f"Pay period '{period}' comes from your saved preferences.")
    return cur, period or "year", notes


def merge_analysis(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Merge parallel batch results and compute all statistics deterministically."""
    extractions: dict = {}
    warnings: list[str] = []
    for br in sorted(state.get("batch_results", []), key=lambda b: b.batch_id):
        extractions.update(br.extractions)
        warnings += br.notes
        if br.error:
            warnings.append(f"Analysis batch {br.batch_id} failed; {len(br.missing_ids)} postings have no "
                            f"skill data ({br.error[:100]}).")
        elif br.missing_ids:
            warnings.append(f"Analysis batch {br.batch_id}: {len(br.missing_ids)} postings were skipped by the model.")
    cur, period, notes = _report_settings(state)
    stats, stat_notes = analysis.compute_stats(
        state["postings"], extractions, country=state["plan"].country, report_currency=cur,
        report_period=period, market_total=state.get("market_total"),
    )
    return {"stats": stats, "facts": analysis.build_facts(stats), "assumptions": notes + stat_notes,
            "warnings": warnings}


# =========================================================================== #
# Step 5: brief
# =========================================================================== #
def _shortfall(state: ScoutState, ctx: RunContext) -> str | None:
    n = len(state.get("postings", []))
    if state.get("fatal_error"):
        return f"Fetching stopped early: {state['fatal_error']}"
    if n >= ctx.min_postings:
        return None
    retries = max(0, state.get("fetch_attempts", 1) - 1)
    budget = " (API call budget reached)" if state.get("api_calls", 0) >= ctx.max_api_calls else ""
    return (f"Only {n} relevant postings found (target >= {ctx.min_postings}) after "
            f"{retries} broadened search(es){budget}; continuing with what we have, so findings are directional.")


def _fallback_draft(stats, facts, role: str) -> BriefDraft:
    """Deterministic brief text used only if the LLM cannot write the brief."""
    insights = [InsightDraft(dimension=f.dimension, finding=f.statement, fact_ids=[f.id],
                             confidence=f.max_confidence)
                for f in facts if f.id in {"D1", "D2", "D3", "C1", "C2", "S1", "S2", "S3"}]
    n = stats.demand.relevant_postings
    c = stats.compensation
    pay = (f" Median disclosed pay is {c.currency} {c.median:,.0f} per {c.period}." if c.median else "")
    skills = [s.skill for s in stats.skills.top_skills[:5]]
    rating = "Competitive" if n >= 40 else "Favourable"
    return BriefDraft(
        summary=f"{n} relevant postings were found for {role}.{pay} "
                f"Most requested skills: {', '.join(skills) or 'n/a'}.",
        insights=insights or [InsightDraft(dimension="demand", finding=facts[0].statement,
                                           fact_ids=[facts[0].id], confidence="Low")],
        recommended_title=stats.top_titles[0].title if stats.top_titles else role,
        title_rationale="Most common title among the postings.",
        lead_skills=skills,
        outlook=rating,
        outlook_reason=f"Rule-based fallback from posting volume ({n} postings); LLM was unavailable.",
    )


def _assemble_brief(draft: BriefDraft, state: ScoutState, ctx: RunContext, role: str, location: str,
                    extra_warnings: list[str]) -> MarketBrief:
    """Combine LLM words with computed numbers; enforce evidence-based confidence."""
    stats, facts = state["stats"], state["facts"]
    fmap = {f.id: f for f in facts}
    warnings = list(extra_warnings)
    insights: list[Insight] = []
    for d in draft.insights:
        valid = [fid.strip().upper() for fid in d.fact_ids if fid.strip().upper() in fmap]
        if not valid:
            warnings.append(f"Dropped an insight that cited no valid evidence: '{d.finding[:80]}'")
            continue
        cap = analysis.min_confidence(*(fmap[f].max_confidence for f in valid))
        insights.append(Insight(
            dimension=d.dimension, finding=d.finding,
            confidence=analysis.min_confidence(d.confidence, cap),
            supporting_postings=min(fmap[f].sample_size for f in valid), evidence=valid,
        ))
    if not insights:
        insights = [Insight(dimension=f.dimension, finding=f.statement, confidence=f.max_confidence,
                            supporting_postings=f.sample_size, evidence=[f.id]) for f in facts[:5]]

    # lead skills must be skills we actually counted
    counted = {analysis.canonical_skill(s.skill)[0]: s.skill for s in stats.skills.top_skills}
    lead = []
    for s in draft.lead_skills:
        key = analysis.canonical_skill(s)[0]
        if key in counted and counted[key] not in lead:
            lead.append(counted[key])
    for s in stats.skills.top_skills:
        if len(lead) >= 3:
            break
        if s.skill not in lead:
            lead.append(s.skill)

    c = stats.compensation
    if c.median is not None and c.disclosed_count >= MIN_SALARIES_FOR_BAND:
        conf = fmap["C2"].max_confidence if "C2" in fmap else "Low"
        band = SalaryBand(currency=c.currency, period=c.period, low=c.p25, high=c.p75, median=c.median,
                          sample_size=c.disclosed_count,
                          basis=f"middle 50% of {c.disclosed_count} disclosed salaries; {conf} confidence")
    else:
        est = (f" Adzuna's model estimate for similar postings: median {c.currency} {c.predicted_median:,.0f} "
               f"per {c.period} (not employer-stated)." if c.predicted_median else "")
        band = SalaryBand(currency=c.currency, period=c.period, sample_size=c.disclosed_count,
                          basis=f"Only {c.disclosed_count} posting(s) disclosed pay.{est}")

    clar = state.get("clarifications", [])
    a = state.get("assessment")
    notes = RunNotes(
        clarifications=clar,
        proceeded_with_open_ambiguity=bool(a and not a.is_clear),
        final_search_plan=state.get("plan"),
        plan_reviewed_by_user=state.get("plan_review"),
        fetch_attempts=state.get("fetch_attempts", 0),
        broadening_steps=state.get("broadening", []),
        api_calls=state.get("api_calls", 0),
        postings_fetched=len(state.get("raw_postings", [])),
        postings_unique=state.get("postings_unique", 0),
        postings_relevant=len(state.get("postings", [])),
        postings_analysed=stats.demand.relevant_postings,
        shortfall=_shortfall(state, ctx),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        warnings=list(dict.fromkeys(state.get("warnings", []) + warnings)),
        confidence_rules=analysis.confidence_rules_text(),
        data_source=f"Adzuna API (live job ads, {COUNTRY_NAMES.get(state['plan'].country, state['plan'].country)})",
        model=llm.model_label(),
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    recent = sorted(state.get("postings", []), key=lambda p: p.created or "", reverse=True)[:8]
    return MarketBrief(
        role=role, location=location, summary=draft.summary, insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_title, job_title_rationale=draft.title_rationale,
                                        salary_band=band, lead_skills=lead[:6]),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        market_stats=stats, market_facts=facts,
        sample_postings=[{"title": p.title, "company": p.company, "location": p.location,
                          "created": p.created, "url": p.url} for p in recent],
        run_notes=notes,
    )


def _no_data_brief(state: ScoutState, ctx: RunContext, role: str, location: str) -> MarketBrief:
    fatal = state.get("fatal_error")
    reason = (f"No data could be fetched ({fatal}), so the market cannot be assessed yet."
              if fatal else
              f"No relevant postings were found after {max(0, state.get('fetch_attempts', 1) - 1)} broadened "
              "searches. This points to a very niche profile or a location the jobs data barely covers.")
    plan = state.get("plan")
    notes = RunNotes(
        clarifications=state.get("clarifications", []),
        proceeded_with_open_ambiguity=bool(state.get("assessment") and not state["assessment"].is_clear),
        final_search_plan=plan, plan_reviewed_by_user=state.get("plan_review"),
        fetch_attempts=state.get("fetch_attempts", 0), broadening_steps=state.get("broadening", []),
        api_calls=state.get("api_calls", 0), postings_fetched=len(state.get("raw_postings", [])),
        postings_unique=state.get("postings_unique", 0), shortfall=_shortfall(state, ctx),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        warnings=list(dict.fromkeys(state.get("warnings", []))),
        confidence_rules=analysis.confidence_rules_text(), data_source="Adzuna API (live job ads)",
        model=llm.model_label(), generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    cur = ADZUNA_COUNTRIES.get(plan.country if plan else "us", "USD")
    return MarketBrief(
        role=role, location=location, summary=reason, insights=[],
        recommendations=Recommendations(
            job_title=role, job_title_rationale="No postings to compare titles against.",
            salary_band=SalaryBand(currency=cur, period="year", basis="No postings with pay data."),
            lead_skills=[]),
        hiring_outlook=HiringOutlook(
            rating="Hard to fill",
            reason=("Unknown: data unavailable; rerun once the jobs API is reachable." if fatal else
                    "Almost no comparable live postings; treat as a scarce/niche profile and verify manually.")),
        run_notes=notes,
    )


def write_brief(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Produce the structured brief (Pydantic) and its Markdown rendering."""
    ctx = _ctx(runtime)
    a, req = state.get("assessment"), state["request"]
    role = a.role if a and a.role else req.role
    location = a.location if a and a.location else req.location
    warnings: list[str] = []
    stats, facts = state.get("stats"), state.get("facts") or []
    if not state.get("postings") or stats is None or not facts:
        brief = _no_data_brief(state, ctx, role, location)
    else:
        context_notes = [x for x in [_shortfall(state, ctx)] if x] + state.get("broadening", [])
        try:
            res = llm.invoke_structured(BriefDraft, prompts.brief_messages(role, location, facts, context_notes),
                                        label="write_brief")
            draft = res.value
            warnings += res.notes
        except llm.LLMError as e:
            draft = _fallback_draft(stats, facts, role)
            warnings.append(f"Brief text was generated by rules (LLM error: {str(e)[:120]}).")
        brief = _assemble_brief(draft, state, ctx, role, location, warnings)
    return {"brief": brief, "brief_markdown": render_markdown(brief), "warnings": warnings}


# =========================================================================== #
# Long-term memory
# =========================================================================== #
def save_memory(state: ScoutState, runtime: Runtime[RunContext]) -> dict:
    """Persist explicit user preferences (currency, pay period) across runs."""
    ctx = _ctx(runtime)
    req, a = state["request"], state.get("assessment")
    prefs = memory.updated_preferences(
        state.get("preferences", {}),
        currency=req.currency or (a.currency if a else None),
        pay_period=req.pay_period or (a.pay_period if a else None),
        role=(a.role if a else req.role) or "", location=(a.location if a else req.location) or "",
    )
    memory.save_preferences(_store(runtime), ctx.user_id, prefs)
    return {"preferences": prefs}
