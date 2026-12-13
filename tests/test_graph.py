"""End-to-end graph behaviour with the scripted LLM and fake Adzuna."""

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.config import RunContext
from scout.graph import build_graph, make_checkpointer
from scout.schemas import HiringRequest
from scout.tools.adzuna import AdzunaError


def _graph(store=None):
    return build_graph(checkpointer=make_checkpointer(), store=store or InMemoryStore())


def _cfg(tid="t"):
    return {"configurable": {"thread_id": tid}}


def test_clear_request_goes_straight_through(scripted_llm, fake_adzuna):
    scripted_llm()
    fake_adzuna(per_query=60)
    g = _graph()
    out = g.invoke({"request_text": "Data Analyst, Bangalore"}, _cfg(), context=RunContext())
    assert "__interrupt__" not in out
    brief = out["brief"]
    assert brief.run_notes.clarifications == []
    assert out["fetch_attempts"] == 1                      # no broadening needed
    # 10% "Sales ..." titles screened out as irrelevant
    assert all(not p.title.startswith("Sales") for p in out["postings"])
    # insight citing an unknown fact is dropped; others keep evidence + capped confidence
    assert [i.evidence for i in brief.insights] == [["D1"], ["C2"], ["S1"]]
    assert "Dropped an insight" in " ".join(brief.run_notes.warnings)
    # skills: Postgres/PostgreSQL merged; lead skills only from counted skills
    names = [s.skill for s in brief.market_stats.skills.top_skills]
    assert "PostgreSQL" in names and "Postgres" not in names
    assert brief.recommendations.lead_skills[:2] == ["SQL", "PostgreSQL"]
    assert "Underwater Basket Weaving" not in brief.recommendations.lead_skills
    # Adzuna-predicted salaries are excluded from disclosed pay
    comp = brief.market_stats.compensation
    assert comp.predicted_count > 0 and comp.disclosed_count < comp.postings_considered
    assert comp.currency == "INR"
    assert out["brief_markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_and_resumes_on_same_thread(scripted_llm, fake_adzuna):
    scripted_llm(ambiguous=True)
    fake_adzuna(per_query=60)
    g = _graph()
    cfg = _cfg("amb")
    first = g.invoke({"request_text": "Engineer, Texas"}, cfg, context=RunContext())
    intr = first["__interrupt__"][0].value
    assert intr["type"] == "clarification" and 1 <= len(intr["questions"]) <= 3
    assert g.get_state(cfg).next == ("clarify",)          # paused at the clarify node
    assert "brief" not in first

    out = g.invoke(Command(resume=["Software", "Austin"]), cfg, context=RunContext())
    assert "__interrupt__" not in out
    rounds = out["brief"].run_notes.clarifications
    assert len(rounds) == 1 and rounds[0].answers == ["Software", "Austin"]
    assert out["assessment"].location == "Austin, Texas"
    assert out["plan"].location == "Austin, Texas"
    for i in range(1, len(rounds[0].questions) + 1):  # questions numbered within the round
        assert f"*Round 1, Q{i}:*" in out["brief_markdown"]


def test_vague_answers_are_bounded_then_proceed_on_assumptions(scripted_llm, fake_adzuna, monkeypatch):
    fake = scripted_llm(ambiguous=True)
    # the model never becomes satisfied, whatever the user says
    orig = fake._answer
    monkeypatch.setattr(fake, "_answer", lambda s, t: orig(s, t.replace("[round ", "[r ")))
    fake_adzuna(per_query=60)
    g = _graph()
    cfg = _cfg("vague")
    out = g.invoke({"request_text": "Engineer, Texas"}, cfg, context=RunContext(max_clarify_rounds=2))
    out = g.invoke(Command(resume="not sure"), cfg, context=RunContext(max_clarify_rounds=2))
    assert out["__interrupt__"][0].value["round"] == 2
    out = g.invoke(Command(resume=""), cfg, context=RunContext(max_clarify_rounds=2))
    assert "__interrupt__" not in out
    notes = out["brief"].run_notes
    assert notes.proceeded_with_open_ambiguity is True
    assert len(notes.clarifications) == 2
    assert any("still ambiguous" in a for a in notes.assumptions)


def test_too_few_postings_broadens_at_most_twice_then_continues(scripted_llm, fake_adzuna):
    scripted_llm()
    fake_adzuna(per_query=6)
    g = _graph()
    out = g.invoke({"request_text": "Data Analyst, Bangalore"}, _cfg(), context=RunContext(min_postings=25))
    assert out["fetch_attempts"] == 3                      # initial + 2 retries
    assert len(out["broadening"]) == 2
    notes = out["brief"].run_notes
    assert notes.shortfall and "directional" in notes.shortfall
    assert out["brief"].insights                           # still produced a brief
    # thin evidence -> no High confidence
    assert all(i.confidence != "High" for i in out["brief"].insights)


def test_more_than_200_postings_fan_out_in_parallel_batches(scripted_llm, fake_adzuna):
    fake = scripted_llm()
    fake_adzuna(per_query=200)
    g = _graph()
    ctx = RunContext(target_postings=400, batch_size=40, max_api_calls=20)
    out = g.invoke({"request_text": "Data Analyst, Bangalore"}, _cfg(), context=ctx)
    n = len(out["postings"])
    assert n > 200
    assert len(out["batch_results"]) == -(-n // 40)        # one Send branch per batch
    assert fake.calls.count("BatchExtraction") >= len(out["batch_results"])
    assert out["brief"].market_stats.skills.analysed_postings == n


def test_failed_batch_and_failed_brief_llm_degrade_gracefully(scripted_llm, fake_adzuna):
    from scout.schemas import BatchExtraction, BriefDraft

    scripted_llm(fail={BatchExtraction, BriefDraft})
    fake_adzuna(per_query=60)
    out = _graph().invoke({"request_text": "Data Analyst, Bangalore"}, _cfg(), context=RunContext())
    brief = out["brief"]
    warnings = " ".join(brief.run_notes.warnings)
    assert "batch" in warnings and "generated by rules" in warnings
    assert brief.market_stats.compensation.disclosed_count > 0   # pay still computed from API fields
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}


def test_fatal_api_error_produces_no_data_brief_without_retries(scripted_llm, fake_adzuna):
    scripted_llm()
    api = fake_adzuna(fail_with=AdzunaError("Adzuna rejected the credentials (HTTP 401).", fatal=True))
    out = _graph().invoke({"request_text": "Data Analyst, Bangalore"}, _cfg(), context=RunContext())
    assert out["fetch_attempts"] == 1                      # no pointless broadening
    assert len(api.calls) == 1                             # stopped after the fatal error
    assert "credentials" in out["brief"].summary
    assert out["brief"].insights == []


def test_plan_review_pause_accepts_edits(scripted_llm, fake_adzuna):
    scripted_llm()
    fake_adzuna(per_query=60)
    g = _graph()
    cfg = _cfg("plan")
    ctx = RunContext(review_plan=True)
    first = g.invoke({"request_text": "Data Analyst, Bangalore"}, cfg, context=ctx)
    assert first["__interrupt__"][0].value["type"] == "plan_review"
    out = g.invoke(Command(resume={"action": "edit", "plan": {"title_variants": "BI Analyst, Data Analyst",
                                                               "max_days_old": 14}}), cfg, context=ctx)
    assert out["plan"].title_variants == ["BI Analyst", "Data Analyst"]
    assert out["plan"].max_days_old == 14
    assert "edited by user" in out["brief"].run_notes.plan_reviewed_by_user


def test_currency_preference_remembered_across_runs(scripted_llm, fake_adzuna):
    scripted_llm()
    fake_adzuna(per_query=60)
    store = InMemoryStore()
    ctx = RunContext(user_id="alice")
    g1 = _graph(store)
    g1.invoke({"request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD")},
              _cfg("r1"), context=ctx)
    g2 = _graph(store)  # a new run (new graph, new thread), same user + store
    out = g2.invoke({"request_text": "Data Analyst, Bangalore"}, _cfg("r2"), context=ctx)
    comp = out["brief"].market_stats.compensation
    assert comp.currency == "USD" and comp.fx_converted
    assert any("saved preferences" in a for a in out["brief"].run_notes.assumptions)


def test_plan_excludes_never_drop_own_titles_or_seniority_words():
    from scout.nodes import _safe_excludes

    out = _safe_excludes(["Scientist", "Entry", "Senior", "Analyst", "Sr.", "data entry", "Sales"],
                         ["Data Analyst", "BI Analyst"])
    assert out == ["Scientist", "Sales"]
