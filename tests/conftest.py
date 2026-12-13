"""Offline test doubles: a scripted LLM and a fake Adzuna client.

They let the whole graph run deterministically without API keys, so routing,
pauses, retries, batching and failure handling can be tested.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

import scout.llm as llm
from scout.schemas import (
    BatchExtraction,
    BriefDraft,
    BroadenedPlan,
    InsightDraft,
    PostingExtraction,
    RelevanceScreen,
    RequestAssessment,
    SearchPlanDraft,
)
from scout.tools import adzuna


# --------------------------------------------------------------------------- #
# Fake Adzuna
# --------------------------------------------------------------------------- #
class FakeAdzuna:
    """Generates deterministic postings; `per_query` caps results per query."""

    def __init__(self, per_query: int = 60, total: int = 900, fail_with: Exception | None = None):
        self.per_query = per_query
        self.total = total
        self.fail_with = fail_with
        self.calls: list[dict] = []

    def search_page(self, *, country, what, where="", page=1, results_per_page=50, max_days_old=30,
                    what_exclude=None, title_only=True, sort_by="relevance"):
        self.calls.append(dict(country=country, what=what, where=where, page=page, n=results_per_page))
        if self.fail_with:
            raise self.fail_with
        start = (page - 1) * 50
        n = max(0, min(results_per_page, self.per_query - start))
        now = datetime.now(timezone.utc)
        results = []
        for i in range(start, start + n):
            salary = {}
            if i % 3 == 0:  # disclosed annual
                salary = {"salary_min": 60000 + 1000 * (i % 20), "salary_max": 80000 + 1000 * (i % 20),
                          "salary_is_predicted": "0"}
            elif i % 3 == 1:  # Adzuna estimate
                salary = {"salary_min": 70000, "salary_max": 70000, "salary_is_predicted": "1"}
            title = what if i % 10 else f"Sales {what.split()[-1]}"  # 10% off-target titles
            results.append({
                "id": f"{what}-{where}-{i}".replace(" ", "_"),
                "title": title,
                # every 10th posting re-posts the previous one (same title/company/city, new id)
                "company": {"display_name": f"Company {i - 1 if i % 10 == 5 else i}"},
                "location": {"display_name": f"{where or 'Anywhere'}, Somewhere"},
                "description": f"We need {what} with SQL, Python and Postgres. Excel a plus. Posting {i}.",
                "created": (now - timedelta(days=i % 25)).isoformat().replace("+00:00", "Z"),
                "redirect_url": f"https://example.org/job/{i}",
                **salary,
            })
        return {"count": self.total, "results": results}


@pytest.fixture
def fake_adzuna():
    def _make(**kw) -> FakeAdzuna:
        client = FakeAdzuna(**kw)
        adzuna.set_client(client)
        return client

    yield _make
    adzuna.set_client(None)


# --------------------------------------------------------------------------- #
# Scripted LLM
# --------------------------------------------------------------------------- #
class ScriptedLLM:
    """Stands in for llm.invoke_structured / llm.get_tool_model."""

    def __init__(self, ambiguous: bool = False, fail: set[type] | None = None):
        self.ambiguous = ambiguous
        self.fail = fail or set()
        self.calls: list[str] = []

    # structured output ----------------------------------------------------
    def invoke_structured(self, schema, messages, **kw):
        self.calls.append(schema.__name__)
        if schema in self.fail:
            raise llm.LLMError(f"scripted failure for {schema.__name__}")
        text = "\n".join(str(m.content) for m in messages)
        return llm.LLMResult(self._answer(schema, text), "fake-model")

    def _answer(self, schema, text):
        if schema is RequestAssessment:
            answered = "[round " in text
            if self.ambiguous and not answered:
                return RequestAssessment(
                    role="Software Engineer", role_is_ambiguous=True, location="Texas, US",
                    location_is_ambiguous=True, country_code="us", search_location="Texas", is_clear=False,
                    ambiguities=["engineer type", "statewide vs city"],
                    questions=["Which kind of engineer: software, civil or mechanical?",
                               "All of Texas, or one metro such as Austin, Dallas or Houston?"],
                    assumptions=["Engineer = Software Engineer"])
            loc = "Austin, Texas" if answered else "Bangalore"
            return RequestAssessment(
                role="Software Engineer" if answered else "Data Analyst", role_is_ambiguous=False,
                location=loc, location_is_ambiguous=False, country_code="us" if answered else "in",
                search_location=loc, is_clear=True, ambiguities=[], questions=[],
                assumptions=["City-level search"])
        if schema is SearchPlanDraft:
            role = "Software Engineer" if "Role: Software" in text else "Data Analyst"
            return SearchPlanDraft(title_variants=[role, f"{role} II"], exclude_keywords=["sales"],
                                   max_days_old=30, rationale="Common titles.")
        if schema is BroadenedPlan:
            return BroadenedPlan(title_variants=["Data Analyst", "Analyst"], location="",
                                 max_days_old=60, exclude_keywords=[], change_summary="Searched nationwide.")
        if schema is RelevanceScreen:
            bad = re.findall(r"(P\d+): Sales ", text)
            return RelevanceScreen(irrelevant_refs=bad)
        if schema is BatchExtraction:
            refs = re.findall(r"\[(P\d+)\] title", text)
            return BatchExtraction(postings=[
                PostingExtraction(ref=r, skills=["SQL", "Python", "Postgres" if i % 2 else "PostgreSQL", "Excel"],
                                  seniority="mid", work_mode="hybrid" if i % 4 == 0 else "unspecified")
                for i, r in enumerate(refs)])
        if schema is BriefDraft:
            ids = re.findall(r"^(\w\d+) \[", text, re.M)
            return BriefDraft(
                summary="Demand is healthy.",
                insights=[
                    InsightDraft(dimension="demand", finding="Many postings.", fact_ids=["D1"], confidence="High"),
                    InsightDraft(dimension="compensation", finding="Pay data.", fact_ids=["C2"], confidence="High"),
                    InsightDraft(dimension="skills", finding="SQL leads.", fact_ids=["S1"], confidence="High"),
                    InsightDraft(dimension="other", finding="Unsupported claim.", fact_ids=["Z9"], confidence="High"),
                ] if ids else [],
                recommended_title="Data Analyst", title_rationale="Most common.",
                lead_skills=["sql", "Postgres", "Underwater Basket Weaving"],
                outlook="Competitive", outlook_reason="Many employers.")
        raise AssertionError(f"unexpected schema {schema}")

    # tool calling -----------------------------------------------------------
    def get_tool_model(self, tools):
        outer = self

        class _Model:
            def invoke(self, messages):
                outer.calls.append("tool_model")
                if any(isinstance(m, AIMessage) for m in messages):
                    return AIMessage(content="Done fetching.")
                plan_text = str(messages[1].content)
                titles = re.search(r"title variants: \[(.*?)\]", plan_text).group(1)
                loc = re.search(r"location: '(.*?)'", plan_text).group(1)
                country = re.search(r"country: (\w+)", plan_text).group(1)
                target = int(re.search(r"target postings \(total\): (\d+)", plan_text).group(1))
                calls = []
                variants = re.findall(r"'([^']+)'", titles)
                for i, t in enumerate(variants):
                    calls.append({"name": "search_jobs", "id": f"call_{i}", "type": "tool_call",
                                  "args": {"query": t, "country": country, "location": loc,
                                           "max_results": min(200, target // len(variants))}})
                return AIMessage(content="", tool_calls=calls)

        return _Model()


@pytest.fixture
def scripted_llm(monkeypatch):
    def _make(**kw) -> ScriptedLLM:
        fake = ScriptedLLM(**kw)
        monkeypatch.setattr(llm, "invoke_structured", fake.invoke_structured)
        monkeypatch.setattr(llm, "get_tool_model", fake.get_tool_model)
        monkeypatch.setattr(llm, "model_label", lambda: "fake:model")
        return fake

    return _make
