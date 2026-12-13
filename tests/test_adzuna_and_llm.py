import httpx
import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import scout.llm as llm
from scout.config import AdzunaSettings
from scout.tools import adzuna
from scout.tools.adzuna import AdzunaClient, AdzunaError, normalize_result

SETTINGS = AdzunaSettings(app_id="id", app_key="key", timeout_s=5, max_retries=3)


def _client(handler):
    return AdzunaClient(SETTINGS, transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_retries_rate_limit_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "1"})
        assert request.url.params["title_only"] == "Data Analyst"
        assert request.url.path.endswith("/in/search/1")
        return httpx.Response(200, json={"count": 7, "results": []})

    body = _client(handler).search_page(country="in", what="Data Analyst", where="Bangalore")
    assert body["count"] == 7 and calls["n"] == 3


def test_auth_error_is_fatal_and_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(AdzunaError) as e:
        _client(handler).search_page(country="us", what="x")
    assert e.value.fatal and calls["n"] == 1


def test_timeouts_exhaust_retries():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(AdzunaError) as e:
        _client(handler).search_page(country="us", what="x")
    assert not e.value.fatal and "timeout" in str(e.value)


def test_unsupported_country_rejected_before_calling():
    with pytest.raises(AdzunaError) as e:
        _client(lambda r: httpx.Response(200, json={})).search_page(country="jp", what="x")
    assert e.value.fatal


def test_normalize_result_handles_messy_records():
    p = normalize_result({"id": 5, "title": "<strong>Data</strong> Analyst", "salary_min": "0",
                          "salary_max": None, "salary_is_predicted": "1", "description": "a&amp;b <br> c"})
    assert p.title == "Data Analyst" and p.salary_min is None and p.salary_is_predicted
    assert p.description == "a&b c" and p.company is None


def test_tool_returns_summary_to_model_and_postings_as_artifact():
    def handler(request):
        page = int(request.url.path.rsplit("/", 1)[-1])
        n = 50 if page == 1 else 10
        return httpx.Response(200, json={"count": 60, "results": [
            {"id": f"{page}-{i}", "title": "Data Analyst", "company": {"display_name": "Acme"}} for i in range(n)]})

    adzuna.set_client(_client(handler))
    try:
        msg = adzuna.search_jobs.invoke({"name": "search_jobs", "id": "c1", "type": "tool_call",
                                         "args": {"query": "Data Analyst", "country": "in", "max_results": 120}})
    finally:
        adzuna.set_client(None)
    assert "fetched 60 postings" in msg.content and "60 matching" in msg.content
    assert len(msg.artifact["postings"]) == 60 and msg.artifact["api_calls"] == 2
    assert "Acme" not in msg.content or len(msg.content) < 600  # model sees a summary, not the data


def test_tool_applies_exclusions_to_titles_not_full_text():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        titles = ["Data Analyst", "Data Engineer", "Data Analyst (works with engineering)", "Sr Data Analyst"]
        return httpx.Response(200, json={"count": 4, "results": [
            {"id": str(i), "title": t, "description": "Partner with engineers"} for i, t in enumerate(titles)]})

    adzuna.set_client(_client(handler))
    try:
        msg = adzuna.search_jobs.invoke({"name": "search_jobs", "id": "c1", "type": "tool_call",
                                         "args": {"query": "Data Analyst", "country": "in",
                                                  "exclude_keywords": ["Engineer"]}})
    finally:
        adzuna.set_client(None)
    # Adzuna's what_exclude matches the whole ad, so it must not be sent
    assert "what_exclude" not in seen[0]
    titles = [p["title"] for p in msg.artifact["postings"]]
    assert titles == ["Data Analyst", "Data Analyst (works with engineering)", "Sr Data Analyst"]
    assert "1 dropped" in msg.content


# --------------------------------------------------------------------------- #
# invoke_structured: self-repair and fallback model
# --------------------------------------------------------------------------- #
class Out(BaseModel):
    answer: int


class StubModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def with_structured_output(self, schema, **kw):
        stub = self

        class R:
            def invoke(self, msgs):
                stub.seen.append(msgs)
                o = stub.outputs.pop(0)
                if isinstance(o, Exception):
                    raise o
                return o

        return R()


def _patch_models(monkeypatch, *models):
    monkeypatch.setattr(llm, "_models", lambda: [(f"m{i}", m) for i, m in enumerate(models)])
    monkeypatch.setattr(llm, "settings", lambda: type("S", (), {"provider": "google_genai"})())


def test_structured_output_repairs_malformed_reply(monkeypatch):
    primary = StubModel([{"parsed": None, "parsing_error": ValueError("bad json")},
                         {"parsed": Out(answer=4), "parsing_error": None}])
    _patch_models(monkeypatch, primary)
    res = llm.invoke_structured(Out, [HumanMessage("2+2?")], label="t")
    assert res.value.answer == 4
    assert "did not match the required JSON schema" in primary.seen[1][-1].content
    assert any("repaired" in n for n in res.notes)


def test_structured_output_falls_back_to_second_model(monkeypatch):
    primary = StubModel([RuntimeError("503")])
    fallback = StubModel([{"parsed": {"answer": 7}, "parsing_error": None}])
    _patch_models(monkeypatch, primary, fallback)
    res = llm.invoke_structured(Out, [HumanMessage("?")], label="t")
    assert res.value.answer == 7 and res.model == "m1"
    assert any("fallback" in n for n in res.notes)


def test_structured_output_raises_after_all_models_fail(monkeypatch):
    bad = {"parsed": None, "parsing_error": ValueError("nope")}
    _patch_models(monkeypatch, StubModel([bad, bad]), StubModel([bad, bad]))
    with pytest.raises(llm.LLMError):
        llm.invoke_structured(Out, [HumanMessage("?")], label="t")
