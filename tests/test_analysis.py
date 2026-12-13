from datetime import datetime, timezone

from scout import analysis
from scout.nodes import normalize_answers
from scout.schemas import Posting, PostingExtraction


def P(i, **kw):
    base = dict(id=str(i), title="Data Analyst", company=f"Co {i}", location="Pune, Maharashtra")
    base.update(kw)
    return Posting(**base)


def test_dedupe_removes_same_id_and_syndicated_reposts():
    ps = [P(1), P(1), P(2, company="Acme Pvt Ltd"), P(3, company="ACME"), P(4, company=None), P(5, company=None)]
    unique, removed = analysis.dedupe_postings(ps)
    assert [p.id for p in unique] == ["1", "2", "4", "5"]  # Acme Pvt Ltd == ACME; unknown companies kept
    assert removed == 2


def test_skill_variants_merge_and_count_once_per_posting():
    exs = [
        PostingExtraction(ref="P1", skills=["Postgres", "PostgreSQL", "SQL", "power-bi"]),
        PostingExtraction(ref="P2", skills=["postgresql", "Power BI", "MS Excel"]),
        PostingExtraction(ref="P3", skills=["C++", "C#", "C"]),
    ]
    counts, with_skills = analysis.count_skills(exs)
    by = {c.skill: c.postings for c in counts}
    assert by["PostgreSQL"] == 2          # counted once in P1 despite two spellings
    assert by["Power BI"] == 2
    assert by["Excel"] == 1
    assert {"C++", "C#", "C"} <= set(by)  # not collapsed together
    assert with_skills == 3


def test_period_inference_and_annualisation():
    assert analysis.infer_period(45, "USD") == "hour"
    assert analysis.infer_period(6_000, "USD") == "month"
    assert analysis.infer_period(95_000, "USD") == "year"
    assert analysis.infer_period(60_000, "INR") == "month"
    assert analysis.infer_period(900_000, "INR") == "year"
    assert analysis.to_annual(50, "hour") == 104_000


def test_salary_stats_mixed_sources_exclude_predicted():
    postings = [
        P(1, salary_min=80_000, salary_max=100_000),                # annual, disclosed
        P(2, salary_min=40, salary_max=50),                         # hourly -> 93,600
        P(3, salary_min=70_000, salary_max=70_000, salary_is_predicted=True),  # estimate only
        P(4),                                                       # pay only in description
        P(5),                                                       # no pay at all
        P(6, salary_min=5, salary_max=5),                           # implausible -> dropped
    ]
    ex = {"4": PostingExtraction(ref="P4", skills=[], pay_min=7000, pay_max=7000, pay_period="month", pay_currency="USD")}
    s, notes = analysis.compute_salary_stats(postings, ex, local_currency="USD", report_currency="USD", report_period="year")
    assert s.disclosed_count == 3 and s.from_api_fields == 2 and s.from_description == 1
    assert s.predicted_count == 1 and s.predicted_median == 70_000
    assert s.dropped_outliers == 1
    assert s.median == 90_000
    assert round(s.disclosure_rate, 2) == 0.5
    assert any("annualised" in n for n in notes)


def test_salary_report_in_other_currency_and_period():
    postings = [P(1, salary_min=1_200_000, salary_max=1_200_000)]
    s, notes = analysis.compute_salary_stats(postings, {}, local_currency="INR", report_currency="USD", report_period="month")
    assert s.fx_converted and s.currency == "USD"
    assert round(s.median) == round(1_200_000 / 88 / 12)


def test_confidence_thresholds():
    assert analysis.evidence_confidence(30) == "High"
    assert analysis.evidence_confidence(29) == "Medium"
    assert analysis.evidence_confidence(9) == "Low"
    assert analysis.evidence_confidence(25, "salary", spread=0.3) == "High"
    assert analysis.evidence_confidence(25, "salary", spread=0.9) == "Medium"   # inconsistent pay
    assert analysis.evidence_confidence(5, "salary") == "Low"
    assert analysis.min_confidence("High", "Low", "Medium") == "Low"


def test_facts_cover_all_dimensions():
    postings = [P(i, salary_min=50_000 + i, salary_max=60_000 + i, created="2026-12-01T00:00:00Z") for i in range(40)]
    ex = {p.id: PostingExtraction(ref="x", skills=["SQL", "Excel"]) for p in postings}
    stats, _ = analysis.compute_stats(postings, ex, country="us", report_currency=None, report_period="year",
                                      market_total=1234, now=datetime(2026, 12, 13, tzinfo=timezone.utc))
    facts = {f.id: f for f in analysis.build_facts(stats)}
    assert {"D1", "D2", "D3", "C1", "C2", "S0", "S1"} <= set(facts)
    assert "1,234" in facts["D1"].statement
    assert facts["D1"].max_confidence == "High"
    assert stats.demand.posted_last_30d == 40


def test_normalize_answers_variants():
    qs = ["Which engineer?", "Which city?"]
    assert normalize_answers(["software", "Austin"], qs) == ["software", "Austin"]
    assert normalize_answers({"Which city?": "Austin"}, qs) == ["", "Austin"]
    assert normalize_answers("software\nAustin", qs) == ["software", "Austin"]
    assert normalize_answers("software in Austin", qs)[0] == "software in Austin"
    assert normalize_answers(None, qs) == ["", ""]
    assert normalize_answers({"answers": ["a"]}, qs) == ["a", ""]
