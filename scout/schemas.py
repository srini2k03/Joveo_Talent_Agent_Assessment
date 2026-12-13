"""Pydantic models.

Three groups:

1. Domain data held in graph state (request, plan, postings, stats, facts).
2. LLM output schemas (suffix ``Draft``/``Assessment``/``Extraction``/``Screen``):
   every LLM call returns one of these through structured output, never free
   text. Field descriptions double as instructions to the model.
3. The final ``MarketBrief`` (JSON) that is also rendered to Markdown.

Rule of thumb: the LLM writes judgement and words; code owns every number.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
PayPeriod = Literal["year", "month", "hour"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Dimension = Literal["demand", "compensation", "skills", "other"]

CONFIDENCE_ORDER = {"Low": 0, "Medium": 1, "High": 2}


# =========================================================================== #
# 1. Domain data
# =========================================================================== #
class HiringRequest(BaseModel):
    """Step 1 input: what the user asked for."""

    role: str = ""
    location: str = ""
    seniority: str | None = None
    work_mode: WorkMode | None = None
    currency: str | None = None
    pay_period: PayPeriod | None = None
    notes: str | None = Field(None, description="Any other free-text detail")
    raw_text: str | None = Field(None, description="Original free-text request, if any")

    def describe(self) -> str:
        parts = [f"role={self.role!r}", f"location={self.location!r}"]
        for k in ("seniority", "work_mode", "currency", "pay_period", "notes", "raw_text"):
            v = getattr(self, k)
            if v:
                parts.append(f"{k}={v!r}")
        return ", ".join(parts)


class ClarificationRound(BaseModel):
    """One pause: the questions shown and what the user replied."""

    round: int
    questions: list[str]
    answers: list[str] = Field(description="Aligned with questions; '' if unanswered")


class SearchPlan(BaseModel):
    """Step 3 plan. Built by code from the LLM's draft plus run settings."""

    title_variants: list[str]
    country: str
    location: str = Field(description="Adzuna 'where' value; '' means the whole country")
    max_days_old: int = 30
    exclude_keywords: list[str] = []
    target_postings: int = 120
    min_postings: int = 25
    rationale: str = ""

    def summary(self) -> str:
        loc = self.location or "nationwide"
        excl = f"; excluding {', '.join(self.exclude_keywords)}" if self.exclude_keywords else ""
        return (
            f"titles {self.title_variants} in {loc} ({self.country.upper()}), "
            f"last {self.max_days_old} days, target {self.target_postings} postings{excl}"
        )


class Posting(BaseModel):
    """A job posting normalised from the Adzuna API."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: str | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    source_query: str = ""


class FetchLogEntry(BaseModel):
    attempt: int
    query: str
    location: str
    country: str
    returned: int
    total_available: int | None = None
    api_calls: int = 0
    error: str | None = None


class PostingExtraction(BaseModel):
    """Per-posting facts the LLM read from the title + description snippet."""

    ref: str = Field(description="The posting reference exactly as given, e.g. 'P7'")
    skills: list[str] = Field(
        description=(
            "Skills, tools, technologies and certifications the posting asks for, "
            "using canonical names (e.g. 'PostgreSQL' not 'Postgres', 'Power BI', "
            "'Python'). Each skill at most once. Empty if none are stated."
        )
    )
    seniority: Literal["intern", "entry", "mid", "senior", "lead", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    pay_min: float | None = Field(None, description="Lower pay figure ONLY if stated in the text")
    pay_max: float | None = Field(None, description="Upper pay figure ONLY if stated in the text")
    pay_period: Literal["hour", "day", "week", "month", "year"] | None = Field(
        None, description="Period of the stated pay, if pay is stated"
    )
    pay_currency: str | None = Field(None, description="ISO currency of stated pay, e.g. 'INR'")


class BatchResult(BaseModel):
    batch_id: int
    extractions: dict[str, PostingExtraction] = {}  # posting id -> extraction
    missing_ids: list[str] = []
    error: str | None = None
    notes: list[str] = []


class EmployerCount(BaseModel):
    name: str
    postings: int


class TitleCount(BaseModel):
    title: str
    postings: int


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float = Field(description="Share of analysed postings mentioning the skill (0-1)")


class DemandStats(BaseModel):
    relevant_postings: int
    market_total_estimate: int | None = Field(
        None, description="Adzuna's total count of matching ads for the primary query"
    )
    posted_last_7d: int = 0
    posted_last_30d: int = 0
    median_age_days: float | None = None
    newest_posting: str | None = None
    oldest_posting: str | None = None
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = []
    top5_employer_share: float = 0.0
    work_mode_mix: dict[str, int] = {}
    seniority_mix: dict[str, int] = {}
    contract_mix: dict[str, int] = {}


class SalaryStats(BaseModel):
    currency: str
    period: PayPeriod
    postings_considered: int
    disclosed_count: int
    disclosure_rate: float
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    spread: float | None = Field(None, description="(P75-P25)/median")
    from_api_fields: int = 0
    from_description: int = 0
    converted_from_hourly: int = 0
    converted_from_monthly: int = 0
    dropped_outliers: int = 0
    predicted_count: int = Field(0, description="Postings with only an Adzuna-estimated salary")
    predicted_median: float | None = None
    fx_converted: bool = False


class SkillStats(BaseModel):
    analysed_postings: int
    postings_with_skills: int
    top_skills: list[SkillCount] = []


class MarketStats(BaseModel):
    demand: DemandStats
    compensation: SalaryStats
    skills: SkillStats
    top_titles: list[TitleCount] = []


class Fact(BaseModel):
    """A deterministic, numbered statement computed from postings.

    The brief-writing LLM may only cite facts; each insight inherits its
    evidence count and a confidence ceiling from the facts it cites.
    """

    id: str
    dimension: Dimension
    statement: str
    sample_size: int
    max_confidence: Confidence


# =========================================================================== #
# 2. LLM output schemas
# =========================================================================== #
class RequestAssessment(BaseModel):
    """The LLM's reading of the hiring request (Step 2 decision input)."""

    role: str = Field(
        description="Most likely specific, searchable job title, e.g. 'Software Engineer'. "
        "Give your best guess even when the request is ambiguous."
    )
    role_is_ambiguous: bool = Field(
        description="True if the role could reasonably mean materially different jobs "
        "(e.g. 'Engineer': software vs civil vs mechanical)."
    )
    location: str = Field(description="Human-readable location as understood, e.g. 'Austin, Texas, US'")
    location_is_ambiguous: bool = Field(
        description="True if the location could mean areas that would change the answer "
        "(e.g. 'Texas': whole state vs one metro), or the country is unclear."
    )
    country_code: str = Field(description="ISO 3166 alpha-2 country code in lowercase, e.g. 'us', 'in', 'gb'")
    search_location: str = Field(
        description="Location text for the jobs API 'where' parameter, e.g. 'Austin, Texas' or "
        "'Bangalore'. Use '' to search the whole country."
    )
    seniority: str | None = Field(None, description="Seniority if stated, e.g. 'senior'")
    work_mode: WorkMode | None = Field(None, description="Only if the user stated it")
    currency: str | None = Field(None, description="ISO currency ONLY if the user explicitly asked for one")
    pay_period: PayPeriod | None = Field(None, description="Only if the user explicitly asked for one")
    is_clear: bool = Field(description="True if a useful market brief can be produced without asking")
    ambiguities: list[str] = Field(description="What is unclear, briefly. Empty if clear.")
    questions: list[str] = Field(
        description="1-3 short, targeted clarifying questions, each offering concrete options. "
        "Empty if is_clear is true."
    )
    assumptions: list[str] = Field(
        description="Assumptions you would make to proceed now (e.g. 'Engineer = Software "
        "Engineer'). Always fill this, even when clear."
    )


class SearchPlanDraft(BaseModel):
    title_variants: list[str] = Field(
        description="2-4 job-title search phrases as employers write them, most specific first"
    )
    exclude_keywords: list[str] = Field(
        description="0-4 title words that signal a different job, e.g. ['civil','mechanical'] "
        "for a software engineer search. Empty if none."
    )
    max_days_old: int = Field(description="Posting age window in days, usually 30")
    rationale: str = Field(description="One sentence explaining the plan")


class BroadenedPlan(BaseModel):
    title_variants: list[str] = Field(description="2-5 search phrases; may add broader/adjacent titles")
    location: str = Field(description="'where' value; widen (metro -> state/region) or '' for whole country")
    max_days_old: int = Field(description="Age window in days, >= the previous value, max 90")
    exclude_keywords: list[str] = Field(description="Keep, relax or drop exclusions")
    change_summary: str = Field(description="One sentence: what was broadened and why")


class RelevanceScreen(BaseModel):
    irrelevant_refs: list[str] = Field(
        description="References (e.g. 'P3') of postings that are clearly NOT the target role"
    )


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


class InsightDraft(BaseModel):
    dimension: Dimension
    finding: str = Field(description="One specific sentence; numbers must come from the cited facts")
    fact_ids: list[str] = Field(description="IDs of the facts this finding is based on, e.g. ['D1','C2']")
    confidence: Confidence = Field(description="Your confidence; it will be capped by the evidence")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="4-7 insights covering demand, compensation and skills")
    recommended_title: str = Field(description="Job title to advertise, ideally a common title from the facts")
    title_rationale: str = Field(description="One sentence why")
    lead_skills: list[str] = Field(description="3-6 skills to lead the job description with, from the skill facts")
    outlook: Outlook
    outlook_reason: str = Field(description="One line, citing the signals")


# =========================================================================== #
# 3. Final brief
# =========================================================================== #
class Insight(BaseModel):
    dimension: Dimension
    finding: str
    confidence: Confidence
    supporting_postings: int = Field(description="Postings the finding is computed from")
    evidence: list[str] = Field(description="Fact IDs (see market_facts)")


class SalaryBand(BaseModel):
    currency: str
    period: PayPeriod
    low: float | None = None
    high: float | None = None
    median: float | None = None
    sample_size: int = 0
    basis: str


class Recommendations(BaseModel):
    job_title: str
    job_title_rationale: str
    salary_band: SalaryBand
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    clarifications: list[ClarificationRound] = []
    proceeded_with_open_ambiguity: bool = False
    final_search_plan: SearchPlan | None = None
    plan_reviewed_by_user: str | None = None
    fetch_attempts: int = 0
    broadening_steps: list[str] = []
    api_calls: int = 0
    postings_fetched: int = 0
    postings_unique: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    shortfall: str | None = None
    assumptions: list[str] = []
    warnings: list[str] = []
    confidence_rules: str = ""
    data_source: str = ""
    model: str = ""
    generated_at: str = ""


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_stats: MarketStats | None = None
    market_facts: list[Fact] = []
    sample_postings: list[dict] = Field([], description="A few source postings for traceability")
    run_notes: RunNotes


#: Every class that can appear in graph state; registered with the
#: checkpointer's serializer so checkpoints deserialize without warnings.
STATE_MODELS: tuple[type[BaseModel], ...] = (
    HiringRequest, ClarificationRound, SearchPlan, Posting, FetchLogEntry,
    PostingExtraction, BatchResult, EmployerCount, TitleCount, SkillCount,
    DemandStats, SalaryStats, SkillStats, MarketStats, Fact, RequestAssessment,
    Insight, SalaryBand, Recommendations, HiringOutlook, RunNotes, MarketBrief,
)
