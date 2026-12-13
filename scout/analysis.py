"""Deterministic analysis: everything numeric in the brief is computed here.

The LLM extracts per-posting facts (skills, seniority, work mode, pay stated in
text); this module de-duplicates postings, normalises pay to one currency and
period, merges skill spelling variants, computes the statistics, turns them
into numbered ``Fact``s and assigns each fact a confidence ceiling.
Keeping the maths out of the LLM means every number traces back to postings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from scout.config import (
    ADZUNA_COUNTRIES,
    CONFIDENCE_RULES,
    FX_NOTE,
    FX_PER_USD,
    PERIOD_THRESHOLDS,
    PERIOD_TO_ANNUAL,
    PLAUSIBLE_ANNUAL_USD,
    RELATIVE_OUTLIER_FACTOR,
)
from scout.schemas import (
    CONFIDENCE_ORDER,
    Confidence,
    DemandStats,
    EmployerCount,
    Fact,
    MarketStats,
    PayPeriod,
    Posting,
    PostingExtraction,
    SalaryStats,
    SkillCount,
    SkillStats,
    TitleCount,
)

# =========================================================================== #
# De-duplication
# =========================================================================== #
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_COMPANY_SUFFIX = re.compile(
    r"\b(inc|llc|ltd|limited|pvt|private|corp|corporation|co|plc|gmbh|llp|technologies|technology)\b"
)


def _norm(text: str | None) -> str:
    return _NON_ALNUM.sub(" ", (text or "").lower()).strip()


def normalize_company(name: str | None) -> str:
    return re.sub(r"\s+", " ", _COMPANY_SUFFIX.sub(" ", _norm(name))).strip()


def dedupe_postings(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Remove exact (same id) and near duplicates (same title + company + city).

    Job boards often syndicate one ad many times with different ids, so the
    fingerprint ignores the id. Returns (unique postings, duplicates removed).
    """
    seen_ids: set[str] = set()
    seen_fp: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []
    for p in postings:
        if p.id in seen_ids:
            continue
        seen_ids.add(p.id)
        city = _norm((p.location or "").split(",")[0])
        fp = (_norm(p.title), normalize_company(p.company), city)
        if fp in seen_fp and fp[1]:  # only fingerprint-dedupe when the company is known
            continue
        seen_fp.add(fp)
        unique.append(p)
    return unique, len(postings) - len(unique)


def keyword_relevant(posting: Posting, keywords: list[str], exclude: list[str]) -> bool:
    """Cheap fallback relevance check used if the LLM screen fails."""
    title = _norm(posting.title)
    if any(_norm(x) and _norm(x) in title for x in exclude):
        return False
    words = {w for k in keywords for w in _norm(k).split() if len(w) > 2}
    return not words or any(w in title for w in words)


# =========================================================================== #
# Skills
# =========================================================================== #
#: Normalised spelling -> canonical display name.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "tsql": "SQL Server", "sql": "SQL", "nosql": "NoSQL", "mongodb": "MongoDB", "mongo": "MongoDB",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "msoffice": "Microsoft Office",
    "microsoftoffice": "Microsoft Office", "tableau": "Tableau", "looker": "Looker",
    "python": "Python", "python3": "Python", "py": "Python", "r": "R", "rprogramming": "R",
    "javascript": "JavaScript", "js": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "nodejs": "Node.js", "node": "Node.js", "reactjs": "React", "react": "React",
    "vuejs": "Vue.js", "vue": "Vue.js", "angularjs": "Angular", "angular": "Angular",
    "golang": "Go", "go": "Go", "java": "Java", "c#": "C#", "csharp": "C#", "c++": "C++",
    "cpp": "C++", "dotnet": ".NET", "net": ".NET", "aspnet": "ASP.NET",
    "aws": "AWS", "amazonwebservices": "AWS", "gcp": "Google Cloud", "googlecloud": "Google Cloud",
    "googlecloudplatform": "Google Cloud", "azure": "Azure", "microsoftazure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "cicd": "CI/CD", "ci/cd": "CI/CD", "git": "Git", "github": "GitHub",
    "restapi": "REST APIs", "restapis": "REST APIs", "restfulapis": "REST APIs", "restful": "REST APIs",
    "rest": "REST APIs", "graphql": "GraphQL",
    "ml": "Machine Learning", "machinelearning": "Machine Learning", "ai": "AI",
    "artificialintelligence": "AI", "genai": "Generative AI", "generativeai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "largelanguagemodels": "LLMs", "nlp": "NLP",
    "naturallanguageprocessing": "NLP", "deeplearning": "Deep Learning",
    "sklearn": "scikit-learn", "scikitlearn": "scikit-learn", "tensorflow": "TensorFlow",
    "tf": "TensorFlow", "pytorch": "PyTorch", "pandas": "pandas", "numpy": "NumPy",
    "spark": "Spark", "apachespark": "Spark", "pyspark": "PySpark", "airflow": "Airflow",
    "apacheairflow": "Airflow", "kafka": "Kafka", "apachekafka": "Kafka", "dbt": "dbt",
    "snowflake": "Snowflake", "databricks": "Databricks", "bigquery": "BigQuery",
    "etl": "ETL", "elt": "ELT", "datavisualization": "Data Visualization",
    "datavisualisation": "Data Visualization", "statistics": "Statistics",
    "statisticalanalysis": "Statistics", "dataanalysis": "Data Analysis",
    "dataanalytics": "Data Analysis", "datamodeling": "Data Modeling", "datamodelling": "Data Modeling",
    "communication": "Communication", "communicationskills": "Communication",
    "stakeholdermanagement": "Stakeholder Management", "problemsolving": "Problem Solving",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "matlab": "MATLAB", "gdt": "GD&T",
    "gd&t": "GD&T", "professionalengineer": "PE License", "pelicense": "PE License",
    "agile": "Agile", "scrum": "Scrum", "jira": "Jira", "linux": "Linux", "sap": "SAP",
    "salesforce": "Salesforce", "googleanalytics": "Google Analytics", "vba": "VBA",
}


def skill_key(raw: str) -> str:
    """Normalise a skill string so spelling variants collide.

    Lower-cases and drops spaces, dots, hyphens, underscores and slashes, but
    keeps '+' and '#' so C, C++ and C# stay distinct.
    """
    k = re.sub(r"[\s.\-_/()']+", "", raw.strip().lower())
    k = re.sub(r"(skills?|programming|language)$", "", k) or k
    return k


def canonical_skill(raw: str) -> tuple[str, str]:
    """Return (key, display name) for a raw skill string."""
    key = skill_key(raw)
    if key in SKILL_ALIASES:
        display = SKILL_ALIASES[key]
        return skill_key(display), display
    return key, raw.strip()


def count_skills(extractions: list[PostingExtraction]) -> tuple[list[SkillCount], int]:
    """Count each canonical skill at most once per posting."""
    counts: Counter[str] = Counter()
    display_votes: dict[str, Counter[str]] = {}
    with_skills = 0
    for ex in extractions:
        keys: set[str] = set()
        for raw in ex.skills:
            if not raw or len(raw) > 60:
                continue
            key, display = canonical_skill(raw)
            if not key:
                continue
            keys.add(key)
            display_votes.setdefault(key, Counter())[display] += 1
        if keys:
            with_skills += 1
        counts.update(keys)
    n = len(extractions) or 1
    out = [
        SkillCount(skill=display_votes[k].most_common(1)[0][0], postings=c, share=round(c / n, 3))
        for k, c in counts.most_common()
    ]
    return out, with_skills


# =========================================================================== #
# Compensation
# =========================================================================== #
def infer_period(value: float, currency: str) -> str:
    """Classify a pay figure with no stated period by its magnitude."""
    hourly_max, monthly_max = PERIOD_THRESHOLDS.get(currency, PERIOD_THRESHOLDS["USD"])
    if value <= hourly_max:
        return "hour"
    if value <= monthly_max:
        return "month"
    return "year"


def to_annual(value: float, period: str) -> float:
    return value * PERIOD_TO_ANNUAL.get(period, 1)


def fx_convert(amount: float, from_cur: str, to_cur: str) -> float | None:
    if from_cur == to_cur:
        return amount
    if from_cur not in FX_PER_USD or to_cur not in FX_PER_USD:
        return None
    return amount / FX_PER_USD[from_cur] * FX_PER_USD[to_cur]


def from_annual(value: float, period: PayPeriod) -> float:
    return value / PERIOD_TO_ANNUAL[period]


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _plausible(annual_local: float, currency: str) -> bool:
    usd = fx_convert(annual_local, currency, "USD")
    if usd is None:
        return True
    lo, hi = PLAUSIBLE_ANNUAL_USD
    return lo <= usd <= hi


def compute_salary_stats(
    postings: list[Posting],
    extractions: dict[str, PostingExtraction],
    *,
    local_currency: str,
    report_currency: str,
    report_period: PayPeriod,
) -> tuple[SalaryStats, list[str]]:
    """Median and middle-50% of disclosed pay, in one currency and period.

    Sources, in order of preference per posting:
      1. Adzuna salary fields when ``salary_is_predicted`` is false (disclosed);
      2. pay the LLM read from the description, with its stated period.
    Adzuna-*predicted* salaries are not disclosed pay: they are reported
    separately and never mixed into the median.
    Each posting contributes one value: the midpoint of its min/max.
    """
    notes: list[str] = []
    disclosed: list[tuple[float, str, str]] = []  # (annual value in local currency, source, period)
    predicted_values: list[float] = []
    dropped = 0

    def midpoint(lo: float | None, hi: float | None) -> float:
        lo, hi = lo or hi, hi or lo
        return (lo + hi) / 2

    for p in postings:
        has_fields = bool(p.salary_min or p.salary_max)
        ex = extractions.get(p.id)
        if has_fields and not p.salary_is_predicted:            # 1. employer-disclosed fields
            mid = midpoint(p.salary_min, p.salary_max)
            period = infer_period(mid, local_currency)
            value, source = to_annual(mid, period), "api"
        elif ex and (ex.pay_min or ex.pay_max):                 # 2. pay stated in the text
            cur = (ex.pay_currency or local_currency).upper()
            mid = midpoint(ex.pay_min, ex.pay_max)
            period = ex.pay_period or infer_period(mid, cur)
            value, source = fx_convert(to_annual(mid, period), cur, local_currency), "desc"
            if value is None:                                   # unknown currency: skip
                continue
        elif has_fields:                                        # Adzuna estimate only
            mid = midpoint(p.salary_min, p.salary_max)
            predicted_values.append(to_annual(mid, infer_period(mid, local_currency)))
            continue
        else:
            continue
        if _plausible(value, local_currency):
            disclosed.append((value, source, period))
        else:
            dropped += 1

    # Relative outlier filter (e.g. a monthly figure mis-read as annual).
    if len(disclosed) >= 4:
        med = statistics.median(v for v, _, _ in disclosed)
        kept = [d for d in disclosed if med / RELATIVE_OUTLIER_FACTOR <= d[0] <= med * RELATIVE_OUTLIER_FACTOR]
        dropped += len(disclosed) - len(kept)
        disclosed = kept

    annual_values = [v for v, _, _ in disclosed]
    from_api = sum(src == "api" for _, src, _ in disclosed)
    from_desc = len(disclosed) - from_api
    hourly = sum(per == "hour" for _, _, per in disclosed)
    monthly = sum(per == "month" for _, _, per in disclosed)

    fx = report_currency != local_currency and report_currency in FX_PER_USD and local_currency in FX_PER_USD
    if report_currency != local_currency and not fx:
        notes.append(
            f"Requested currency {report_currency} could not be converted; pay shown in {local_currency}."
        )
        report_currency = local_currency

    def convert(v: float) -> float:
        v = fx_convert(v, local_currency, report_currency) if fx else v
        return from_annual(v, report_period)

    vals = sorted(convert(v) for v in annual_values)
    n_total = len(postings)
    stats = SalaryStats(
        currency=report_currency,
        period=report_period,
        postings_considered=n_total,
        disclosed_count=len(vals),
        disclosure_rate=round(len(vals) / n_total, 3) if n_total else 0.0,
        from_api_fields=from_api,
        from_description=from_desc,
        converted_from_hourly=hourly,
        converted_from_monthly=monthly,
        dropped_outliers=dropped,
        predicted_count=len(predicted_values),
        predicted_median=round(convert(statistics.median(predicted_values)), 2) if predicted_values else None,
        fx_converted=fx,
    )
    if vals:
        med = statistics.median(vals)
        p25, p75 = _percentile(vals, 0.25), _percentile(vals, 0.75)
        stats.median = round(med, 2)
        stats.p25 = round(p25, 2)
        stats.p75 = round(p75, 2)
        stats.minimum = round(vals[0], 2)
        stats.maximum = round(vals[-1], 2)
        stats.spread = round((p75 - p25) / med, 3) if med else None

    if hourly or monthly:
        notes.append(
            f"Pay stated hourly/monthly was annualised (2,080 h/yr, x12): {hourly} hourly, {monthly} monthly."
        )
    if dropped:
        notes.append(f"{dropped} implausible pay figure(s) dropped as outliers.")
    if fx:
        notes.append(f"Pay converted {local_currency} -> {report_currency} using {FX_NOTE}.")
    if stats.predicted_count:
        notes.append(
            f"{stats.predicted_count} posting(s) only had Adzuna-estimated salaries; these are not "
            "counted as disclosed pay and are excluded from the median."
        )
    return stats, notes


# =========================================================================== #
# Demand & volume
# =========================================================================== #
def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def compute_demand(
    postings: list[Posting],
    extractions: dict[str, PostingExtraction],
    *,
    market_total: int | None,
    now: datetime,
) -> DemandStats:
    ages = []
    dates = []
    for p in postings:
        dt = _parse_dt(p.created)
        if dt:
            dates.append(dt)
            ages.append(max(0.0, (now - dt).total_seconds() / 86400))
    employers: Counter[str] = Counter()
    display: dict[str, str] = {}
    for p in postings:
        key = normalize_company(p.company)
        if key:
            employers[key] += 1
            display.setdefault(key, p.company or key)
    top = [EmployerCount(name=display[k], postings=c) for k, c in employers.most_common(10)]
    n = len(postings)
    top5 = sum(c for _, c in employers.most_common(5))
    exs = [extractions[p.id] for p in postings if p.id in extractions]
    return DemandStats(
        relevant_postings=n,
        market_total_estimate=market_total,
        posted_last_7d=sum(a <= 7 for a in ages),
        posted_last_30d=sum(a <= 30 for a in ages),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        newest_posting=max(dates).date().isoformat() if dates else None,
        oldest_posting=min(dates).date().isoformat() if dates else None,
        distinct_employers=len(employers),
        top_employers=top,
        top5_employer_share=round(top5 / n, 3) if n else 0.0,
        work_mode_mix=dict(Counter(e.work_mode for e in exs).most_common()),
        seniority_mix=dict(Counter(e.seniority for e in exs).most_common()),
        contract_mix=dict(
            Counter((p.contract_type or "unspecified") for p in postings).most_common()
        ),
    )


def top_titles(postings: list[Posting], k: int = 8) -> list[TitleCount]:
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for p in postings:
        key = _norm(p.title)
        counts[key] += 1
        display.setdefault(key, p.title)
    return [TitleCount(title=display[t], postings=c) for t, c in counts.most_common(k)]


def compute_stats(
    postings: list[Posting],
    extractions: dict[str, PostingExtraction],
    *,
    country: str,
    report_currency: str | None,
    report_period: PayPeriod,
    market_total: int | None,
    now: datetime | None = None,
) -> tuple[MarketStats, list[str]]:
    now = now or datetime.now(timezone.utc)
    local = ADZUNA_COUNTRIES.get(country, "USD")
    salary, notes = compute_salary_stats(
        postings,
        extractions,
        local_currency=local,
        report_currency=(report_currency or local).upper(),
        report_period=report_period,
    )
    analysed = [extractions[p.id] for p in postings if p.id in extractions]
    skills, with_skills = count_skills(analysed)
    stats = MarketStats(
        demand=compute_demand(postings, extractions, market_total=market_total, now=now),
        compensation=salary,
        skills=SkillStats(
            analysed_postings=len(analysed), postings_with_skills=with_skills, top_skills=skills[:15]
        ),
        top_titles=top_titles(postings),
    )
    return stats, notes


# =========================================================================== #
# Confidence and facts
# =========================================================================== #
def evidence_confidence(n: int, kind: str = "count", spread: float | None = None) -> Confidence:
    """Confidence ceiling from the amount (and consistency) of evidence.

    Why these thresholds: for a share estimated from n postings, the 95%
    margin of error is at most ~1/sqrt(n): about +/-18 points at n=30
    and +/-31 points at n=10. Above 30 the picture is stable enough to share
    (High); 10-29 gives the right direction but numbers may move (Medium);
    under 10 is anecdotal (Low). Pay medians need fewer points to be
    useful but must also be consistent: High requires >= 20 disclosed
    salaries AND a middle-50% spread no wider than 60% of the median.
    """
    r = CONFIDENCE_RULES
    if kind == "salary":
        if n >= r["salary_high_min_n"] and (spread is None or spread <= r["salary_high_max_spread"]):
            return "High"
        return "Medium" if n >= r["salary_medium_min_n"] else "Low"
    if n >= r["high_min_n"]:
        return "High"
    return "Medium" if n >= r["medium_min_n"] else "Low"


def min_confidence(*levels: Confidence) -> Confidence:
    return min(levels, key=lambda c: CONFIDENCE_ORDER[c])


def confidence_rules_text() -> str:
    r = CONFIDENCE_RULES
    return (
        f"High: >= {r['high_min_n']} postings behind the finding (pay: >= {r['salary_high_min_n']} "
        f"disclosed salaries and middle-50% spread <= {int(r['salary_high_max_spread'] * 100)}% of the median). "
        f"Medium: {r['medium_min_n']}-{r['high_min_n'] - 1} postings (pay: >= {r['salary_medium_min_n']}). "
        "Low: fewer. The LLM may lower a confidence, never raise it above the evidence; "
        "currency conversion caps pay findings at Medium."
    )


def _money(v: float | None, cur: str, period: str) -> str:
    if v is None:
        return "n/a"
    if cur == "INR" and period == "year" and v >= 100_000:
        return f"INR {v / 100_000:.1f} lakh"
    return f"{cur} {v:,.0f}" if v >= 100 else f"{cur} {v:,.2f}"


def build_facts(stats: MarketStats) -> list[Fact]:
    """Turn stats into numbered statements the brief-writer must cite."""
    facts: list[Fact] = []
    d, c, s = stats.demand, stats.compensation, stats.skills
    n = d.relevant_postings

    def add(fid: str, dim: str, text: str, size: int, conf: Confidence | None = None) -> None:
        facts.append(
            Fact(id=fid, dimension=dim, statement=text, sample_size=size,
                 max_confidence=conf or evidence_confidence(size))
        )

    # ---- demand
    market = (
        f"; Adzuna reports about {d.market_total_estimate:,} matching ads for the primary search"
        if d.market_total_estimate
        else ""
    )
    add("D1", "demand", f"{n} relevant, de-duplicated postings were analysed{market}.", n)
    if d.median_age_days is not None:
        add("D2", "demand",
            f"{d.posted_last_7d} of {n} postings ({d.posted_last_7d / n:.0%}) were posted in the last 7 days "
            f"and {d.posted_last_30d} ({d.posted_last_30d / n:.0%}) in the last 30; median age "
            f"{d.median_age_days} days (newest {d.newest_posting}, oldest {d.oldest_posting}).", n)
    if d.top_employers:
        tops = ", ".join(f"{e.name} ({e.postings})" for e in d.top_employers[:5])
        add("D3", "demand",
            f"{d.distinct_employers} distinct employers; top hirers: {tops}. The top 5 account for "
            f"{d.top5_employer_share:.0%} of postings.", n)
    if d.work_mode_mix:
        k = sum(d.work_mode_mix.values())
        mix = ", ".join(f"{m} {v / k:.0%}" for m, v in d.work_mode_mix.items())
        add("D4", "demand", f"Work mode stated in postings (n={k}): {mix}.", k)
    if d.seniority_mix:
        k = sum(d.seniority_mix.values())
        mix = ", ".join(f"{m} {v / k:.0%}" for m, v in d.seniority_mix.items())
        add("D5", "demand", f"Seniority signalled in postings (n={k}): {mix}.", k)
    if stats.top_titles:
        titles = ", ".join(f"'{t.title}' ({t.postings})" for t in stats.top_titles[:6])
        add("T1", "other", f"Most common posting titles: {titles}.", n)

    # ---- compensation
    add("C1", "compensation",
        f"{c.disclosed_count} of {c.postings_considered} postings ({c.disclosure_rate:.0%}) disclose pay "
        f"({c.from_api_fields} via structured fields, {c.from_description} stated in the description).",
        c.postings_considered)
    if c.median is not None:
        cap = evidence_confidence(c.disclosed_count, "salary", c.spread)
        if c.fx_converted:
            cap = min_confidence(cap, "Medium")
        per = {"year": "per year", "month": "per month", "hour": "per hour"}[c.period]
        add("C2", "compensation",
            f"Disclosed pay {per}: median {_money(c.median, c.currency, c.period)}; middle 50% "
            f"{_money(c.p25, c.currency, c.period)} to {_money(c.p75, c.currency, c.period)} "
            f"(range {_money(c.minimum, c.currency, c.period)} to {_money(c.maximum, c.currency, c.period)}; "
            f"n={c.disclosed_count}).",
            c.disclosed_count, cap)
    if c.predicted_count and c.predicted_median is not None:
        add("C3", "compensation",
            f"Adzuna's own salary *estimates* for {c.predicted_count} postings without disclosed pay have a "
            f"median of {_money(c.predicted_median, c.currency, c.period)} (model estimate, not employer-stated).",
            c.predicted_count, "Low")

    # ---- skills
    if s.analysed_postings:
        add("S0", "skills",
            f"Skills were extracted from {s.analysed_postings} postings ({s.postings_with_skills} name at least "
            "one skill; descriptions are snippets, so counts are lower bounds).", s.analysed_postings)
        for i, sk in enumerate(s.top_skills[:12], start=1):
            add(f"S{i}", "skills",
                f"{sk.skill} is requested in {sk.postings} of {s.analysed_postings} postings ({sk.share:.0%}).",
                s.analysed_postings)
    return facts
