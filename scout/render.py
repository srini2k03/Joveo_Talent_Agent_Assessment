"""Render a ``MarketBrief`` to readable Markdown (deterministic template)."""

from __future__ import annotations

from scout.schemas import MarketBrief

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
_OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}
_PER = {"year": "per year", "month": "per month", "hour": "per hour"}


def money(v: float | None, cur: str, period: str = "year") -> str:
    if v is None:
        return "n/a"
    if cur == "INR" and period == "year" and v >= 100_000:
        return f"₹{v / 100_000:.1f} L"
    sym = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹"}.get(cur)
    num = f"{v:,.0f}" if v >= 100 else f"{v:,.2f}"
    return f"{sym}{num}" if sym else f"{cur} {num}"


def render_markdown(brief: MarketBrief) -> str:
    rec, out, notes = brief.recommendations, brief.hiring_outlook, brief.run_notes
    band = rec.salary_band
    L: list[str] = []
    L.append(f"# Talent Market Brief: {brief.role}, {brief.location}")
    L.append(f"*Generated {notes.generated_at} · {notes.postings_analysed} postings analysed · "
             f"source: {notes.data_source}*")
    L.append("")
    L.append("## Summary")
    L.append(brief.summary)
    L.append("")
    L.append(f"**Hiring outlook: {_OUTLOOK.get(out.rating, out.rating)}**: {out.reason}")
    L.append("")

    L.append("## Recommendations")
    L.append(f"- **Job title:** {rec.job_title}. {rec.job_title_rationale}")
    if band.median is not None:
        L.append(
            f"- **Salary band ({band.currency}, {_PER[band.period]}):** {money(band.low, band.currency, band.period)}"
            f" – {money(band.high, band.currency, band.period)} (median {money(band.median, band.currency, band.period)};"
            f" {band.basis})"
        )
    else:
        L.append(f"- **Salary band:** not enough disclosed pay to recommend a band. {band.basis}")
    L.append(f"- **Lead the job description with:** {', '.join(rec.lead_skills) or 'n/a'}")
    L.append("")

    L.append("## Insights")
    L.append("| # | Finding | Confidence | Postings | Evidence |")
    L.append("|---|---|---|---|---|")
    for i, ins in enumerate(brief.insights, 1):
        finding = ins.finding.replace("|", "\\|")
        L.append(f"| {i} | **{ins.dimension.title()}**: {finding} | {_BADGE[ins.confidence]} | "
                 f"{ins.supporting_postings} | {', '.join(ins.evidence)} |")
    L.append("")

    s = brief.market_stats
    if s is not None:
        d, c, k = s.demand, s.compensation, s.skills
        L.append("## Market data")
        L.append("### Demand & volume")
        L.append(f"- Relevant postings analysed: **{d.relevant_postings}**"
                 + (f" (Adzuna reports ~{d.market_total_estimate:,} matching ads)" if d.market_total_estimate else ""))
        if d.median_age_days is not None:
            L.append(f"- Freshness: {d.posted_last_7d} posted in last 7 days, {d.posted_last_30d} in last 30; "
                     f"median age {d.median_age_days} days")
        if d.top_employers:
            L.append(f"- Top employers ({d.distinct_employers} distinct; top 5 = {d.top5_employer_share:.0%}): "
                     + ", ".join(f"{e.name} ({e.postings})" for e in d.top_employers[:8]))
        L.append("")
        L.append(f"### Compensation ({c.currency}, {_PER[c.period]})")
        L.append(f"- Pay disclosed in **{c.disclosed_count} of {c.postings_considered}** postings ({c.disclosure_rate:.0%})")
        if c.median is not None:
            L.append(f"- Median **{money(c.median, c.currency, c.period)}**; middle 50% "
                     f"{money(c.p25, c.currency, c.period)} – {money(c.p75, c.currency, c.period)}; "
                     f"range {money(c.minimum, c.currency, c.period)} – {money(c.maximum, c.currency, c.period)}")
        if c.predicted_count:
            L.append(f"- Adzuna salary *estimates* (not employer-stated) for {c.predicted_count} postings: "
                     f"median {money(c.predicted_median, c.currency, c.period)}")
        L.append("")
        L.append(f"### Skills (counted once per posting, n={k.analysed_postings})")
        if k.top_skills:
            L.append("| Skill | Postings | Share |")
            L.append("|---|---|---|")
            for sk in k.top_skills[:12]:
                L.append(f"| {sk.skill} | {sk.postings} | {sk.share:.0%} |")
        else:
            L.append("- No skills could be extracted.")
        L.append("")

    if brief.market_facts:
        L.append("<details><summary>Evidence: numbered facts behind the insights</summary>")
        L.append("")
        for f in brief.market_facts:
            L.append(f"- **{f.id}** (n={f.sample_size}, max {f.max_confidence}): {f.statement}")
        L.append("")
        L.append("</details>")
        L.append("")

    L.append("## Run notes")
    if notes.clarifications:
        L.append("**Clarifying questions asked**")
        for r in notes.clarifications:
            for i, (q, a) in enumerate(zip(r.questions, r.answers), 1):
                L.append(f"- *Round {r.round}, Q{i}:* {q}  \n  *A:* {a or '(no answer)'}")
    else:
        L.append("- No clarifying questions were needed: the request was clear.")
    if notes.proceeded_with_open_ambiguity:
        L.append("- ⚠️ Some ambiguity remained after the clarification rounds; proceeded on the assumptions below.")
    if notes.final_search_plan:
        L.append(f"- **Search plan:** {notes.final_search_plan.summary()}")
    if notes.plan_reviewed_by_user:
        L.append(f"- **Plan review:** {notes.plan_reviewed_by_user}")
    L.append(f"- **Postings:** {notes.postings_fetched} fetched → {notes.postings_unique} unique → "
             f"{notes.postings_relevant} relevant → {notes.postings_analysed} analysed "
             f"({notes.fetch_attempts} fetch attempt(s), {notes.api_calls} API calls)")
    for b in notes.broadening_steps:
        L.append(f"- **Broadened:** {b}")
    if notes.shortfall:
        L.append(f"- ⚠️ **Shortfall:** {notes.shortfall}")
    if notes.assumptions:
        L.append("- **Assumptions:**")
        L.extend(f"  - {a}" for a in notes.assumptions)
    if notes.warnings:
        L.append("- **Warnings:**")
        L.extend(f"  - {w}" for w in notes.warnings)
    L.append(f"- **Confidence rules:** {notes.confidence_rules}")
    L.append(f"- **Model:** {notes.model}")
    if brief.sample_postings:
        L.append("")
        L.append("<details><summary>Sample source postings</summary>")
        L.append("")
        for p in brief.sample_postings:
            L.append(f"- [{p.get('title')}]({p.get('url')}): {p.get('company') or '-'}, {p.get('location') or '-'} "
                     f"({(p.get('created') or '')[:10]})")
        L.append("")
        L.append("</details>")
    return "\n".join(L) + "\n"
