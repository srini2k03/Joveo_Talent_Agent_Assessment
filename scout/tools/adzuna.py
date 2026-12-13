"""Adzuna jobs API: a small HTTP client plus the LangChain ``@tool`` the model calls.

Robustness built in here (so the graph never crashes on API trouble):

* timeouts, 429 (rate limit) and 5xx are retried with exponential backoff,
  honouring ``Retry-After``;
* auth/config errors are not retried and are reported as *fatal* so the graph
  stops fetching instead of burning retries;
* the tool never raises: it returns an error summary to the model and an empty
  artifact, and the graph decides what to do next.

The tool uses ``response_format="content_and_artifact"``: the model only sees a
short text summary (counts and sample titles), while the full posting list
travels in ``ToolMessage.artifact`` straight into graph state. This keeps
hundreds of postings out of the model's context window.
"""

from __future__ import annotations

import logging
import math
import re
import time
from html import unescape
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from scout.config import ADZUNA_COUNTRIES, AdzunaSettings
from scout.schemas import Posting

log = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50  # Adzuna's maximum results_per_page
MAX_PAGES_PER_CALL = 4


class AdzunaError(Exception):
    def __init__(self, message: str, *, fatal: bool = False, status: int | None = None):
        super().__init__(message)
        self.fatal = fatal
        self.status = status


_TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", unescape(_TAG_RE.sub(" ", text))).strip()


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def normalize_result(raw: dict, source_query: str = "") -> Posting:
    """Map one Adzuna result to our ``Posting`` model (defensive about missing keys)."""
    company = (raw.get("company") or {}).get("display_name")
    location = (raw.get("location") or {}).get("display_name")
    category = (raw.get("category") or {}).get("label")
    predicted = str(raw.get("salary_is_predicted", "0")).strip() in {"1", "true", "True"}
    return Posting(
        id=str(raw.get("id") or raw.get("adref") or f"{_clean(raw.get('title'))}|{company}|{location}"),
        title=_clean(raw.get("title")) or "(untitled)",
        company=_clean(company) or None,
        location=_clean(location) or None,
        description=_clean(raw.get("description"))[:1200],
        created=raw.get("created"),
        url=raw.get("redirect_url"),
        salary_min=_num(raw.get("salary_min")),
        salary_max=_num(raw.get("salary_max")),
        salary_is_predicted=predicted,
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=_clean(category) or None,
        source_query=source_query,
    )


def _title_excluded(title: str, excludes: list[str]) -> bool:
    """True if any excluded word appears as a whole word in the title."""
    t = title.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", t) for w in excludes)


class AdzunaClient:
    def __init__(
        self,
        settings: AdzunaSettings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
    ):
        self.settings = settings or AdzunaSettings()
        self._sleep = sleep
        self._http = httpx.Client(timeout=self.settings.timeout_s, transport=transport)

    def search_page(
        self,
        *,
        country: str,
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = PAGE_SIZE,
        max_days_old: int | None = 30,
        what_exclude: str | None = None,
        title_only: bool = True,
        sort_by: str = "relevance",
    ) -> dict:
        """One API call (with retries). Returns the raw JSON body."""
        if not self.settings.configured:
            raise AdzunaError(
                "Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY.", fatal=True
            )
        country = country.lower()
        if country not in ADZUNA_COUNTRIES:
            raise AdzunaError(
                f"Country '{country}' is not covered by Adzuna "
                f"(supported: {', '.join(sorted(ADZUNA_COUNTRIES))}).",
                fatal=True,
            )
        params: dict[str, Any] = {
            "app_id": self.settings.app_id,
            "app_key": self.settings.app_key,
            "results_per_page": max(1, min(results_per_page, PAGE_SIZE)),
            "content-type": "application/json",
            "sort_by": sort_by,
        }
        # title_only searches the job title only: far more relevant results.
        params["title_only" if title_only else "what"] = what
        if where:
            params["where"] = where
        if max_days_old:
            params["max_days_old"] = int(max_days_old)
        if what_exclude:
            params["what_exclude"] = what_exclude
        url = f"{BASE_URL}/{country}/search/{max(1, int(page))}"

        last_err: str = ""
        for attempt in range(self.settings.max_retries + 1):
            try:
                resp = self._http.get(url, params=params)
            except httpx.TimeoutException:
                last_err = "timeout"
            except httpx.HTTPError as e:
                last_err = f"network error: {type(e).__name__}"
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        last_err = "invalid JSON from Adzuna"
                elif resp.status_code in (401, 403):
                    raise AdzunaError(
                        f"Adzuna rejected the credentials (HTTP {resp.status_code}).",
                        fatal=True,
                        status=resp.status_code,
                    )
                elif resp.status_code == 400:
                    raise AdzunaError(
                        f"Adzuna rejected the query (HTTP 400): {resp.text[:200]}",
                        status=400,
                    )
                elif resp.status_code == 429 or resp.status_code >= 500:
                    last_err = f"HTTP {resp.status_code}"
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit() and attempt < self.settings.max_retries:
                        self._sleep(min(int(retry_after), 30))
                        continue
                else:
                    raise AdzunaError(f"Unexpected HTTP {resp.status_code}", status=resp.status_code)
            if attempt < self.settings.max_retries:
                backoff = 2**attempt
                log.warning("Adzuna %s; retrying in %ss", last_err, backoff)
                self._sleep(backoff)
        raise AdzunaError(f"Adzuna unavailable after {self.settings.max_retries + 1} tries ({last_err})")


#: Indirection so tests can swap in a fake client.
_client: AdzunaClient | None = None


def get_client() -> AdzunaClient:
    global _client
    if _client is None:
        _client = AdzunaClient()
    return _client


def set_client(client: AdzunaClient | None) -> None:
    global _client
    _client = client


class SearchJobsInput(BaseModel):
    query: str = Field(description="Job title to search for, e.g. 'Data Analyst'")
    country: str = Field(description="Lowercase country code supported by Adzuna, e.g. 'us', 'in', 'gb'")
    location: str = Field("", description="City/region, e.g. 'Austin, Texas'; '' for the whole country")
    max_results: int = Field(50, description="How many postings to fetch for this query (1-200)")
    max_days_old: int = Field(30, description="Only postings newer than this many days")
    exclude_keywords: list[str] = Field(
        default_factory=list, description="Words that must not appear in the job title"
    )
    title_only: bool = Field(True, description="Match the query against job titles only (recommended)")


@tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
def search_jobs(
    query: str,
    country: str,
    location: str = "",
    max_results: int = 50,
    max_days_old: int = 30,
    exclude_keywords: list[str] | None = None,
    title_only: bool = True,
) -> tuple[str, dict]:
    """Search live job postings on Adzuna for one job title in one location.

    Returns a short summary (how many postings came back, how many exist in total,
    and sample titles). Call it once per title variant; it paginates internally.
    """
    client = get_client()
    max_results = max(1, min(int(max_results or 50), PAGE_SIZE * MAX_PAGES_PER_CALL))
    pages = math.ceil(max_results / PAGE_SIZE)
    # Exclusions are applied to TITLES here, not sent as Adzuna's ``what_exclude``:
    # that parameter drops any ad whose full text mentions the word, so excluding
    # "Engineer" removed most Data Analyst ads that merely mention engineering teams.
    excludes = [w.strip().lower() for w in (exclude_keywords or []) if w.strip()]
    excluded_by_title = 0
    postings: list[Posting] = []
    total: int | None = None
    calls = 0
    error: str | None = None
    fatal = False
    for page in range(1, pages + 1):
        try:
            calls += 1
            body = client.search_page(
                country=country,
                what=query,
                where=location,
                page=page,
                results_per_page=min(PAGE_SIZE, max_results - len(postings)),
                max_days_old=max_days_old,
                title_only=title_only,
            )
        except AdzunaError as e:
            error, fatal = str(e), e.fatal
            break
        results = body.get("results") or []
        if total is None:
            total = body.get("count")
        for raw in results:
            try:
                posting = normalize_result(raw, source_query=query)
            except Exception as e:  # malformed record: skip it, keep the rest
                log.warning("Skipping malformed posting: %s", e)
                continue
            if _title_excluded(posting.title, excludes):
                excluded_by_title += 1
                continue
            postings.append(posting)
        if len(results) < PAGE_SIZE or len(postings) >= max_results:
            break

    where = location or "whole country"
    if error and not postings:
        content = f"ERROR for '{query}' in {where} ({country}): {error}"
    else:
        titles = "; ".join(dict.fromkeys(p.title for p in postings[:8]))
        content = (
            f"'{query}' in {where} ({country}), last {max_days_old} days: fetched "
            f"{len(postings)} postings; Adzuna reports {total if total is not None else 'unknown'} "
            f"matching in total. Sample titles: {titles or 'none'}."
        )
        if excluded_by_title:
            content += f" ({excluded_by_title} dropped by excluded title words.)"
        if error:
            content += f" (Stopped early: {error})"
    artifact = {
        "postings": [p.model_dump() for p in postings],
        "total_available": total,
        "api_calls": calls,
        "error": error,
        "fatal": fatal,
        "query": query,
        "location": location,
        "country": country,
    }
    return content, artifact
