"""Configuration: environment settings, per-run context and reference data.

Two kinds of configuration live here:

* ``LLMSettings`` / Adzuna credentials come from the environment (``.env``).
* ``RunContext`` is LangGraph's *context schema*: immutable per-run settings
  (thresholds, limits, which pauses are on). It is passed with every
  ``invoke``/``stream`` call and is available to nodes and routers through
  ``runtime.context``. Keeping these out of the graph state means the state
  only holds what the agent *learned*, not how it was configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------------------------------- #
# LLM settings
# --------------------------------------------------------------------------- #
DEFAULT_MODELS = {
    # provider -> (primary, fallback)
    "google_genai": ("gemini-flash-latest", "gemini-flash-lite-latest"),
    "openai": ("gpt-5-mini", "gpt-5-nano"),
    "anthropic": ("claude-sonnet-5-5", "claude-haiku-5-5"),
}


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    fallback_model: str | None
    temperature: float | None
    timeout_s: float

    @classmethod
    def from_env(cls) -> "LLMSettings":
        provider = os.getenv("LLM_PROVIDER", "google_genai").strip()
        primary, fallback = DEFAULT_MODELS.get(provider, (None, None))
        model = os.getenv("LLM_MODEL", "").strip() or primary
        if not model:
            raise ValueError(f"Set LLM_MODEL for provider '{provider}'.")
        fb = os.getenv("LLM_FALLBACK_MODEL")
        fallback_model = (fb.strip() or None) if fb is not None else fallback
        temp = os.getenv("LLM_TEMPERATURE", "").strip()
        return cls(
            provider=provider,
            model=model,
            fallback_model=fallback_model if fallback_model != model else None,
            temperature=float(temp) if temp else None,
            timeout_s=float(os.getenv("LLM_TIMEOUT_S", "90")),
        )


# --------------------------------------------------------------------------- #
# Per-run context (LangGraph context_schema)
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    """Per-run settings, available to every node as ``runtime.context``."""

    user_id: str = "default"
    #: Second human-in-the-loop pause: approve/edit the search plan before fetching.
    review_plan: bool = False
    #: "Enough postings?" threshold: relevant, de-duplicated postings needed.
    min_postings: int = 25
    #: How many postings the plan aims to collect (drives pagination).
    target_postings: int = 120
    #: Broaden-and-refetch at most this many times (spec: 2).
    max_fetch_retries: int = 2
    #: Clarification rounds before proceeding on stated assumptions.
    max_clarify_rounds: int = 2
    #: Postings per LLM analysis batch (batches run in parallel via Send).
    batch_size: int = 40
    #: Hard cap on Adzuna HTTP calls per run (protects the free-tier quota).
    max_api_calls: int = 20
    #: Max LLM tool-calling turns per fetch attempt.
    max_fetch_turns: int = 3


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #
#: Countries served by the Adzuna API and their posting currency.
ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}

COUNTRY_NAMES: dict[str, str] = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil",
    "ca": "Canada", "ch": "Switzerland", "de": "Germany", "es": "Spain",
    "fr": "France", "gb": "United Kingdom", "in": "India", "it": "Italy",
    "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland",
    "sg": "Singapore", "us": "United States", "za": "South Africa",
}

#: Approximate units of each currency per 1 USD. Used ONLY when the user asks
#: for a reporting currency different from the postings' currency; every such
#: conversion is flagged in the brief and caps salary confidence at Medium.
FX_PER_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 88.0, "AUD": 1.52,
    "CAD": 1.38, "CHF": 0.88, "BRL": 5.4, "MXN": 18.5, "NZD": 1.68,
    "PLN": 3.9, "SGD": 1.33, "ZAR": 18.0,
}
FX_NOTE = "approximate fixed rates (late 2026) for directional comparison only"

#: Pay with no stated period is classified by magnitude, per currency:
#: value <= hourly_max  -> hourly;  value <= monthly_max -> monthly;  else annual.
PERIOD_THRESHOLDS: dict[str, tuple[float, float]] = {
    "USD": (150, 12_000), "CAD": (200, 15_000), "AUD": (200, 15_000),
    "NZD": (200, 15_000), "SGD": (200, 15_000), "CHF": (200, 15_000),
    "GBP": (100, 9_000), "EUR": (120, 10_000), "INR": (1_500, 150_000),
    "BRL": (300, 40_000), "MXN": (800, 100_000), "ZAR": (800, 80_000),
    "PLN": (300, 30_000),
}
HOURS_PER_YEAR = 2080  # 40 h x 52 weeks
PERIOD_TO_ANNUAL = {"hour": HOURS_PER_YEAR, "day": 260, "week": 52, "month": 12, "year": 1}

#: Absolute plausible annual pay window in USD-equivalent (wide on purpose:
#: entry-level Indian salaries are ~USD 2-4k). Values outside are dropped, and a
#: relative filter then drops values < median/4 or > median*4 (n >= 4).
PLAUSIBLE_ANNUAL_USD = (1_000, 1_500_000)
RELATIVE_OUTLIER_FACTOR = 4.0

#: Confidence thresholds (see scout/analysis.py::evidence_confidence for the
#: reasoning). n = number of postings an insight is computed from.
CONFIDENCE_RULES = {
    "high_min_n": 30,
    "medium_min_n": 10,
    "salary_high_min_n": 20,
    "salary_medium_min_n": 8,
    "salary_high_max_spread": 0.6,  # (P75-P25)/median must be <= this for High
}


@dataclass(frozen=True)
class AdzunaSettings:
    app_id: str | None = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID"))
    app_key: str | None = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY"))
    timeout_s: float = field(default_factory=lambda: float(os.getenv("ADZUNA_TIMEOUT_S", "20")))
    max_retries: int = 3

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.app_key)
