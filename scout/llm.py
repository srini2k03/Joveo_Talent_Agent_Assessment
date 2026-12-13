"""LLM access: model factory, structured output with self-repair + fallback model,
and the tool-bound model used by the fetch step.

Provider-agnostic through LangChain's ``init_chat_model``: set ``LLM_PROVIDER``
(``google_genai`` | ``openai`` | ``anthropic``) and ``LLM_MODEL`` in ``.env``.

``invoke_structured`` is the single entry point for every structured LLM call:

1. Ask the primary model for output conforming to a Pydantic schema
   (native JSON-schema structured output, ``include_raw=True`` so we can see
   parse failures instead of getting an exception).
2. If the output is malformed, re-ask once, quoting the validation error back
   to the model (self-repair).
3. If the primary model still fails (or errors), repeat with the fallback model.
4. Only then raise ``LLMError``; each node catches it and degrades gracefully
   with a deterministic fallback, recording a warning in the brief.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from scout.config import LLMSettings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Native structured output per provider. All three support JSON-schema mode,
# which avoids forced tool_choice (rejected by some newer models).
_STRUCTURED_METHOD = {
    "google_genai": "json_schema",
    "openai": "json_schema",
    "anthropic": "json_schema",
}


class LLMError(RuntimeError):
    """Raised when neither the primary nor the fallback model produced valid output."""


@dataclass
class LLMResult:
    value: BaseModel
    model: str
    notes: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def settings() -> LLMSettings:
    return LLMSettings.from_env()


@lru_cache(maxsize=4)
def get_chat_model(which: str = "primary") -> BaseChatModel | None:
    s = settings()
    name = s.model if which == "primary" else s.fallback_model
    if not name:
        return None
    kwargs: dict = {"timeout": s.timeout_s, "max_retries": 2}
    if s.temperature is not None:
        kwargs["temperature"] = s.temperature
    return init_chat_model(name, model_provider=s.provider, **kwargs)


def model_label() -> str:
    s = settings()
    fb = f" (fallback {s.fallback_model})" if s.fallback_model else ""
    return f"{s.provider}:{s.model}{fb}"


def _models() -> list[tuple[str, BaseChatModel]]:
    s = settings()
    out = [(s.model, get_chat_model("primary"))]
    fb = get_chat_model("fallback")
    if fb is not None:
        out.append((s.fallback_model, fb))
    return out


def invoke_structured(
    schema: type[T],
    messages: Sequence[BaseMessage],
    *,
    attempts_per_model: int = 2,
    label: str = "",
) -> LLMResult:
    """Invoke the LLM and return a validated ``schema`` instance (see module doc)."""
    method = _STRUCTURED_METHOD.get(settings().provider, "json_schema")
    notes: list[str] = []
    errors: list[str] = []
    for idx, (name, model) in enumerate(_models()):
        runnable = model.with_structured_output(schema, method=method, include_raw=True)
        msgs = list(messages)
        for attempt in range(attempts_per_model):
            try:
                out = runnable.invoke(msgs)
            except Exception as e:  # provider/network error (already retried by the client)
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
                log.warning("[%s] %s call failed: %s", label, name, e)
                break  # move on to the fallback model
            parsed, err = out.get("parsed"), out.get("parsing_error")
            if parsed is not None and not isinstance(parsed, schema):
                try:
                    parsed = schema.model_validate(parsed)
                except Exception as e:  # noqa: BLE001
                    parsed, err = None, e
            if parsed is not None:
                if attempt > 0:
                    notes.append(f"{label}: repaired malformed LLM output on retry")
                if idx > 0:
                    notes.append(f"{label}: primary model failed; used fallback model {name}")
                return LLMResult(parsed, name, notes)
            errors.append(f"{name}: malformed output: {str(err)[:200]}")
            log.warning("[%s] malformed output from %s: %s", label, name, err)
            msgs = msgs + [
                HumanMessage(
                    "Your previous reply did not match the required JSON schema "
                    f"({str(err)[:300]}). Reply again with ONLY valid JSON for the schema."
                )
            ]
    raise LLMError(f"{label}: no valid structured output. " + " | ".join(errors[-4:]))


def get_tool_model(tools: list):
    """Primary model with tools bound, falling back to the fallback model on error."""
    primary = get_chat_model("primary").bind_tools(tools)
    fb = get_chat_model("fallback")
    if fb is not None:
        return primary.with_fallbacks([fb.bind_tools(tools)])
    return primary
