"""Drive a graph run: stream node updates, surface pauses, resume, save outputs.

Shared by the CLI and usable from notebooks. The UI (app.py) uses the same
graph but handles pauses with web forms.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from langgraph.types import Command

from scout.config import RunContext
from scout.graph import build_graph, make_checkpointer
from scout.memory import make_store
from scout.schemas import HiringRequest

#: Handler signature: (interrupt payload) -> resume value
PauseHandler = Callable[[dict], object]

NODE_LABELS = {
    "intake": "Intake: request normalised, preferences loaded",
    "assess_request": "Assessed request clarity",
    "clarify": "Clarification answers received",
    "plan_search": "Search plan drafted",
    "review_plan": "Search plan reviewed",
    "fetch_agent": "Model decided tool calls",
    "run_tools": "Fetched postings from Adzuna",
    "collect_postings": "De-duplicated and screened postings",
    "broaden_search": "Broadened the search",
    "analyse_batch": "Analysed a batch of postings",
    "merge_analysis": "Merged batch results, computed statistics",
    "write_brief": "Wrote the market brief",
    "save_memory": "Saved preferences to long-term memory",
}


def describe_update(node: str, update: dict | None) -> str:
    u = update or {}
    label = NODE_LABELS.get(node, node)
    if node == "assess_request" and "assessment" in u:
        a = u["assessment"]
        return f"{label}: {'clear' if a.is_clear else 'needs clarification'} (role={a.role!r}, location={a.location!r})"
    if node == "plan_search" and "plan" in u:
        return f"{label}: {u['plan'].summary()}"
    if node == "fetch_agent":
        msgs = u.get("fetch_messages") or []
        calls = [tc for m in msgs for tc in getattr(m, "tool_calls", []) or []]
        if calls:
            return f"{label}: " + "; ".join(
                f"search_jobs({c['args'].get('query')!r}, {c['args'].get('location')!r}, n={c['args'].get('max_results')})"
                for c in calls)
        return f"{label}: no further calls"
    if node == "run_tools":
        return f"{label}: +{len(u.get('raw_postings') or [])} postings ({u.get('api_calls')} API calls so far)"
    if node == "collect_postings":
        return (f"{label}: {u.get('postings_unique')} unique, {len(u.get('postings') or [])} relevant "
                f"(attempt {u.get('fetch_attempts')})")
    if node == "broaden_search":
        return f"{label}: {(u.get('broadening') or [''])[0]}"
    if node == "analyse_batch":
        br = (u.get("batch_results") or [None])[0]
        if br is not None:
            return f"{label} #{br.batch_id}: {len(br.extractions)} extracted" + (f", error: {br.error}" if br.error else "")
    if node == "write_brief" and "brief" in u:
        return f"{label}: outlook {u['brief'].hiring_outlook.rating}"
    return label


class ScoutRunner:
    def __init__(self, context: RunContext | None = None, *, store=None, checkpointer=None):
        self.context = context or RunContext()
        self.store = store if store is not None else make_store()
        self.graph = build_graph(checkpointer=checkpointer or make_checkpointer(), store=self.store)
        self.events: list[dict] = []

    def run(
        self,
        request: HiringRequest | None = None,
        request_text: str | None = None,
        *,
        on_pause: PauseHandler,
        on_event: Callable[[str], None] = print,
        thread_id: str | None = None,
    ) -> dict:
        thread_id = thread_id or f"run-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        payload: object = {"request": request or HiringRequest(), "request_text": request_text or ""}
        while True:
            paused = None
            for chunk in self.graph.stream(payload, config, context=self.context, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        paused = update[0].value
                        self.events.append({"event": "pause", "payload": paused,
                                            "at": datetime.now(timezone.utc).isoformat()})
                        continue
                    line = describe_update(node, update)
                    self.events.append({"event": "node", "node": node, "summary": line,
                                        "at": datetime.now(timezone.utc).isoformat()})
                    on_event(f"  • {line}")
            if paused is None:
                break
            answer = on_pause(paused)
            self.events.append({"event": "resume", "value": answer, "at": datetime.now(timezone.utc).isoformat()})
            payload = Command(resume=answer)  # resume the SAME thread from the checkpoint
        state = self.graph.get_state(config).values
        state["_thread_id"] = thread_id
        return state


def save_outputs(state: dict, events: list[dict], out_dir: str | Path, *, title: str = "") -> Path:
    """Write brief.json, brief.md and transcript.md (questions, plan, trace)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    brief = state["brief"]
    (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")

    req = state["request"]
    L = [f"# Run transcript{': ' + title if title else ''}", ""]
    L.append(f"- **Request:** {req.raw_text or req.describe()}")
    L.append(f"- **Thread:** `{state.get('_thread_id')}` · **Model:** {brief.run_notes.model}")
    L.append("")
    L.append("## Human-in-the-loop")
    rounds = state.get("clarifications", [])
    if not rounds:
        L.append("The request was judged clear: **no clarifying questions were asked** (pause skipped).")
    for r in rounds:
        L.append(f"### Pause {r.round}: clarifying questions")
        for i, (q, a) in enumerate(zip(r.questions, r.answers), 1):
            L.append(f"{i}. **Q:** {q}  \n   **A:** {a or '(no answer)'}")
    if state.get("plan_review"):
        L.append(f"### Plan review\n{state['plan_review']}")
    L.append("")
    a = state.get("assessment")
    if a is not None:
        L.append("## Final request interpretation")
        L.append(f"- Role: **{a.role}** · Location: **{a.location}** (search: '{a.search_location}', {a.country_code})")
        L.append(f"- Clear: {a.is_clear} · Assumptions: {'; '.join(a.assumptions) or 'none'}")
        L.append("")
    L.append("## Fetch log (tool calls)")
    L.append("| Attempt | Query | Location | Returned | Total available | Error |")
    L.append("|---|---|---|---|---|---|")
    for e in state.get("fetch_log", []):
        L.append(f"| {e.attempt} | {e.query} | {e.location or '(country)'} | {e.returned} | "
                 f"{e.total_available if e.total_available is not None else '-'} | {e.error or ''} |")
    L.append("")
    L.append("## Node trace")
    for ev in events:
        if ev["event"] == "node":
            L.append(f"- {ev['summary']}")
        elif ev["event"] == "pause":
            L.append(f"- ⏸ **PAUSE** `{ev['payload'].get('type')}`: graph interrupted, waiting for the user")
        elif ev["event"] == "resume":
            L.append(f"- ▶ **RESUME** with `Command(resume={json.dumps(ev['value'], default=str)[:300]})`")
    (out / "transcript.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
