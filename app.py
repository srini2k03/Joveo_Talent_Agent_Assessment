"""Minimal web UI for the Talent Market Scout agent (Streamlit).

    streamlit run app.py

The graph and its checkpointer live in a cached resource, so a run that
pauses (interrupt) survives Streamlit's script reruns: the UI stores only the
thread id and resumes the same thread with ``Command(resume=...)``.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud: copy secrets into the environment before importing the agent.
try:
    for _k, _v in dict(st.secrets).items():
        if isinstance(_v, str) and not os.getenv(_k):
            os.environ[_k] = _v
except Exception:  # no secrets file locally: .env is used instead
    pass

from langgraph.types import Command  # noqa: E402

from scout import llm  # noqa: E402
from scout.config import AdzunaSettings, RunContext  # noqa: E402
from scout.graph import build_graph, make_checkpointer  # noqa: E402
from scout.memory import load_preferences, make_store  # noqa: E402
from scout.runner import describe_update  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_runtime():
    store = make_store()
    return build_graph(checkpointer=make_checkpointer(), store=store), store


graph, store = get_runtime()
ss = st.session_state
ss.setdefault("status", "idle")      # idle | paused | done
ss.setdefault("thread_id", None)
ss.setdefault("pending", None)
ss.setdefault("log", [])
ss.setdefault("ctx", RunContext())


def advance(payload) -> None:
    """Stream the graph until it finishes or pauses, then rerun the page."""
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    ss.pending = None
    with st.status("Agent running…", expanded=True) as status:
        try:
            for chunk in graph.stream(payload, cfg, context=ss.ctx, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        ss.pending = update[0].value
                        continue
                    line = describe_update(node, update)
                    ss.log.append(line)
                    status.write(f"• {line}")
        except Exception as e:  # keep the UI alive and show the error
            status.update(label="Run failed", state="error")
            ss.log.append(f"ERROR: {type(e).__name__}: {e}")
            ss.status = "idle"
            st.error(f"{type(e).__name__}: {e}")
            return
    ss.status = "paused" if ss.pending else "done"
    st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar: settings + memory
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User id (for remembered preferences)", value=ss.ctx.user_id)
    review = st.checkbox("Let me approve/edit the search plan before fetching", value=ss.ctx.review_plan)
    min_postings = st.number_input("'Enough postings' threshold", 5, 200, ss.ctx.min_postings, step=5)
    target = st.number_input("Target postings to fetch", 20, 600, ss.ctx.target_postings, step=20)
    st.caption(f"LLM: `{llm.model_label()}`")
    if not AdzunaSettings().configured:
        st.warning("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set.")
    prefs = load_preferences(store, user_id)
    with st.expander("Long-term memory", expanded=bool(prefs)):
        st.json(prefs or {"note": "nothing saved yet"})

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("🔎 Talent Market Scout")
st.caption("Hiring request → clarifying questions (if needed) → live job postings → evidence-backed market brief")

if ss.status in ("idle", "done"):
    with st.form("request"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Role *", placeholder="e.g. Data Analyst, or just 'Engineer'")
        location = c2.text_input("Location *", placeholder="e.g. Bangalore, or 'Texas'")
        c3, c4, c5, c6 = st.columns(4)
        seniority = c3.selectbox("Seniority", ["", "entry", "mid", "senior", "lead"])
        work_mode = c4.selectbox("Work mode", ["", "onsite", "hybrid", "remote"])
        currency = c5.text_input("Currency (optional)", placeholder="USD, INR…")
        period = c6.selectbox("Pay period", ["", "year", "month", "hour"])
        notes = st.text_input("Other details (optional)")
        go = st.form_submit_button("Run scout", type="primary")
    if go:
        if not role.strip():
            st.error("Please enter a role.")
        else:
            ss.ctx = RunContext(user_id=user_id or "default", review_plan=review,
                                min_postings=int(min_postings), target_postings=int(target))
            ss.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
            ss.log = []
            req = HiringRequest(role=role.strip(), location=location.strip(), seniority=seniority or None,
                                work_mode=work_mode or None, currency=currency.strip().upper() or None,
                                pay_period=period or None, notes=notes or None)
            advance({"request": req})

elif ss.status == "paused" and ss.pending:
    p = ss.pending
    if p.get("type") == "clarification":
        st.subheader(f"⏸ The agent needs a little more detail (round {p['round']})")
        if p.get("ambiguities"):
            st.caption("Unclear: " + "; ".join(p["ambiguities"]))
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{p['round']}_{i}") for i, q in enumerate(p["questions"])]
            c1, c2 = st.columns(2)
            send = c1.form_submit_button("Send answers", type="primary")
            skip = c2.form_submit_button("Skip: let the agent assume")
        if p.get("default_assumptions"):
            st.caption("If you skip, it will assume: " + "; ".join(p["default_assumptions"]))
        if send or skip:
            advance(Command(resume=[""] * len(answers) if skip else answers))
    elif p.get("type") == "plan_review":
        st.subheader("⏸ Review the search plan")
        plan = p["plan"]
        with st.form("plan"):
            titles = st.text_area("Title variants (comma-separated)", ", ".join(plan["title_variants"]))
            c1, c2, c3 = st.columns(3)
            where = c1.text_input("Location ('' = whole country)", plan["location"])
            days = c2.number_input("Max posting age (days)", 1, 90, plan["max_days_old"])
            tgt = c3.number_input("Target postings", 10, 600, plan["target_postings"])
            excl = st.text_input("Exclude title words (comma-separated)", ", ".join(plan["exclude_keywords"]))
            feedback = st.text_input("…or describe a change in words (optional)")
            st.caption(f"Rationale: {plan.get('rationale', '')}")
            c4, c5 = st.columns(2)
            approve = c4.form_submit_button("Approve plan", type="primary")
            edit = c5.form_submit_button("Apply edits")
        if approve:
            advance(Command(resume={"action": "approve"}))
        elif edit:
            advance(Command(resume={"action": "edit", "feedback": feedback or None, "plan": {
                "title_variants": titles, "location": where, "max_days_old": int(days),
                "target_postings": int(tgt), "exclude_keywords": excl}}))

if ss.status == "done" and ss.thread_id:
    values = graph.get_state({"configurable": {"thread_id": ss.thread_id}}).values
    if values.get("brief"):
        brief = values["brief"]
        st.divider()
        c1, c2, _ = st.columns([1, 1, 4])
        c1.download_button("Download JSON", brief.model_dump_json(indent=2), "brief.json", "application/json")
        c2.download_button("Download Markdown", values["brief_markdown"], "brief.md", "text/markdown")
        st.markdown(values["brief_markdown"], unsafe_allow_html=True)

if ss.log:
    with st.expander("Agent trace (node by node)"):
        st.markdown("\n".join(f"- {line}" for line in ss.log))

with st.expander("How the graph works"):
    img = Path(__file__).parent / "docs" / "graph.png"
    if img.exists():
        st.image(str(img))
    st.code(graph.get_graph().draw_mermaid(), language="text")
