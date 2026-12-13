"""The LangGraph StateGraph: nodes, edges and the routing decisions.

    START -> intake -> assess_request --(clear?)--> plan_search
                         ^        |                     |
                         |   (unclear, rounds left)  (review_plan on?)
                         |        v                     v
                         +---- clarify [PAUSE]      review_plan [PAUSE] (optional)
                                                        |
               +-------------------------------------> fetch_agent <--------+
               |                                    (tool calls?)  |        |
               |                                        v          |        |
               |                                    run_tools -----+        |
               |                                        (no more calls)     |
               |                                        v                   |
               |                                 collect_postings           |
               |              (enough postings? / retries left?)            |
               +---- broaden_search <--- too few, retries left              |
                                     ---> enough or retries used:           |
                                          Send x N -> analyse_batch (parallel)
                                                        -> merge_analysis
                                          none at all -> write_brief
                     merge_analysis -> write_brief -> save_memory -> END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout import nodes
from scout.config import RunContext
from scout.schemas import STATE_MODELS
from scout.state import ScoutInput, ScoutState


def make_checkpointer() -> InMemorySaver:
    """In-memory checkpointer (a.k.a. MemorySaver) with our state models allow-listed."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_MODELS))


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState, context_schema=RunContext, input_schema=ScoutInput)

    # Step 1-2: intake and clarification
    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("clarify", nodes.clarify)                  # interrupt() #1
    # Step 3: plan and gather
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("review_plan", nodes.review_plan)          # interrupt() #2 (optional)
    g.add_node("fetch_agent", nodes.fetch_agent)          # LLM with search_jobs tool bound
    g.add_node("run_tools", nodes.run_tools)              # executes tool calls
    g.add_node("collect_postings", nodes.collect_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    # Step 4: analysis (fan-out / fan-in)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_analysis", nodes.merge_analysis)
    # Step 5: output + memory
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("save_memory", nodes.save_memory)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: request clear?
    g.add_conditional_edges("assess_request", nodes.route_after_assess, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_request")  # resume -> re-assess with the answers
    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["review_plan", "fetch_agent"])
    g.add_edge("review_plan", "fetch_agent")
    # Tool-calling loop
    g.add_conditional_edges("fetch_agent", nodes.route_after_fetch_agent, ["run_tools", "collect_postings"])
    g.add_edge("run_tools", "fetch_agent")
    # Decision 2: enough postings? (returns a node name or a list of Send)
    g.add_conditional_edges(
        "collect_postings", nodes.route_after_collect, ["broaden_search", "analyse_batch", "write_brief"]
    )
    g.add_edge("broaden_search", "fetch_agent")
    g.add_edge("analyse_batch", "merge_analysis")  # waits for all parallel branches
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", "save_memory")
    g.add_edge("save_memory", END)

    return g.compile(checkpointer=checkpointer, store=store)


#: Graph object for `langgraph dev` / LangGraph Studio (the platform supplies
#: its own checkpointer and store).
graph = build_graph()
