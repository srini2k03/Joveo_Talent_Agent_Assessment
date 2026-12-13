"""Command-line interface.

Examples
--------
    python -m scout "Data Analyst, Bangalore"
    python -m scout --role Engineer --location Texas
    python -m scout "Engineer, Texas" --answer "Software engineer" --answer "Austin metro" --out samples/x
    python -m scout "Nurse, Ohio" --review-plan --currency USD --user-id alice
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from scout.config import RunContext
from scout.runner import ScoutRunner, save_outputs
from scout.schemas import HiringRequest


def _ask(prompt: str) -> str:
    if not sys.stdin.isatty():
        return ""
    try:
        return input(prompt)
    except EOFError:
        return ""


def make_pause_handler(scripted_answers: list[str], plan_decision: str | None):
    answers = list(scripted_answers)

    def handle(payload: dict):
        if payload.get("type") == "clarification":
            print(f"\n⏸  The agent needs clarification (round {payload['round']}):")
            replies = []
            for i, q in enumerate(payload["questions"], 1):
                print(f"   Q{i}. {q}")
                if answers:
                    a = answers.pop(0)
                    print(f"   A{i}. {a}   (scripted)")
                else:
                    a = _ask(f"   A{i}. ").strip()
                replies.append(a)
            print("▶  Resuming with your answers...\n")
            return replies
        if payload.get("type") == "plan_review":
            print("\n⏸  Review the search plan before fetching:")
            print("   " + payload["summary"])
            if plan_decision is not None:
                print(f"   Decision: {plan_decision}   (scripted)")
                decision = plan_decision
            else:
                decision = _ask("   Press Enter to approve, or describe a change: ").strip()
            print("▶  Resuming...\n")
            return decision or "approve"
        return None

    return handle


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scout", description="Talent Market Scout agent")
    p.add_argument("request", nargs="?", help="Free-text request, e.g. 'Data Analyst, Bangalore'")
    p.add_argument("--role")
    p.add_argument("--location")
    p.add_argument("--seniority")
    p.add_argument("--work-mode", choices=["remote", "hybrid", "onsite", "any"])
    p.add_argument("--currency", help="Reporting currency, e.g. USD (remembered for next runs)")
    p.add_argument("--pay-period", choices=["year", "month", "hour"])
    p.add_argument("--answer", action="append", default=[], help="Scripted answer to a clarifying question (repeatable)")
    p.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    p.add_argument("--plan-decision", help="Scripted plan decision: 'approve' or a change request")
    p.add_argument("--target", type=int, default=RunContext.target_postings, help="Target postings to fetch")
    p.add_argument("--min-postings", type=int, default=RunContext.min_postings, help="'Enough postings' threshold")
    p.add_argument("--batch-size", type=int, default=RunContext.batch_size)
    p.add_argument("--user-id", default="default", help="Whose long-term preferences to use")
    p.add_argument("--out", help="Directory to save brief.json, brief.md and transcript.md")
    p.add_argument("--json", action="store_true", help="Print the brief JSON instead of Markdown")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not (args.request or args.role):
        p.error("give a request, e.g. \"Data Analyst, Bangalore\", or --role/--location")

    req = HiringRequest(role=args.role or "", location=args.location or "", seniority=args.seniority,
                        work_mode=args.work_mode, currency=args.currency, pay_period=args.pay_period)
    ctx = RunContext(user_id=args.user_id, review_plan=args.review_plan or args.plan_decision is not None,
                     target_postings=args.target, min_postings=args.min_postings, batch_size=args.batch_size)
    runner = ScoutRunner(ctx)
    print(f"🔎 Talent Market Scout: {args.request or req.describe()}")
    state = runner.run(req, args.request, on_pause=make_pause_handler(args.answer, args.plan_decision))

    if args.out:
        path = save_outputs(state, runner.events, args.out, title=args.request or req.describe())
        print(f"\n💾 Saved brief.json, brief.md and transcript.md to {path}/")
    print()
    print(json.dumps(json.loads(state["brief"].model_dump_json()), indent=2) if args.json else state["brief_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
