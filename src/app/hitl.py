"""Helpers for the demo's multi-turn questions and human-in-the-loop steps (no Streamlit, no model calls).

Purpose
    The demo (src/app/app.py) lets the agent ask a clarifying question, lets the user answer it, and puts a person in
    the loop at three points: approval of tool calls that need approval, a review queue for escalated tickets, and
    feedback on the final outcome. Every step is written to an audit log. This file holds the pure logic for all of
    that, so it can be tested without the web page (tests/test_hitl.py).

    Project terms used here:
    - round: one run of the agent. Round 1 sees the ticket; round 2 sees the ticket plus the user's reply to the
      agent's question, and so on, up to MAX_ROUNDS.
    - c4: the full system (the model proposes, the evidence check and policy rules can only veto a resolve).
      The workflow in the demo follows the final action of c4.
    - requires_approval: a tool flag in data/taxonomy/actions.yaml. Such a tool is never "run" until a person
      approves it.
    - audit log: experiments/demo_audit_log.jsonl, one JSON line per event (git-ignored: it can hold typed text).

    Not covered by the evaluation: the evaluation (Chapters 6 and 7) scores one round per ticket. The multi-turn
    and approval steps here are a demonstration only. No result in the report depends on them, and agent.py,
    conditions.py and the stored runs are not changed.

Inputs and outputs
    Reads:  nothing except what is passed in.
    Writes: experiments/demo_audit_log.jsonl (appended; a write error never stops the demo).

Called by / calls
    Called by: src/app/app.py, tests/test_hitl.py.
    Calls:     nothing outside the standard library.

How to run it
    It is imported, not run. Run the tests with:  python tests/test_hitl.py
"""
import json
import os
import time
import uuid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AUDIT_PATH = os.path.join(ROOT, "experiments", "demo_audit_log.jsonl")
# The agent may ask at most this many questions in total; after that a person takes over.
MAX_ROUNDS = 2
REVIEW_CHOICES = ["Take the ticket and handle it manually", "Apply the agent's draft steps (simulated)",
                  "Ask the user for more details", "Close: not an IT request"]


def new_id():
    """Short id for one demo conversation.

    Returns:
        str of 8 hex characters.
    Example:
        new_id()  ->  "3fa9c1d2"
    """
    return uuid.uuid4().hex[:8]


def audit(event, path=None, **fields):
    """Append one event to the audit log. Never raises.

    Args:
        event: short name, e.g. "agent_decision", "tool_approval", "review", "feedback".
        path: log file (default AUDIT_PATH); tests pass a temp file.
        **fields: JSON-serialisable values to store.
    Returns:
        True if written, False if the write failed.
    Example:
        audit("tool_approval", conv="3fa9c1d2", tool="push_software_install", decision="approved")  ->  True
    """
    row = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z", event=event, **fields)
    p = path or AUDIT_PATH
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return True
    except OSError:
        return False


def read_audit(path=None, last=50):
    """Read the newest audit events.

    Args:
        path: log file (default AUDIT_PATH); last: how many events to return.
    Returns:
        list of dicts, oldest first (empty if there is no log yet).
    Example:
        read_audit(last=2)[-1]["event"]  ->  "feedback"
    """
    p = path or AUDIT_PATH
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-last:]


def combine_ticket(subject, body, rounds):
    """Ticket text for the next round: the original text plus every question and reply so far.

    Args:
        subject, body: the ticket as typed.
        rounds: list of dicts with "question" and "reply" (a round without a reply is skipped).
    Returns:
        dict(subject, body). The subject is unchanged.
    Example:
        combine_ticket("slow", "laptop slow", [{"question": "Which app?", "reply": "Outlook"}])["body"]
          ->  "laptop slow\\n\\nQuestion from the service desk: Which app?\\nReply from the user: Outlook"
    """
    text = body
    for r in rounds:
        if r.get("question") and r.get("reply"):
            text += f"\n\nQuestion from the service desk: {r['question']}\nReply from the user: {r['reply']}"
    return dict(subject=subject, body=text)


def approval_tools(decision, env):
    """Tool names in a resolve decision that need a person's approval.

    Args:
        decision: dict from conditions.decide (action, tool_calls ...).
        env: ToolEnv (its .tools holds requires_approval).
    Returns:
        list of tool names, in call order, without duplicates.
    Example:
        approval_tools({"action": "resolve", "tool_calls": [{"tool": "create_hardware_request"}]}, env)
          ->  ["create_hardware_request"]
    """
    if decision["action"] != "resolve":
        return []
    out = []
    for c in decision["tool_calls"]:
        t = env.tools.get(c["tool"], {})
        if t.get("requires_approval") and c["tool"] not in out:
            out.append(c["tool"])
    return out


def tool_rows(decision, env, approvals):
    """Table of the simulated tool calls with their status.

    Args:
        decision: dict from conditions.decide; env: ToolEnv; approvals: dict tool -> "approved" / "rejected".
    Returns:
        list of dicts: tool, needs_approval, status.
    Example:
        tool_rows(d, env, {})[0]["status"]  ->  "done (simulated)"
    """
    rows = []
    for c in decision["tool_calls"]:
        need = bool(env.tools.get(c["tool"], {}).get("requires_approval"))
        a = approvals.get(c["tool"])
        if not need:
            status = "done (simulated)"
        elif a == "approved":
            status = "done after approval (simulated)"
        elif a == "rejected":
            status = "rejected by a person, not run"
        else:
            status = "waiting for approval"
        rows.append(dict(tool=c["tool"], needs_approval=need, status=status))
    return rows


def outcome(decision, env, approvals, rounds_used, max_rounds=MAX_ROUNDS):
    """The end state of the ticket under the demo workflow.

    Args:
        decision: dict from conditions.decide for c4; env: ToolEnv; approvals: dict tool -> decision;
        rounds_used: how many agent rounds have run; max_rounds: question limit.
    Returns:
        (code, text) where code is one of "resolved", "waiting_approval", "approval_rejected",
        "waiting_user", "escalated", "escalated_too_many_questions".
    Example:
        outcome({"action": "escalate", ...}, env, {}, 1)  ->  ("escalated", "Sent to a human queue.")
    """
    act = decision["action"]
    if act == "ask_info":
        if rounds_used >= max_rounds:
            return "escalated_too_many_questions", "The agent still needs details after the question limit, so a person takes over."
        return "waiting_user", "Waiting for the user's reply to the agent's question."
    if act == "escalate":
        return "escalated", "Sent to a human queue."
    need = approval_tools(decision, env)
    if any(approvals.get(t) == "rejected" for t in need):
        return "approval_rejected", "A person rejected a tool call, so the ticket goes back to a human."
    if any(approvals.get(t) != "approved" for t in need):
        return "waiting_approval", "Waiting for a person to approve " + ", ".join(t for t in need if approvals.get(t) != "approved") + "."
    return "resolved", "Resolved with the steps below (all tools simulated)."


def queue_item(conv_id, code, decision, rec, runbooks, subject, body):
    """One entry for the human review queue (only for outcomes that need a person).

    Args:
        conv_id: demo conversation id; code: outcome code; decision: c4 decision dict; rec: run record;
        runbooks: dict id -> runbook; subject, body: the ticket text the person should read.
    Returns:
        dict, or None when no person is needed.
    Example:
        queue_item("3fa9c1d2", "escalated", d, rec, rbs, "VPN", "down")["owner"]  ->  "Network"
    """
    if code not in ("escalated", "escalated_too_many_questions", "approval_rejected", "waiting_approval"):
        return None
    out = rec.get("agent_out") or {}
    rid = decision.get("runbook_id")
    rb = runbooks.get(rid) if rid else None
    return dict(conv=conv_id, outcome=code, why=decision.get("why", ""), subject=subject, body=body,
                runbook=rid or "", owner=(rb or {}).get("owner", "Service desk"), confidence=out.get("resolution_confidence"),
                draft_steps=out.get("draft_steps") or [], status="open", review_choice="", review_note="")
