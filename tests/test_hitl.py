"""Plain tests for src/app/hitl.py (no pytest needed).  Run from the project root:  python tests/test_hitl.py"""
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src", "app"), os.path.join(ROOT, "src", "agent")]
import hitl                      # noqa: E402
from tools import ToolEnv        # noqa: E402

env = ToolEnv(os.path.join(ROOT, "data", "taxonomy", "actions.yaml"))


def dec(action, tools=(), rid="RB-HW-01"):
    """Build a minimal decision dict for the tests."""
    return dict(action=action, why="x", runbook_id=rid, tool_calls=[dict(tool=t, args={}) for t in tools])


def test_combine():
    """combine_ticket appends answered questions and replies only, never unanswered ones."""
    r = [dict(question="Which app?", reply="Outlook"), dict(question="since when?", reply=None)]
    out = hitl.combine_ticket("s", "b", r)
    assert out["subject"] == "s" and out["body"].startswith("b")
    assert "Question from the service desk: Which app?" in out["body"] and "Reply from the user: Outlook" in out["body"]
    assert "since when" not in out["body"]


def test_approval_tools_and_rows():
    """Only tools that require approval wait, and their status follows approved or rejected."""
    d = dec("resolve", ["send_instructions", "create_hardware_request"])
    assert hitl.approval_tools(d, env) == ["create_hardware_request"]
    assert hitl.approval_tools(dec("escalate", ["create_hardware_request"]), env) == []
    st = {r["tool"]: r["status"] for r in hitl.tool_rows(d, env, {})}
    assert st["send_instructions"].startswith("done") and st["create_hardware_request"] == "waiting for approval"
    st = {r["tool"]: r["status"] for r in hitl.tool_rows(d, env, {"create_hardware_request": "approved"})}
    assert st["create_hardware_request"].startswith("done after approval")
    st = {r["tool"]: r["status"] for r in hitl.tool_rows(d, env, {"create_hardware_request": "rejected"})}
    assert st["create_hardware_request"].startswith("rejected")


def test_outcome():
    """outcome() returns the right code for escalate, ask_info, round limit, approval and rejection."""
    assert hitl.outcome(dec("escalate"), env, {}, 1)[0] == "escalated"
    assert hitl.outcome(dec("ask_info"), env, {}, 1)[0] == "waiting_user"
    assert hitl.outcome(dec("ask_info"), env, {}, hitl.MAX_ROUNDS)[0] == "escalated_too_many_questions"
    assert hitl.outcome(dec("resolve", ["send_instructions"]), env, {}, 1)[0] == "resolved"
    d = dec("resolve", ["create_hardware_request"])
    assert hitl.outcome(d, env, {}, 1)[0] == "waiting_approval"
    assert hitl.outcome(d, env, {"create_hardware_request": "approved"}, 1)[0] == "resolved"
    assert hitl.outcome(d, env, {"create_hardware_request": "rejected"}, 1)[0] == "approval_rejected"


def test_queue_item():
    """Only escalations are queued, with the runbook owner or the default 'Service desk'."""
    rbs = {"RB-HW-01": {"owner": "Hardware"}}
    rec = {"agent_out": {"resolution_confidence": 80, "draft_steps": ["a"]}}
    q = hitl.queue_item("c1", "escalated", dec("escalate"), rec, rbs, "s", "b")
    assert q["owner"] == "Hardware" and q["status"] == "open" and q["draft_steps"] == ["a"]
    assert hitl.queue_item("c1", "resolved", dec("resolve"), rec, rbs, "s", "b") is None
    q = hitl.queue_item("c1", "escalated", dec("escalate", rid=None), rec, rbs, "s", "b")
    assert q["owner"] == "Service desk"


def test_audit():
    """The audit log appends, reads back, keeps non-ASCII text and never raises on a bad path."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "sub", "log.jsonl")
        assert hitl.audit("a", path=p, x=1) and hitl.audit("b", path=p, y="é")
        rows = hitl.read_audit(path=p)
        assert [r["event"] for r in rows] == ["a", "b"] and rows[1]["y"] == "é" and rows[0]["ts"].endswith("Z")
        assert hitl.read_audit(path=os.path.join(d, "none.jsonl")) == []
        assert hitl.audit("c", path=d) is False        # a directory cannot be written: no exception, returns False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
