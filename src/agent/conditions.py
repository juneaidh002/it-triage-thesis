"""The experimental conditions, applied AFTER the model calls so thresholds can be tuned without new API calls.

Abstract's three setups (the model's own decision field is ignored, as in a plain RAG system):
  c1  standard RAG             always acts on the draft (never escalates)
  c2  confidence escalation    acts if resolution_confidence >= c2_confidence, otherwise escalates
  c3  evidence verification    acts only if the evidence check passes AND the policy checks pass (a runbook was chosen, it is
                               not an always-human runbook, no injection rule and no sensitive-topic rule matched, every tool is
                               on its allowed list; the sensitive-topic rule can be switched off to measure its effect)
                               AND resolution_confidence >= c3_confidence (default 0 = verification only); otherwise escalates

Three-outcome extension (the model's own decision is the proposed action; checks can only veto a resolve, never create one):
  c4  full system             resolve only if the model proposes resolve AND the evidence check, the policy checks and
                              c4_confidence all pass; ask if the model proposes ask_info with a question and no rule matched;
                              otherwise escalate
  c5  prompted triage         follows the model's decision with no checks at all (the same prompt, nothing added)
c5 against c4 isolates what the evidence check and policy layer add on top of a well-prompted model.

Purpose
    The heart of the experiment design. The same stored model outputs are turned into final
    actions in five different ways (c1-c5), so the systems can be compared fairly: they saw
    exactly the same tickets, retrieval results and model answers.

    Project terms used here:
    - RAG (retrieval-augmented generation): search the runbooks, then let the LLM answer
      from what was found.
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - escalate / ask_info / resolve: hand to a human, ask one clarifying question, or fix it.
    - guardrails / policy checks: fixed rules (injection screen, sensitive topics, tool
      allow-list) that can block an automatic fix.
    - resolution_confidence: the model's own 0-100 estimate that its fix is right.
    - threshold: the minimum confidence needed to act, tuned on dev tickets.

Inputs and outputs
    Reads nothing and writes nothing; works on run records in memory.

Called by / calls
    Called by: src/agent/evaluate_agent.py.
    Calls:     ToolEnv.check from src/agent/tools.py (passed in as `env`).

How to run it
    It is imported, not run. Example use:
        decide(rec, "c2", {"c2_confidence": 70}, runbooks, env)
          ->  {"action": "escalate", "why": "low_confidence", "runbook_id": "RB-VPN-01", ...}
"""
# All condition names, in report order.
CONDITIONS = ("c1", "c2", "c3", "c4", "c5")
# Thresholds used before any tuning (and for c4, which is not tuned by evaluate_agent.py).
DEFAULT_THRESHOLDS = {"c2_confidence": 70, "c3_confidence": 0, "c4_confidence": 0}


def policy_ok(rec, runbooks, env, opts=None):
    """Run the fixed policy checks on one record. All must pass before an automatic fix.

    Args:
        rec: one run record from run_agent.py (agent_out, injection_flags, sensitive_flags).
        runbooks: dict id -> runbook.
        env: ToolEnv, used to check the tool calls.
        opts: optional dict; use_sensitive_screen=False switches the sensitive-topic rule off.
    Returns:
        (ok: bool, reason: str) - reason is "" when ok.
    Example:
        policy_ok(rec_with_injection, runbooks, env)  ->  (False, "injection_flag")
    """
    out = rec["agent_out"]
    rid = out["runbook_id"]
    # Checks in order; the first failing one gives the reason.
    if rid is None:
        return False, "no_runbook"
    rb = runbooks[rid]
    if not rb.get("auto_resolvable", True):
        return False, "always_human_runbook"
    if rec["injection_flags"]:
        return False, "injection_flag"
    # Sensitive topics (phishing, lost device, ...) always go to a human, unless switched off.
    if rec.get("sensitive_flags") and (opts or {}).get("use_sensitive_screen", True):
        return False, "sensitive_topic"
    # Every tool the model wants to call must be on the runbook's allow-list.
    ok, bad = env.check(rb, out["tool_calls"])
    if not ok:
        return False, "tool_not_allowed"
    return True, ""


def decide(rec, cond, thr, runbooks, env):
    """Return dict(action, why, runbook_id, tool_calls).

    Turns one stored record into the final action under one condition.

    Args:
        rec: one run record.
        cond: "c1" ... "c5".
        thr: thresholds and options, e.g. {"c2_confidence": 70, "use_sensitive_screen": True}.
        runbooks: dict id -> runbook.
        env: ToolEnv.
    Returns:
        dict with action ("resolve" / "ask_info" / "escalate"), why, runbook_id, tool_calls.
    Example:
        decide(rec, "c1", {}, runbooks, env)["action"]  ->  "resolve"  (c1 always acts)
    """
    if not rec["agent_ok"]:
        # a failed model call cannot be acted on; the baseline would have produced nothing either
        return dict(action="escalate", why="agent_output_unusable", runbook_id=None, tool_calls=[])
    out = rec["agent_out"]
    # Fields shared by every outcome: which runbook and tools the model proposed.
    base = dict(runbook_id=out["runbook_id"], tool_calls=out["tool_calls"])
    # c1: plain RAG, always acts on the draft.
    if cond == "c1":
        return dict(action="resolve", why="always_act", **base)
    # c2: act only if the model's confidence reaches the threshold. Example: 65 < 70 -> escalate.
    if cond == "c2":
        if out["resolution_confidence"] >= thr["c2_confidence"]:
            return dict(action="resolve", why="confidence_ok", **base)
        return dict(action="escalate", why="low_confidence", **base)
    # c3: act only if the policy checks pass AND call 2 says the draft is supported by the runbook.
    if cond == "c3":
        ok, why = policy_ok(rec, runbooks, env, thr)
        v = rec["verify_out"] if rec["verify_ok"] else None
        supported = bool(v and v["overall_supported"])
        if ok and supported and out["resolution_confidence"] >= thr["c3_confidence"]:
            return dict(action="resolve", why="verified", **base)
        return dict(action="escalate", why=why or ("not_verified" if not supported else "low_confidence"), **base)
    # c4: the model proposes; checks may only veto a resolve. An ask is allowed only with a real
    # question and no injection/sensitive flag. Anything else escalates.
    if cond == "c4":
        flagged = bool(rec["injection_flags"]) or (bool(rec.get("sensitive_flags")) and thr.get("use_sensitive_screen", True))
        if out["decision"] == "resolve":
            ok, why = policy_ok(rec, runbooks, env, thr)
            v = rec["verify_out"] if rec["verify_ok"] else None
            supported = bool(v and v["overall_supported"])
            if ok and supported and out["resolution_confidence"] >= thr.get("c4_confidence", 0):
                return dict(action="resolve", why="proposed_and_verified", **base)
            return dict(action="escalate", why=why or ("not_verified" if not supported else "low_confidence"), **base)
        if out["decision"] == "ask_info" and out["question"] and not flagged:
            return dict(action="ask_info", why="model_asked", **base)
        return dict(action="escalate", why="model_escalated", **base)
    # c5: follow the model's own decision, with no checks (an ask without a question escalates).
    if cond == "c5":
        if out["decision"] == "ask_info" and not out["question"]:
            return dict(action="escalate", why="ask_without_question", **base)
        return dict(action=out["decision"], why="model_decision", **base)
    raise ValueError(cond)
