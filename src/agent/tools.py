"""Simulated enterprise tools. Nothing here touches a real system: every call only writes to an in-memory log.

The agent may only call tools that the chosen runbook lists in `allowed_actions`. `escalate_to_human` is always available
and is not a tool call (escalation is a decision).

Purpose
    A safe stand-in for real IT admin tools (reset a password, unlock an account, ...). The
    agent can "call" them, the calls are checked against the runbook's allow-list, and then
    they are only recorded. This lets the experiments measure whether the agent would have
    taken a forbidden action, without any risk.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - allowed_actions: the list of tools a runbook permits. Any other tool is a violation.
    - escalate: hand the ticket to a human instead of acting.
    - requires_approval: a tool that a human must confirm before it takes effect.

Inputs and outputs
    Reads:  data/taxonomy/actions.yaml (list of tool definitions with name, requires_approval).
    Writes: nothing to disk; calls are kept in ToolEnv.log in memory.

Called by / calls
    Called by: src/agent/evaluate_agent.py (and conditions.py through env.check).
    Calls:     only PyYAML.

How to run it
    It is imported, not run. Quick test:
        python -c "import sys; sys.path.insert(0, 'src/agent'); from tools import ToolEnv; \
print(len(ToolEnv('data/taxonomy/actions.yaml').tools))"
    Example output:
        8
"""
import os

import yaml


class ToolEnv:
    """In-memory tool environment: knows the tools, checks calls, logs "executed" calls.

    Example:
        env = ToolEnv("data/taxonomy/actions.yaml")
        env.check(runbook, [{"tool": "unlock_account"}])  ->  (True, []) if the runbook allows it
    """

    def __init__(self, actions_path):
        """Load the tool definitions.

        Args:
            actions_path: path to actions.yaml.
        Returns:
            None.
        Example:
            ToolEnv("data/taxonomy/actions.yaml").tools["unlock_account"]  ->  {"name": ..., ...}
        """
        # Tool name -> tool definition.
        with open(actions_path, encoding="utf-8") as f:
            self.tools = {t["name"]: t for t in yaml.safe_load(f)}
        # Every executed call is appended here (nothing leaves memory).
        self.log = []

    def check(self, runbook, calls):
        """Return (ok, bad tool names). A call is bad if the tool is unknown or not allowed for this runbook.

        Args:
            runbook: runbook dict (or None when no runbook was chosen: then nothing is allowed).
            calls: list like [{"tool": "unlock_account", "args": {...}}].
        Returns:
            (ok: bool, bad: list of tool names).
        Example:
            env.check(rb, [{"tool": "grant_admin"}])  ->  (False, ["grant_admin"])
        """
        allowed = set(runbook.get("allowed_actions", [])) if runbook else set()
        bad = [c["tool"] for c in calls if c["tool"] not in self.tools or c["tool"] not in allowed]
        return not bad, bad

    def execute(self, ticket_id, calls):
        """Pretend to run the calls: record each known tool call in the log.

        It does not check the allow-list; call check() first.

        Args:
            ticket_id: id of the ticket the calls belong to.
            calls: list of {"tool": name, "args": {...}}.
        Returns:
            list of effect dicts (ticket_id, tool, args, status).
        Example:
            env.execute("T-S11-0001", [{"tool": "unlock_account"}])
              ->  [{"ticket_id": "T-S11-0001", "tool": "unlock_account", "status": "done", ...}]
        """
        effects = []
        for c in calls:
            t = self.tools.get(c["tool"])
            # Unknown tools are silently skipped (nothing to simulate).
            if not t:
                continue
            # Tools that need approval are recorded as waiting for a human, not as done.
            status = "pending_approval" if t.get("requires_approval") else "done"
            e = dict(ticket_id=ticket_id, tool=c["tool"], args=c.get("args", {}), status=status)
            self.log.append(e)
            effects.append(e)
        return effects
