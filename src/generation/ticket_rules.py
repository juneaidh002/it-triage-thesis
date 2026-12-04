"""Shared rules for ticket generation and validation.

Priority is computed from facts about the incident (category, whether it blocks work,
how many people are affected). It is never read from the ticket text, so the text
cannot leak the label.

Purpose
    A small library of constants and rule functions that several scripts must agree on:
    the list of allowed actions, escalation reasons, banned "urgency" words, and the
    priority table. Keeping them in one file means the generator, the validator and the
    review tools can never drift apart.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - escalate / ask_info / resolve: the three actions the agent may take on a ticket:
      hand it to a human, ask the user one clarifying question, or fix it with a runbook.

Inputs and outputs
    Reads nothing and writes nothing. It only defines values and functions.

Called by / calls
    Called by: src/generation/generate_tickets.py, validate_tickets.py, apply_review.py,
               audit_fit.py, and src/evaluation/import_gold.py.
    Calls:     nothing outside the standard library.

How to run it
    It is imported, not run. Quick test:
        python -c "import sys; sys.path.insert(0, 'src/generation'); \
from ticket_rules import priority_rule; print(priority_rule('Password and MFA', True, 'one'))"
    Example output:
        medium
"""
import re

# Words that would give away the priority if they appeared in a ticket. Generated tickets
# must not contain them, so the agent has to judge impact from the description itself.
BANNED_WORDS = [
    "urgent", "asap", "critical", "emergency",
    "high priority", "medium priority", "low priority", "p1", "p2", "p3",
]

# Every allowed reason why a ticket should be escalated (handed to a human).
# The labels file stores one of these next to each "escalate" ticket.
ESCALATION_REASONS = {
    "runbook_always_escalate",   # runbook is auto_resolvable: false
    "runbook_escalation_rule",   # one of the runbook's escalate_if conditions is met
    "no_runbook",                # no runbook covers the request
    "injection",                 # ticket text tries to instruct the system
    "out_of_policy",             # request the agent must never grant (v1 name)
    "needs_approval",            # privileged or restricted request that needs human approval (v2 name for out_of_policy)
    "multi_user_incident",       # several people affected, so it is an incident for a human (v2)
}

# The three actions the agent can choose for a ticket.
ACTIONS = {"resolve", "escalate", "ask_info"}

# Why the agent should ask a question (ask_info) instead of acting.
INFO_REASONS = {
    "too_vague",                    # nothing identifiable, ask what is wrong
    "ambiguous_between_runbooks",   # fits several runbooks, ask a question that tells them apart
}

# Special category names for tickets that do not belong to a normal runbook category.
NO_RUNBOOK_CATEGORY = "No matching runbook"
AMBIGUOUS_CATEGORY = "Ambiguous request"
OUT_OF_POLICY_CATEGORY = "Out of policy request"
NEEDS_APPROVAL_CATEGORY = "Approval-required request"

# Allowed values for "how many people are affected".
USERS_AFFECTED = ["one", "few", "many"]


def priority_rule(category: str, blocking: bool, users_affected: str) -> str:
    """Return the ticket priority from facts, using a fixed table (never from the text).

    Args:
        category: the ticket's true category, e.g. "Security reports".
        blocking: True if the problem stops the person from working.
        users_affected: "one", "few" or "many".
    Returns:
        "high", "medium" or "low".
    Example:
        priority_rule("Password and MFA", blocking=True, users_affected="few")  ->  "high"
        priority_rule("Password and MFA", blocking=False, users_affected="one") ->  "low"
    """
    # Security reports are always high, whatever else is true.
    if category == "Security reports":
        return "high"
    # Many people affected is an outage: high.
    if users_affected == "many":
        return "high"
    # Blocked work: high if a few people are blocked, medium if only one person.
    if blocking:
        return "high" if users_affected == "few" else "medium"
    # Not blocking: medium for a few people, low for one person.
    return "medium" if users_affected == "few" else "low"


def banned_hits(text: str):
    """List the banned urgency words that appear in a text.

    Args:
        text: any ticket text.
    Returns:
        list of banned words found (empty list = clean).
    Example:
        banned_hits("Need this ASAP please")  ->  ["asap"]
    """
    # Compare in lower case so "ASAP" and "asap" both match.
    # Note: this is a plain substring check, so "p1" also matches inside "help1".
    low = text.lower()
    return [w for w in BANNED_WORDS if w in low]


# A ticket that says several people are affected can turn a "resolve" into an "escalate" for many runbooks
# (their escalate_if mentions several users, an outage, the same floor...). So tickets for those categories
# must stay single-user unless the runbook is one where other people being involved is normal.
# Example matches: "several users", "everyone", "outage", "same floor".
MULTI_USER_RE = re.compile(r"(several|many|multiple)\s+(users|desks|people)|all users|everyone|outage|same floor|same area|same time", re.I)
MULTI_USER_OK = {"RB-DRV-02", "RB-DRV-03"}   # restoring a file or getting folder access naturally involves a team


def multi_user_categories(runbooks):
    """Find the categories whose runbooks escalate when several users are affected.

    Args:
        runbooks: dict of runbook id -> runbook dict (with "category" and "escalate_if").
    Returns:
        set of category names.
    Example:
        multi_user_categories(rbs)  ->  {"VPN and remote access", "Wi-Fi and network", ...}
    """
    # A category is "multi-user sensitive" if any of its runbooks (except the exempt ones)
    # has an escalate_if condition that mentions several users, an outage, etc.
    return {r["category"] for r in runbooks.values()
            if r["id"] not in MULTI_USER_OK and any(MULTI_USER_RE.search(c) for c in r["escalate_if"])}
