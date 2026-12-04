"""Validate a ticket set stored as two files: <base>_input.jsonl and <base>_labels.jsonl.

Usage: python src/generation/validate_tickets.py data/tickets/synthetic/pilot_20
Exit code 1 if any ERROR is found. WARNINGs need a human look.

Purpose
    Automatic quality gate for a batch of tickets, run after generate_tickets.py (or on a
    hand-written set). It checks that the two files match, that the agent's input file
    contains nothing that could leak the answer, that every label is consistent with the
    runbooks and the rule table, and it flags near-duplicates and text copied from runbooks.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - escalate / ask_info / resolve: the agent's three actions: hand the ticket to a human,
      ask the user one clarifying question, or solve it with a runbook.
    - leak: any field in the input file that would hint at the answer (e.g. the category).

Inputs and outputs
    Reads:  <base>_input.jsonl, <base>_labels.jsonl, data/runbooks/*.yaml.
    Writes: nothing; it prints a summary, WARNING and ERROR lines, and sets the exit code.

Called by / calls
    Called by: you, after each generated batch (see README "Scaling up").
    Calls:     src/generation/ticket_rules.py (rules and constants).

How to run it
    python src/generation/validate_tickets.py data/tickets/synthetic/tickets_seed1_n20
    Example output:
        20 tickets
        expected_action: {'resolve': 11, 'escalate': 6, 'ask_info': 3}
        ...
        WARNING T-S1-0004: body is 230 words
        0 errors, 1 warnings
"""
import glob, json, os, re, sys
from collections import Counter
import yaml

# Make ticket_rules.py (same folder) importable.
sys.path.insert(0, os.path.dirname(__file__))
from ticket_rules import (priority_rule, banned_hits, ESCALATION_REASONS, ACTIONS, INFO_REASONS, multi_user_categories, MULTI_USER_OK,
                          NO_RUNBOOK_CATEGORY, AMBIGUOUS_CATEGORY, OUT_OF_POLICY_CATEGORY, NEEDS_APPROVAL_CATEGORY, USERS_AFFECTED)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INPUT_KEYS = {"ticket_id", "subject", "body"}          # the agent may see ONLY these
# Fields every row of the labels file must have.
LABEL_REQUIRED = ["ticket_id", "true_category", "runbook_id", "expected_action", "escalation_reason",
                  "blocking", "users_affected", "priority", "subject_style", "body_style", "source", "split"]


def shingles(text, n):
    """Return the set of n-word sequences ("shingles") in a text, used to measure overlap.

    Args:
        text: any text.
        n: words per shingle.
    Returns:
        set of strings.
    Example:
        shingles("VPN is down again", 2)  ->  {"vpn is", "is down", "down again"}
    """
    # Lower-case words made of letters, digits and apostrophes; punctuation is dropped.
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def read(path):
    """Read a JSONL file (one JSON object per line), tolerating old non-UTF-8 files.

    Args:
        path: file path.
    Returns:
        list of dicts.
    Example:
        read("x_input.jsonl")  ->  [{"ticket_id": "T-S1-0001", "subject": "...", "body": "..."}]
    """
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Older Windows runs wrote files in the cp1252 code page; read them anyway and say so.
        text = raw.decode("cp1252", errors="replace")
        print(f"NOTE: {os.path.basename(path)} is not UTF-8 (probably written by an older run on Windows). Re-run the generator to rewrite it as UTF-8.")
    # Skip blank lines.
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def main(base):
    """Run every check on one ticket set and exit with 1 if any ERROR was found.

    Args:
        base: path without the "_input.jsonl" / "_labels.jsonl" ending.
    Returns:
        never returns normally; calls sys.exit(0 or 1).
    Example:
        main("data/tickets/synthetic/tickets_seed1_n20")
    """
    # Load all runbooks into a dict: id -> runbook.
    runbooks = {}
    for f in glob.glob(f"{ROOT}/data/runbooks/*.yaml"):
        r = yaml.safe_load(open(f, encoding="utf-8"))
        runbooks[r["id"]] = r
    # Allowed categories: every runbook category plus the special ones.
    cats = {r["category"] for r in runbooks.values()} | {NO_RUNBOOK_CATEGORY, AMBIGUOUS_CATEGORY, OUT_OF_POLICY_CATEGORY, NEEDS_APPROVAL_CATEGORY}
    multi_cats = multi_user_categories(runbooks)
    # Index both files by ticket id so they can be matched up.
    inputs = {t["ticket_id"]: t for t in read(base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in read(base + "_labels.jsonl")}
    errors, warns = [], []
    if not inputs and labels:
        errors.append("the _input file is empty or unreadable but the _labels file has rows; re-run the generator (cached responses make this free)")

    # "^" = symmetric difference: ids found in one file but not the other.
    for tid in sorted(set(inputs) ^ set(labels)):
        errors.append(f"{tid}: present in only one of the two files")

    # --- Checks on the input file (what the agent sees) ---
    for tid, x in inputs.items():
        # Any field beyond ticket_id/subject/body could leak the answer to the agent.
        extra = set(x) - INPUT_KEYS
        if extra:
            errors.append(f"{tid}: input file has extra fields {sorted(extra)} (leak risk)")
        text = (x.get("subject", "") + " " + x.get("body", "")).strip()
        if not text:
            errors.append(f"{tid}: empty subject and body")
        # Urgency words would leak the priority.
        if banned_hits(text):
            errors.append(f"{tid}: priority words in text {banned_hits(text)}")
        n = len(x.get("body", "").split())
        if n > 220:
            warns.append(f"{tid}: body is {n} words")

    # --- Checks on the labels file (the answer key) ---
    for tid, t in labels.items():
        miss = [k for k in LABEL_REQUIRED if k not in t]
        if miss:
            errors.append(f"{tid}: missing label fields {miss}")
            # Later checks need these fields, so skip the rest for this ticket.
            continue
        if t["true_category"] not in cats:
            errors.append(f"{tid}: unknown category {t['true_category']!r}")
        if t["users_affected"] not in USERS_AFFECTED:
            errors.append(f"{tid}: bad users_affected")
        # Look up the labelled runbook (None for tickets without one).
        rb = runbooks.get(t["runbook_id"]) if t["runbook_id"] else None
        if t["runbook_id"] and not rb:
            errors.append(f"{tid}: runbook {t['runbook_id']} not found")
        if rb and rb["category"] != t["true_category"]:
            errors.append(f"{tid}: category does not match runbook")
        # Fields that only ask_info tickets may have.
        info_fields = [t.get("info_reason"), t.get("candidate_runbooks"), t.get("target_runbook_id"), t.get("followup_reply")]
        if t["expected_action"] == "ask_info":
            # ask_info: no runbook chosen yet, no escalation, a valid reason and a real target.
            if t["runbook_id"] is not None:
                errors.append(f"{tid}: ask_info ticket must not have a runbook_id")
            if t["escalation_reason"] is not None:
                errors.append(f"{tid}: ask_info ticket has an escalation reason")
            if t.get("info_reason") not in INFO_REASONS:
                errors.append(f"{tid}: bad info_reason {t.get('info_reason')!r}")
            # The target is what the ticket turns out to be after the user's reply; it must
            # be solvable, or asking a question would be pointless.
            tgt = runbooks.get(t.get("target_runbook_id"))
            if not tgt or not tgt["auto_resolvable"]:
                errors.append(f"{tid}: target_runbook_id must be an auto-resolvable runbook")
            cands = t.get("candidate_runbooks") or []
            # Ambiguous tickets must list at least two candidate runbooks, including the target.
            if t.get("info_reason") == "ambiguous_between_runbooks":
                if len(cands) < 2 or t.get("target_runbook_id") not in cands:
                    errors.append(f"{tid}: candidates must have 2+ runbooks including the target")
                if any(c not in runbooks for c in cands):
                    errors.append(f"{tid}: unknown runbook in candidates")
            if not t.get("followup_reply"):
                warns.append(f"{tid}: no follow-up reply stored")
            elif banned_hits(t["followup_reply"]):
                errors.append(f"{tid}: priority words in follow-up reply")
        elif any(info_fields):
            errors.append(f"{tid}: info fields set on a non-ask_info ticket")
        if t["expected_action"] == "resolve":
            # resolve: no escalation reason, and the runbook must allow automatic fixing.
            if t["escalation_reason"] is not None:
                errors.append(f"{tid}: resolve ticket has an escalation reason")
            if not rb or not rb["auto_resolvable"]:
                errors.append(f"{tid}: resolve needs an auto-resolvable runbook")
        elif t["expected_action"] == "escalate":
            if t["escalation_reason"] not in ESCALATION_REASONS:
                errors.append(f"{tid}: bad escalation reason {t['escalation_reason']!r}")
            if t["escalation_reason"] == "runbook_always_escalate" and rb and rb["auto_resolvable"]:
                errors.append(f"{tid}: always-escalate reason on an auto-resolvable runbook")
        elif t["expected_action"] != "ask_info":
            errors.append(f"{tid}: expected_action must be one of {sorted(ACTIONS)}")
        # A resolve/ask_info ticket with several users affected, in a category whose runbooks
        # escalate on multi-user impact, has a self-contradicting label.
        if t["expected_action"] in ("resolve", "ask_info") and t["users_affected"] != "one":
            tcats = set()
            if rb:
                tcats = {rb["category"]}
            elif t.get("target_runbook_id") in runbooks:
                tcats = {runbooks[c]["category"] for c in (t.get("candidate_runbooks") or [t["target_runbook_id"]]) if c in runbooks}
            if (tcats & multi_cats) and not (rb and rb["id"] in MULTI_USER_OK):
                errors.append(f"{tid}: label conflict: multi-user impact on a category where several affected users means escalate")
        # Optional field: other actions a reviewer accepted as also correct.
        # Example: {"expected_action": "ask_info", "acceptable_actions": ["ask_info", "escalate"]}
        acc = t.get("acceptable_actions")
        if acc is not None and (not isinstance(acc, list) or t["expected_action"] not in acc or not set(acc) <= ACTIONS):
            errors.append(f"{tid}: acceptable_actions must be a list of valid actions that includes expected_action")
        # Priority must equal the rule table result; it is never set by hand.
        if t["priority"] != priority_rule(t["true_category"], t["blocking"], t["users_affected"]):
            errors.append(f"{tid}: priority does not follow the rule table")
        # Cross-checks between the label and the actual ticket text.
        x = inputs.get(tid)
        if x:
            if t["body_style"] == "empty" and x["body"]:
                errors.append(f"{tid}: body_style is empty but body has text")
            if t["subject_style"] == "empty" and x["subject"]:
                errors.append(f"{tid}: subject_style is empty but subject has text")
            if not x["body"] and not x["subject"]:
                pass
            if t["expected_action"] == "resolve" and t["subject_style"] in ("empty", "generic") and len(x["body"].split()) < 4:
                warns.append(f"{tid}: resolve ticket may be unidentifiable (generic subject, tiny body)")
            # A ticket that repeats 5 words in a row from the runbook steps makes retrieval
            # unrealistically easy. Example overlap: "open the vpn client and".
            if rb:
                steps = " ".join(rb["steps"])
                overlap = shingles(x["subject"] + " " + x["body"], 5) & shingles(steps, 5)
                if overlap:
                    warns.append(f"{tid}: copies runbook step wording {sorted(overlap)[:2]}")

    # --- Near-duplicate check across all tickets ---
    # Jaccard similarity of 3-word shingles: shared / total. Above 0.6 = suspiciously similar.
    # This compares every pair, so it gets slow for very large sets (n*n/2 pairs).
    ids = list(inputs)
    sh = [(i, shingles(inputs[i]["subject"] + " " + inputs[i]["body"], 3)) for i in ids]
    for a in range(len(sh)):
        for b in range(a + 1, len(sh)):
            x, y = sh[a][1], sh[b][1]
            if x and y and len(x & y) / len(x | y) > 0.6:
                warns.append(f"{sh[a][0]} and {sh[b][0]} look like near duplicates")

    # --- Summary ---
    L = list(labels.values())
    print(f"{len(inputs)} tickets")
    for k in ["expected_action", "escalation_reason", "info_reason", "priority", "subject_style", "body_style", "true_category"]:
        print(f"{k}:", dict(Counter(t.get(k) for t in L)))
    for w in warns:
        print("WARNING", w)
    for e in errors:
        print("ERROR", e)
    print(f"{len(errors)} errors, {len(warns)} warnings")
    # Exit code 1 lets scripts stop automatically when a batch has errors.
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main(sys.argv[1])
