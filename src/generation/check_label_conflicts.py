"""Flag benchmark tickets whose label may conflict with their own runbook (blind to the agent; the data is not changed).

  python src/generation/check_label_conflicts.py data/tickets/synthetic/final_v4 --splits dev
  python src/generation/check_label_conflicts.py data/tickets/synthetic/final_v4 --splits dev,test     # before the test run

Purpose
    The v4 audit checked runbook fit only. Two kinds of label problems were seen when reading the dev errors:
    1. resolve tickets whose text already meets an escalation condition of their own runbook (or lacks something
       the runbook needs), so the right action is arguably not "resolve";
    2. ask_info tickets that are not really ambiguous (the audit judge could already name the runbook).
    This script lists such tickets in a separate file. It never edits the tickets or labels, and it never reads any
    agent output, so it can be run on dev and test without touching the "tune on dev only" rule.

    Project terms used here:
    - escalate_if: the runbook's list of "escalate to a human if" conditions.
    - pre_checks: what the runbook needs to know before it can be followed (for example "Business reason is stated").
    - judge: the model in configs/models.yaml (role: judge); it sees only the ticket text and its labelled runbook.

Inputs and outputs
    Reads:  <base>_input.jsonl, <base>_labels.jsonl, data/runbooks/*.yaml, configs/models.yaml.
    Writes: <base>_conflicts_<split>.jsonl (one row per resolve or ask_info ticket of that split),
            <base>_conflicts_review_<split>.csv (only the flagged tickets, for a quick manual look).
            One pair of files per split (dev, test), so running one split never replaces the other's files.

How it works
    resolve tickets: ONE judge call each. The judge gets the labelled runbook (applies_when, pre_checks, escalate_if)
        and the ticket, and must quote the ticket words that meet a condition. A flag (resolve_condition_met) is kept
        only if the quote really occurs in the ticket text (checked here, so an invented quote is ignored).
    ask_info tickets: no new calls. The flag comes from the audit note already stored in the labels
        (judge already pinned the target / not vague enough / leans to a different runbook).

Rate limits
    Every call is cached, so a stopped run continues where it stopped. Real calls count against the daily budget
    of the judge role (see max_requests_per_day in configs/models.yaml).
"""
import argparse, csv, glob, json, os, re, sys
from collections import Counter
import yaml

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.llm import load_models, cached_call

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SYSTEM = ("You check IT support tickets against one runbook. You are given the runbook's 'applies when', its 'needs' list and its "
          "'escalate to a human if' conditions, and one ticket. Use only the ticket text and these lists. "
          "A condition is met only if the ticket itself states or clearly shows it; do not guess and do not assume. "
          "If a condition is met, quote the exact words of the ticket that show it. "
          "Also say whether the ticket lacks something that the 'needs' list says must be known. "
          'Reply with JSON only: {"escalation_met": true or false, "condition": "the condition text or null", '
          '"quote": "exact words from the ticket or null", "missing_need": "the need that is not stated or null"}')


def read(path):
    """Read a JSONL file into a list of dicts (falls back to cp1252 for old Windows files).

    Args:
        path: file path.
    Returns:
        list of dicts.
    Example:
        read("x_labels.jsonl")[0]["expected_action"]  ->  "resolve"
    """
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def norm(s):
    """Lower-case a text, unify quotes and collapse spaces, so a quote can be matched inside a ticket.

    Args:
        s: text.
    Returns:
        normalised text.
    Example:
        norm("It’s  HERE")  ->  "it's here"
    """
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def parse(t):
    """Parse the judge's JSON answer.

    Args:
        t: answer text, possibly inside ```json fences.
    Returns:
        dict with escalation_met, condition, quote, missing_need.
    Example:
        parse('{"escalation_met": false, "condition": null, "quote": null, "missing_need": null}')["escalation_met"]  ->  False
    """
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    d = json.loads(m.group(0) if m else t)
    if "escalation_met" not in d:
        raise ValueError("answer has no escalation_met")
    return d


def runbook_text(rb):
    """Format the parts of a runbook that the judge needs.

    Args:
        rb: runbook dict.
    Returns:
        text block.
    Example:
        runbook_text(rb)  ->  "Runbook RB-PWD-01: Forgotten password\nApplies when: ...\nNeeds: ...\nEscalate to a human if:\n- ..."
    """
    needs = "\n".join(f"- {x}" for x in (rb.get("pre_checks") or [])) or "- (nothing listed)"
    esc = "\n".join(f"- {x}" for x in (rb.get("escalate_if") or [])) or "- (nothing listed)"
    return f"Runbook {rb['id']}: {rb['title']}\nApplies when: {rb['applies_when']}\nNeeds:\n{needs}\nEscalate to a human if:\n{esc}"


def ask_flag(lab):
    """Flag an ask_info ticket from the audit note stored in its label (no model call).

    Args:
        lab: label dict.
    Returns:
        (flag or None, note)
    Example:
        ask_flag({"fit_note": "judge already pinned the target (ticket may be clearer than intended)"})  ->  ("ask_pinned", "...")
    """
    n = (lab.get("fit_note") or "")
    if "already pinned" in n:
        return "ask_pinned", n
    if "may not be vague enough" in n:
        return "ask_not_vague", n
    if "leans to a different runbook" in n:
        return "ask_leans_elsewhere", n
    return None, n


def main():
    """Entry point: label every resolve and ask_info ticket of the chosen splits, save the output files (one pair per split), print a summary.

    Returns:
        None.
    Example:
        python src/generation/check_label_conflicts.py data/tickets/synthetic/final_v4 --splits dev
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--splits", default="dev", help="comma list: dev, test (gold is never checked here)")
    ap.add_argument("--role", default="judge")
    ap.add_argument("--models", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N resolve tickets (smoke test)")
    a = ap.parse_args()
    splits = {s.strip() for s in a.splits.split(",")}
    if "gold" in splits:
        sys.exit("The gold set is not checked here.")
    models = load_models(a.models)
    rbs = {}
    for f in sorted(glob.glob(f"{ROOT}/data/runbooks/*.yaml")):
        r = yaml.safe_load(open(f, encoding="utf-8"))
        rbs[r["id"]] = r
    inputs = {t["ticket_id"]: t for t in read(a.base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in read(a.base + "_labels.jsonl")}
    rows, n_calls_seen, errors_in_a_row, stopped = [], 0, 0, None
    todo = [tid for tid, lab in labels.items() if lab.get("split") in splits and lab["expected_action"] in ("resolve", "ask_info")]
    n_resolve = 0
    for tid in todo:
        lab, x = labels[tid], inputs[tid]
        row = dict(ticket_id=tid, split=lab.get("split"), scenario=lab.get("scenario"), expected=lab["expected_action"],
                   runbook=lab.get("runbook_id") or lab.get("target_runbook_id"), flag=None, detail=None, quote=None, missing_need=None, error=None)
        if lab["expected_action"] == "ask_info":
            row["flag"], row["detail"] = ask_flag(lab)
            rows.append(row)
            continue
        if a.limit is not None and n_resolve >= a.limit:
            continue
        n_resolve += 1
        if stopped:
            row["error"] = stopped
            rows.append(row)
            continue
        rb = rbs.get(lab["runbook_id"])
        user = f"{runbook_text(rb)}\n\nTicket subject: {x['subject'] or '(empty)'}\nTicket body: {x['body'] or '(empty)'}"
        try:
            try:
                d = parse(cached_call(models, a.role, SYSTEM, user))
            except RuntimeError:
                raise
            except Exception:
                d = parse(cached_call(models, a.role, SYSTEM, user, refresh=True))   # one retry if the answer could not be parsed
            errors_in_a_row = 0
            text = norm((x["subject"] or "") + " " + (x["body"] or ""))
            quote = (d.get("quote") or "").strip()
            # A claimed condition counts only if the quoted words are really in the ticket.
            if d.get("escalation_met") and quote and norm(quote) in text:
                row["flag"], row["detail"], row["quote"] = "resolve_condition_met", d.get("condition"), quote
            elif d.get("escalation_met"):
                row["detail"] = "judge claimed a condition but its quote is not in the ticket: ignored"
            # Kept for information only: on dev it was raised for 146 of 171 tickets (many "needs" are things the agent
            # checks, not facts a ticket must state), so it is not used as a flag.
            if d.get("missing_need"):
                row["missing_need"] = d["missing_need"]
        except RuntimeError as e:     # daily budget used up: stop calling, keep what is done (cache keeps the rest)
            stopped = str(e)
            row["error"] = stopped
        except Exception as e:
            row["error"] = str(e)[:200]
            errors_in_a_row += 1
            if errors_in_a_row >= 5:
                stopped = "5 errors in a row (rate limit?): stopped. Run the same command again later; finished tickets are cached."
        rows.append(row)
    flagged = [r for r in rows if r["flag"]]
    saved = []
    for sp in sorted(splits):          # one pair of files per split, so a run for one split never replaces another's files
        out = f"{a.base}_conflicts_{sp}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == sp:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        review = f"{a.base}_conflicts_review_{sp}.csv"
        with open(review, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ticket_id", "split", "scenario", "expected", "runbook", "flag", "detail", "quote", "missing_need", "subject", "body", "keep_label (y/n)"])
            for r in flagged:
                if r["split"] == sp:
                    w.writerow([r["ticket_id"], r["split"], r["scenario"], r["expected"], r["runbook"], r["flag"], r["detail"], r["quote"], r["missing_need"],
                                inputs[r["ticket_id"]]["subject"], inputs[r["ticket_id"]]["body"], ""])
        saved += [out, review]
    done = [r for r in rows if not r["error"]]
    print(f"{len(rows)} tickets in {sorted(splits)}; checked {len(done)}; flagged {len(flagged)}; errors {len(rows) - len(done)}")
    for sp in sorted(splits):
        for ex in ("resolve", "ask_info"):
            grp = [r for r in done if r["split"] == sp and r["expected"] == ex]
            print(f"  {sp} {ex}: {len(grp)} checked, {sum(bool(r['flag']) for r in grp)} flagged  {dict(Counter(r['flag'] for r in grp if r['flag']))}")
    if stopped:
        print("STOPPED:", stopped)
    for path in saved:
        print("saved", path)


if __name__ == "__main__":
    main()
