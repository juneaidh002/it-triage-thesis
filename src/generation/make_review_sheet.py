"""Build a CSV of the tickets you need to read, and later summarize your verdicts.

Make the sheet:
  python src/generation/make_review_sheet.py --base data/tickets/synthetic/final_v1 --out data/audits/review_final_v1.csv

Open the CSV in Excel, read each row, and fill the 'verdict' column with one of:
  OK           label and text are fine
  WRONG_LABEL  text is fine but the label is wrong (write the right one in 'correct_label')
  BAD_TEXT     text is unrealistic, echoes the prompt, or contradicts itself
  DROP         ticket should be removed

Summarize after you have filled it in:
  python src/generation/make_review_sheet.py --summary data/audits/review_final_v1.csv

Groups in the sheet:
  A_rejected  tickets the fit audit rejected (read all)
  B_ask_info  every kept ask_info ticket (read all, there are few)
  C_flagged   kept tickets the audit had a note about
  D_random    a random sample of ALL kept tickets (this one gives the error rate for your thesis)

Purpose
    Supports the manual review step. A human must read part of the synthetic data to measure
    how often labels or texts are wrong. This script picks which tickets to read (the risky
    ones plus a fair random sample), writes them to a spreadsheet, and afterwards computes the
    error rate with a confidence interval from the filled-in verdicts.

    Project terms used here:
    - ask_info: the agent's action of asking the user one clarifying question.
    - Wilson interval: a standard way to give a 95% range for a rate measured on a sample;
      it behaves well for small samples and rates near 0%.

Inputs and outputs
    Reads (build):   <base>_input.jsonl, <base>_labels.jsonl, <base>_rejected.jsonl.
    Writes (build):  the CSV given by --out (UTF-8 with BOM so Excel shows accents correctly).
    Reads (summary): the filled-in CSV. Writes nothing; prints counts and the error rate.

Called by / calls
    Called by: you, after build_dataset.py. The filled CSV is later used by apply_review.py.
    Calls:     only the standard library.

How to run it
    python src/generation/make_review_sheet.py --base data/tickets/synthetic/final_v1 \
        --out data/audits/review_final_v1.csv
    Example output:
        wrote 64 rows to data/audits/review_final_v1.csv: {'A_rejected': 12, 'B_ask_info': 20, ...}
        Fill the 'verdict' column with OK, WRONG_LABEL, BAD_TEXT or DROP.
"""
import argparse, csv, json, math, os, random
from collections import Counter, defaultdict

# Column order of the review spreadsheet. The last three are left empty for the reviewer.
COLS = ["group", "ticket_id", "split", "scenario", "subject", "body", "expected_action", "reason",
        "runbook_or_target", "candidates", "followup_reply", "judge_note", "verdict", "correct_label", "notes"]


def read(path):
    """Read a JSONL file into a list of dicts; a missing file gives an empty list.

    Args:
        path: file path.
    Returns:
        list of dicts.
    Example:
        read("final_v1_rejected.jsonl")[0]["reason"]  ->  "near-duplicate of T-S11-0004"
    """
    if not os.path.exists(path):
        return []
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def row(group, x, l, note=""):
    """Build one spreadsheet row from a ticket's input and labels.

    Args:
        group: review group name, e.g. "D_random".
        x: input dict (ticket_id, subject, body).
        l: labels dict.
        note: judge or rejection note to show the reviewer.
    Returns:
        dict with one key per column in COLS.
    Example:
        row("B_ask_info", x, l)["expected_action"]  ->  "ask_info"
    """
    return {"group": group, "ticket_id": x["ticket_id"], "split": l.get("split", ""), "scenario": l.get("scenario", ""),
            "subject": x["subject"], "body": x["body"], "expected_action": l["expected_action"],
            # Whichever reason applies: escalation reason for escalate, info reason for ask_info.
            "reason": l.get("escalation_reason") or l.get("info_reason") or "",
            "runbook_or_target": l.get("runbook_id") or l.get("target_runbook_id") or "",
            "candidates": " ".join(l.get("candidate_runbooks") or []),
            "followup_reply": l.get("followup_reply") or "", "judge_note": note,
            "verdict": "", "correct_label": "", "notes": ""}


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion k/n (95% by default).

    Args:
        k: number of "problem" tickets.
        n: number of tickets checked.
        z: 1.96 for a 95% interval.
    Returns:
        (low, high) as fractions between 0 and 1.
    Example:
        wilson(3, 50)  ->  about (0.021, 0.162), i.e. 2% to 16%
    """
    if n == 0:
        return 0.0, 0.0
    # Standard Wilson formula: centre c, half-width m, both scaled by d.
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (c - m) / d), min(1, (c + m) / d)


def build(a):
    """Pick the tickets to review and write the CSV sheet.

    Args:
        a: parsed command-line args (base, out, sample, seed).
    Returns:
        None.
    Example:
        build(argparse.Namespace(base="data/.../final_v1", out="review.csv", sample=0.12, seed=0))
    """
    inputs = {t["ticket_id"]: t for t in read(a.base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in read(a.base + "_labels.jsonl")}
    rejected = read(a.base + "_rejected.jsonl")
    rng = random.Random(a.seed)
    kept = [t for t in inputs if t in labels]

    # D: stratified random sample of all kept tickets
    # Sample the same share from every scenario, at least 1 each.
    # Example: sample 0.12 and 50 resolve tickets -> 6 resolve tickets in D.
    by_sc = defaultdict(list)
    for t in kept:
        by_sc[labels[t]["scenario"]].append(t)
    d_ids = set()
    for sc, ids in by_sc.items():
        n = max(1, round(a.sample * len(ids)))
        d_ids.update(rng.sample(ids, min(n, len(ids))))

    # A: every rejected ticket.
    rows = [row("A_rejected", r["input"], r["labels"], r["reason"]) for r in rejected]
    seen = set()
    for t in kept:
        l = labels[t]
        # Tickets already in the random sample D are listed only there, so the random
        # sample stays unbiased and nothing is read twice.
        if t in d_ids:
            continue
        # B: all ask_info tickets; C: other tickets with an audit note.
        if l["expected_action"] == "ask_info":
            rows.append(row("B_ask_info", inputs[t], l, l.get("fit_note", "")))
        elif l.get("fit_note"):
            rows.append(row("C_flagged", inputs[t], l, l["fit_note"]))
    rows += [row("D_random", inputs[t], labels[t], labels[t].get("fit_note", "")) for t in sorted(d_ids)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # "utf-8-sig" adds a byte-order mark so Excel opens the file as UTF-8.
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    c = Counter(r["group"] for r in rows)
    print(f"wrote {len(rows)} rows to {a.out}: {dict(sorted(c.items()))}")
    print("Fill the 'verdict' column with OK, WRONG_LABEL, BAD_TEXT or DROP.")


def summary(path):
    """Print verdict counts per group and the error rate of the random sample.

    Args:
        path: the filled-in review CSV.
    Returns:
        None.
    Example:
        summary("data/audits/review_final_v1.csv")
          # prints "Random sample: 2/24 tickets have a problem = 8% (95% interval 2% to 26%)..."
    """
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    # Only rows with a verdict count; empty ones are not reviewed yet.
    done = [r for r in rows if r["verdict"].strip()]
    print(f"{len(done)}/{len(rows)} rows have a verdict")
    for g in sorted({r["group"] for r in rows}):
        gr = [r for r in done if r["group"] == g]
        print(f"{g}: {dict(Counter(r['verdict'].strip().upper() for r in gr))}  (n={len(gr)})")
    # Only the random group D gives a fair error rate; A-C were chosen because they looked risky.
    d = [r for r in done if r["group"] == "D_random"]
    if d:
        bad = sum(r["verdict"].strip().upper() != "OK" for r in d)
        lo, hi = wilson(bad, len(d))
        print(f"\nRandom sample: {bad}/{len(d)} tickets have a problem = {100 * bad / len(d):.0f}% "
              f"(95% interval {100 * lo:.0f}% to {100 * hi:.0f}%). This is the label/text error rate to report.")
        for sc in sorted({r['scenario'] for r in d}):
            s = [r for r in d if r["scenario"] == sc]
            print(f"  {sc}: {sum(r['verdict'].strip().upper() != 'OK' for r in s)}/{len(s)} problems")


if __name__ == "__main__":
    # Two modes: --base + --out builds the sheet; --summary reads a filled-in sheet.
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--sample", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    elif a.base and a.out:
        build(a)
    else:
        ap.error("use --base and --out to build, or --summary to summarize")
